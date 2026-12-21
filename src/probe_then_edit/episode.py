import json
from pathlib import Path
import numpy as np
from probe_then_edit import data
from .core import Observation, Role, Score, ObservationStore, stable_hash
from .budget import BudgetLedger
from .belief import FallbackCascade
from .v0 import V0Estimator
from .planner import (
    Horizon2Planner, EqualBudgetMyopic, SimulatedObservation, _no_probe_edit,
)
from .objectives import (
    HORIZON2_OBJECTIVE_VERSION, MYOPIC_OBJECTIVE_VERSION,
    OBJECTIVE_FORMULA_HASH, ObjectiveVersionMismatch,
)
from .shortlist import ShortlistBuilder
from .selection import DSelectEvaluator


class EpisodeRunner:
    def __init__(self, episode_id, protocol, actions, registry, model_adapter,
                 example_difficulties, d_search_ids, d_select_slice_ids, seed,
                 checkpoint_path=None, burn_in_order=None):
        self.episode_id = episode_id
        self.protocol = protocol
        self.actions = actions
        self.burn_in_order = tuple(burn_in_order) if burn_in_order is not None else None
        self.registry = registry
        self.adapter = model_adapter
        self.seed = seed
        self.search_ids = list(d_search_ids)
        self.select_ids = list(d_select_slice_ids)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._active_action = None

        ds = np.asarray(example_difficulties, float)
        if len(ds) != len(self.search_ids):
            raise ValueError('difficulties must align with search ids')

        self.diff = dict(zip(self.search_ids, ds))
        self.plan_diff = ds[:protocol.batch_size]

        b = protocol.raw['budget']
        s = protocol.raw['shortlist']
        selection_limit = max(
            b['common_selection_allowance'],
            s['k'] * s['slice_size'],
        )
        burn_in_required = sum(
            action.cost for action in self.actions
            if action.id in {'burn_p0', 'burn_pa', 'q_pair'}
        )
        self.ledger = BudgetLedger(
            b['adaptive_budget_B'],
            selection_limit,
            burn_in_required,
        )
        self.store = ObservationStore()

        c = protocol.raw['belief_model']
        self.cascade = FallbackCascade(c['prior_sd'], c['condition_number_max'])
        self.interactions = tuple(c.get('allowed_interactions', ()))
        self.use_diff = c.get('includes_example_difficulty', False)

        self.belief = None
        self._X = self._y = self._names = None
        self._refit_diagnostics = []

        v = protocol.raw['v0']
        self.v0 = V0Estimator(self.store, registry,
                              v['min_empirical_evals'],
                              v['prefer_empirical_when_available'])
        self.planner = Horizon2Planner.from_protocol(protocol)

        s = protocol.raw['shortlist']
        self.builder = ShortlistBuilder(s['k'],
                                        s['minimum_evaluations_per_prompt'],
                                        s['slice_size'])

        self.cursor = 0
        self.log = []
        self._objective_kind = None
        self._load_checkpoint()

    # ---- public API -------------------------------------------------------
    def run(self, policy, kind, verbose=True):
        self._objective_kind = kind
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            self._load_checkpoint()
        self._burn_in()
        self._search(policy, kind, verbose=verbose)
        short = self.builder.build(self.store)
        final = DSelectEvaluator(
            self.select_ids,
            self.protocol.raw['shortlist']['slice_size'],
        ).evaluate(short, self._score, self.ledger)
        return {
            'final_prompt_hash': final,
            'shortlist': short,
            'adaptive_spent': self.ledger.adaptive_spent,
            'selection_spent': self.ledger.selection_spent,
            'burn_in_spent': self.ledger.burn_in_spent,
            'log': self.log,
            'refit_diagnostics': self._refit_diagnostics,
        }

    # ---- burn-in ----------------------------------------------------------
    def _burn_in(self):
        acts = [a for a in self.actions
                if a.id in {'burn_p0', 'burn_pa', 'q_pair'}]
        burn_edits = sum(a.cost for a in acts if a.id in {'burn_p0', 'burn_pa'})
        probe_cost = next((a.cost for a in acts if a.id == 'q_pair'), 0)
        if burn_edits != 40 or probe_cost not in {10, 20, 40}:
            raise RuntimeError('burn-in actions must total 80')
        charged = {e['action_id'] for e in self.ledger.entries
                   if e['phase'] == 'burn_in'}
        if self.burn_in_order is None:
            ordered = sorted(acts, key=lambda x: x.id)
        else:
            by_id = {action.id: action for action in acts}
            if set(self.burn_in_order) != set(by_id) or len(self.burn_in_order) != len(by_id):
                raise ValueError('burn_in_order must contain each burn-in action exactly once')
            ordered = [by_id[action_id] for action_id in self.burn_in_order]
        for a in ordered:
            if a.id not in charged or (
                self._active_action
                and self._active_action['action_id'] == a.id
            ):
                self._execute(a, 'burn_in')

    # ---- search -----------------------------------------------------------
    def _search(self, policy, kind, verbose=True):
        acts = [a for a in self.actions if a.id not in {'burn_p0', 'burn_pa'}]
        if verbose:
            print(f"    [{self.episode_id}] _search: kind={kind!r}, "
                  f"acts={[a.id for a in acts]}, "
                  f"remaining={self.ledger.remaining_adaptive}, "
                  f"n_obs={len(self.store.rows)}", flush=True)

        iteration = 0
        while True:
            self._refit()
            rem = self.ledger.remaining_adaptive
            if not any(a.cost <= rem for a in acts):
                if verbose:
                    print(f"    [{self.episode_id}] _search: breaking at iter "
                          f"{iteration}, remaining={rem} < min action cost",
                          flush=True)
                break

            planning_seed = self.seed + len(self.log)

            if kind == 'lookahead':
                mc_v0 = self._make_mc_v0()
                chosen, diag = self.planner.choose(
                    self.belief, acts, rem, self._simulate, self._update,
                    mc_v0, self.plan_diff, planning_seed,
                )
            elif kind == 'myopic':
                mc_v0 = self._make_mc_v0()
                chosen, diag = EqualBudgetMyopic.from_protocol(
                    self.protocol,
                ).choose(
                    self.belief, acts, rem, self._simulate, self._update,
                    mc_v0, self.plan_diff, planning_seed,
                )
            else:
                chosen = policy.choose(
                    belief=self.belief, actions=acts,
                    remaining=rem, v0=self.v0,
                )
                diag = {
                    'no_probe_best_edit': _no_probe_edit(
                        self.belief, acts, self.v0,
                    ),
                    'after_probe_best_edit': None,
                }

            if verbose:
                print(f"    [{self.episode_id}] _search iter {iteration}: "
                      f"chosen={chosen!r}, remaining_before={rem}",
                      flush=True)

            a = next((x for x in acts if x.id == chosen), None)
            if a is None or a.cost > rem:
                if verbose:
                    print(f"    [{self.episode_id}] _search: breaking, "
                          f"a={a!r} (chosen not in acts or too expensive)",
                          flush=True)
                break

            next_edit_without_probe = diag.get('no_probe_best_edit')
            next_edit_after_probe = None
            if a.role == Role.PROBE:
                next_edit_after_probe = diag.get('after_probe_best_edit')

            self._execute(a, 'search')
            self.log.append({
                'chosen_action': chosen,
                'chosen_role': a.role.value,
                'chosen_cost': float(a.cost),
                'planner': diag,
                'next_edit_without_probe': next_edit_without_probe,
                'next_edit_after_probe': next_edit_after_probe,
                'remaining': self.ledger.remaining_adaptive,
            })
            iteration += 1
            self._save_checkpoint()

        if verbose:
            print(f"    [{self.episode_id}] _search complete: "
                  f"{len(self.log)} iterations logged", flush=True)

    # ---- BATCH evaluation -------------------------------------------------
    def _execute(self, a, phase):
        if self._active_action is None:
            self.ledger.charge(a.cost, phase, a.id)
            self._active_action = {
                'action_id': a.id,
                'phase': phase,
                'prompt_index': 0,
            }
            self._save_checkpoint()
        elif (self._active_action['action_id'] != a.id
              or self._active_action['phase'] != phase):
            raise RuntimeError('checkpoint contains a different active action')

        n_per_prompt = max(1, a.cost // max(1, len(a.prompt_hashes)))

        while self._active_action['prompt_index'] < len(a.prompt_hashes):
            prompt_index = self._active_action['prompt_index']
            h = a.prompt_hashes[prompt_index]

            eids = [
                self.search_ids[(self.cursor + i) % len(self.search_ids)]
                for i in range(n_per_prompt)
            ]
            self.cursor += n_per_prompt

            scores = self.adapter(h, eids)

            for eid, s in zip(eids, scores):
                self.store.add(Observation(
                    self.episode_id, a.id, h, eid, s,
                    stratum={'difficulty': self.diff[eid]},
                ))

            self._active_action['prompt_index'] += 1
            self._save_checkpoint()

        self._active_action = None
        self._save_checkpoint()

    # ---- checkpointing ----------------------------------------------------
    def _save_checkpoint(self):
        if self.checkpoint_path is None:
            return
        objective_name = {
            'lookahead': 'horizon2', 'myopic': 'myopic',
        }.get(self._objective_kind, self._objective_kind or 'unstarted')
        objective_version = {
            'lookahead': HORIZON2_OBJECTIVE_VERSION,
            'myopic': MYOPIC_OBJECTIVE_VERSION,
        }.get(self._objective_kind, 'not-applicable')
        data = {
            'episode_id': self.episode_id,
            'protocol_hash': self.protocol.hash,
            'planner_objective': {
                'name': objective_name,
                'version': objective_version,
                'formula_hash': OBJECTIVE_FORMULA_HASH,
            },
            'cursor': self.cursor,
            'log': self.log,
            'active_action': self._active_action,
            'refit_diagnostics': self._refit_diagnostics,
            'finalization_progress': getattr(self, '_finalization_progress', None),
            'ledger': {
                'adaptive_limit': self.ledger.adaptive_limit,
                'selection_limit': self.ledger.selection_limit,
                'burn_in_required': self.ledger.burn_in_required,
                'adaptive_spent': self.ledger.adaptive_spent,
                'selection_spent': self.ledger.selection_spent,
                'burn_in_spent': self.ledger.burn_in_spent,
                'entries': self.ledger.entries,
            },
            'observations': [
                {
                    'episode_id': o.episode_id,
                    'action_id': o.action_id,
                    'prompt_hash': o.prompt_hash,
                    'example_id': o.example_id,
                    'score': {
                        'correctness': o.score.correctness,
                        'format_compliance': o.score.format_compliance,
                        'raw': o.score.raw,
                        'parse_status': o.score.parse_status,
                    },
                    'target_calls': o.target_calls,
                    'tokens': o.tokens,
                    'stratum': o.stratum,
                }
                for o in self.store.rows
            ],
        }
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint_path.with_suffix(self.checkpoint_path.suffix + '.tmp')
        tmp.write_text(json.dumps(data), encoding='utf-8')
        tmp.replace(self.checkpoint_path)

    def _load_checkpoint(self):
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return
        data = json.loads(self.checkpoint_path.read_text(encoding='utf-8'))

        if data.get('episode_id') != self.episode_id:
            self.checkpoint_path.unlink(missing_ok=True)
            return

        stored_hash = data.get('protocol_hash', '')
        if stored_hash != self.protocol.hash:
            print(
                f"    [{self.episode_id}] state file protocol hash mismatch "
                f"({stored_hash[:8]} != {self.protocol.hash[:8]}); "
                f"discarding state and starting fresh",
                flush=True,
            )
            self.checkpoint_path.unlink(missing_ok=True)
            return

        if self._objective_kind in {'lookahead', 'myopic'}:
            expected_version = (
                HORIZON2_OBJECTIVE_VERSION if self._objective_kind == 'lookahead'
                else MYOPIC_OBJECTIVE_VERSION
            )
            objective = data.get('planner_objective')
            if not isinstance(objective, dict):
                raise ObjectiveVersionMismatch(
                    'Planner checkpoint has no objective metadata; cold start required'
                )
            if (objective.get('version') != expected_version
                    or objective.get('formula_hash') != OBJECTIVE_FORMULA_HASH):
                raise ObjectiveVersionMismatch(
                    f"Checkpoint objective {objective.get('version')!r} does not match "
                    f"{expected_version!r}; cold start required"
                )

        ledger_dict = data.get('ledger', {})
        entries = ledger_dict.get('entries', [])
        active = data.get('active_action')

        if active is not None:
            if not entries:
                print(
                    f"    [{self.episode_id}] state file inconsistency: "
                    f"active_action present but ledger is empty; discarding state",
                    flush=True,
                )
                self.checkpoint_path.unlink(missing_ok=True)
                return
            last = entries[-1]
            if (active.get('action_id') != last.get('action_id')
                    or active.get('phase') != last.get('phase')):
                print(
                    f"    [{self.episode_id}] state file inconsistency: "
                    f"active_action={active.get('action_id')}/"
                    f"{active.get('phase')} does not match last ledger entry "
                    f"{last.get('action_id')}/{last.get('phase')}; discarding state",
                    flush=True,
                )
                self.checkpoint_path.unlink(missing_ok=True)
                return

        self.cursor = data['cursor']
        self.log = data.get('log', [])
        self._active_action = active
        self._refit_diagnostics = data.get('refit_diagnostics', [])
        self._finalization_progress = data.get('finalization_progress')
        self.ledger = BudgetLedger(**ledger_dict)
        for item in data.get('observations', []):
            score = Score(**item['score'])
            self.store.add(Observation(
                item['episode_id'], item['action_id'], item['prompt_hash'],
                item['example_id'], score, item.get('target_calls', 1),
                item.get('tokens', 0), item.get('stratum', {}),
            ))
    # ---- belief fitting ---------------------------------------------------
    def _names_for_model(self):
        base = tuple(sorted({
            k for p in self.registry.prompts.values()
            for k in p.components
        }))
        ints = tuple(x for x in self.interactions
                     if all(k in base for k in x.split(':')))
        return ('_intercept',) + base + ints + (
            ('_difficulty',) if self.use_diff else ()
        )

    def _row(self, h, names, d):
        p = self.registry.get(h)
        basic = iter(p.feature_vector(
            tuple(n for n in names if n != '_difficulty')
        ))
        return np.asarray(
            [d if n == '_difficulty' else next(basic) for n in names],
            float,
        )

    def _refit(self):
        if len(self.store.rows) < 20:
            return
        names = self._names_for_model()
        X = np.vstack([
            self._row(r.prompt_hash, names, r.stratum['difficulty'])
            for r in self.store.rows
        ])
        y = np.asarray([r.score.correctness for r in self.store.rows])
        self._X, self._y, self._names = X, y, names

        try:
            self.belief, level = self.cascade.fit(X, y, names)
            diag = {
                'n_obs': len(self.store.rows),
                'level': level.value if level is not None else None,
                'fallback_triggers_total': len(self.cascade.trigger_log),
            }
            if self.belief is not None:
                cov = self.belief.covariance
                diag['cov_trace'] = float(np.trace(cov))
                try:
                    diag['cov_det'] = float(np.linalg.det(cov))
                except np.linalg.LinAlgError:
                    diag['cov_det'] = float('nan')
            self._refit_diagnostics.append(diag)
        except Exception as e:
            self.belief = None
            self._refit_diagnostics.append({
                'level': 'error',
                'n_obs': len(self.store.rows),
                'error': str(e),
            })

    # ---- MC helpers -------------------------------------------------------
    def _simulate(self, b, a, d, u):
        hs = tuple(a.prompt_hashes)
        rows = []
        for h in hs:
            if b is None:
                p = np.full(len(d), .5)
            else:
                X = np.vstack([self._row(h, b.names, x) for x in d])
                p = np.clip(b.predict_proba(X), 1e-6, 1 - 1e-6)
            obs = (u < p).astype(int)
            rows.append(obs)

        outcomes = np.vstack(rows) if rows else np.empty((0, len(d)), int)
        expected = (len(hs), len(d))
        if outcomes.shape != expected:
            print(
                f"    [_simulate SHAPE ERROR] outcomes.shape={outcomes.shape}, "
                f"expected={expected}, len(hs)={len(hs)}, len(d)={len(d)}, "
                f"u.shape={np.asarray(u).shape}, action={a.id}, "
                f"hs_prefixes={[h[:8] for h in hs]}",
                flush=True,
            )
        return SimulatedObservation(outcomes, hs, np.asarray(d))

    def _update(self, b, a, o):
        if not o.prompt_hashes:
            return b
        if b is not None:
            names, X, y = b.names, b.design_X, b.design_y
        elif self._X is not None:
            names, X, y = self._names, self._X, self._y
        else:
            return None

        xs = [X]
        ys = [y]
        for h, out in zip(o.prompt_hashes, o.outcomes):
            xs.append(np.vstack([
                self._row(h, names, d) for d in o.difficulties
            ]))
            ys.append(out)

        c = self.protocol.raw['belief_model']
        updated, _ = FallbackCascade(
            c['prior_sd'], c['condition_number_max'],
        ).fit(np.vstack(xs), np.concatenate(ys), names)
        return updated or b

    def _make_mc_v0(self):
        est = self.v0

        def mc_v0(b, h):
            return est.posterior_mean(b, h)

        def mc_best(b):
            if not est.registry.prompts:
                return None
            scores = {h: est.posterior_mean(b, h)
                      for h in est.registry.prompts}
            return min(scores, key=lambda h: (-scores[h], h))

        mc_v0.best_prompt_hash = mc_best
        return mc_v0

    def _score(self, h, ids):
        return float(np.mean([x.correctness for x in self.adapter(h, ids)]))