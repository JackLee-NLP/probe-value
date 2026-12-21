"""Strict 60+320+60 accounting for the finalization rerun only.

This module does not alter acquisition, belief updates, candidates, or scoring.
It wraps the historical EpisodeRunner and independently counts actual calls.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .core import Observation, Role
from .finalization import InstrumentedEpisodeRunner


class StrictFinalizationRunner(InstrumentedEpisodeRunner):
    """Historical ratio-1.0 runner with independently enforced call limits."""

    def __init__(self, *args: Any, shared_burn_in: list[Observation] | None = None,
                 **kwargs: Any) -> None:
        self.shared_burn_in = shared_burn_in
        self.actual_phase_calls: Counter[str] = Counter()
        self.actual_action_calls: Counter[str] = Counter()
        self._strict_burn_observations: list[Observation] = []
        self._strict_checkpoint_loaded = False
        super().__init__(*args, **kwargs)
        if self.actual_phase_calls["search"] > 320:
            raise RuntimeError(
                f"INVALID existing checkpoint: policy search={self.actual_phase_calls['search']} exceeds 320; "
                "a fresh case directory is required"
            )

    def _load_checkpoint(self) -> None:
        if self._strict_checkpoint_loaded:
            return
        super()._load_checkpoint()
        self._strict_checkpoint_loaded = True
        if self.store.rows:
            self._observations_by_phase()

    def _observations_by_phase(self) -> tuple[dict[str, list[Observation]], list[dict[str, Any]]]:
        """Assign phases from chronological ledger charges, never action names."""
        rows = self.store.rows
        if all(row.stratum.get("strict_phase") in {"burn_in", "search"} for row in rows):
            phases = {phase: [row for row in rows if row.stratum["strict_phase"] == phase]
                      for phase in ("burn_in", "search")}
            return phases, self._probe_segments(phases)
        phases: dict[str, list[Observation]] = {"burn_in": [], "search": []}
        segments: list[dict[str, Any]] = []
        cursor = 0
        for entry in self.ledger.entries:
            phase = entry["phase"]
            if phase not in phases:
                continue
            expected = int(entry["units"])
            segment = []
            while cursor < len(rows) and len(segment) < expected:
                row = rows[cursor]
                if row.action_id != entry["action_id"]:
                    raise RuntimeError(
                        f"Observation/ledger order mismatch at {cursor}: "
                        f"{row.action_id} != {entry['action_id']}"
                    )
                row.stratum["strict_phase"] = phase
                segment.append(row)
                phases[phase].append(row)
                cursor += 1
            segments.append({"action_id": entry["action_id"], "phase": phase,
                             "expected_calls": expected, "observations": segment})
            if len(segment) < expected:
                break
        if cursor != len(rows):
            raise RuntimeError("Observations remain after chronological ledger assignment")
        self.actual_phase_calls = Counter({
            phase: sum(int(row.target_calls) for row in phase_rows)
            for phase, phase_rows in phases.items()
        })
        return phases, segments

    @staticmethod
    def _probe_segments(phases: dict[str, list[Observation]]) -> list[dict[str, Any]]:
        segments = []
        for phase_rows in phases.values():
            current: list[Observation] = []
            for row in phase_rows:
                if row.action_id == "q_pair":
                    current.append(row)
                    if len(current) == 20:
                        segments.append({"observations": current})
                        current = []
                elif current:
                    raise RuntimeError("Incomplete paired-probe observation segment")
            if current:
                raise RuntimeError("Incomplete paired-probe observation segment")
        return segments

    def _burn_in(self) -> None:
        if self.ledger.burn_in_complete:
            self._strict_burn_observations = self._observations_by_phase()[0]["burn_in"]
            return
        if self.shared_burn_in is not None:
            if self.ledger.burn_in_spent != 0 or self.store.rows:
                raise RuntimeError("Shared burn-in requires a fresh episode")
            for observation in self.shared_burn_in:
                self.store.add(Observation(
                    self.episode_id, observation.action_id, observation.prompt_hash,
                    observation.example_id, observation.score,
                    observation.target_calls, observation.tokens,
                    {**observation.stratum, "strict_phase": "burn_in"},
                ))
            for action_id in ("burn_p0", "burn_pa", "q_pair"):
                action = next(action for action in self.actions if action.id == action_id)
                self.ledger.charge(action.cost, "burn_in", action_id)
                self.actual_phase_calls["burn_in"] += action.cost
                self.actual_action_calls[action_id] += action.cost
            self.cursor = 60
            self._strict_burn_observations = list(self.shared_burn_in)
            self._save_checkpoint()
            return
        super()._burn_in()
        self._strict_burn_observations = list(self.store.rows)

    def _search(self, policy: Any, kind: str, verbose: bool = True) -> None:
        if self._active_action is not None:
            active = dict(self._active_action)
            if active["phase"] != "search":
                raise RuntimeError(f"Unexpected active action during search recovery: {active}")
            action = next(action for action in self.actions if action.id == active["action_id"])
            if verbose:
                print(f"    [{self.episode_id}] completing interrupted search action={action.id}", flush=True)
            self._execute(action, "search")
            self.log.append({
                "chosen_action": action.id,
                "chosen_role": action.role.value,
                "chosen_cost": float(action.cost),
                "planner": {"recovery": "completed_interrupted_active_action"},
                "next_edit_without_probe": None,
                "next_edit_after_probe": None,
                "remaining": self.ledger.remaining_adaptive,
            })
            self._save_checkpoint()
        if self.ledger.remaining_adaptive == 0:
            if verbose:
                print(f"    [{self.episode_id}] search complete; restoring finalization", flush=True)
            return
        super()._search(policy, kind, verbose)

    def _execute(self, action: Any, phase: str) -> None:
        self._observations_by_phase()
        if phase == "search" and self.actual_phase_calls["search"] + action.cost > 320:
            raise RuntimeError("Strict policy-controlled search would exceed 320 calls")
        resumed_action = self._active_action is not None
        before = len(self.store.rows)
        super()._execute(action, phase)
        added = self.store.rows[before:]
        actual = sum(int(row.target_calls) for row in added)
        if not resumed_action and actual != action.cost:
            raise RuntimeError(f"Actual calls differ from action cost: {action.id} {actual} != {action.cost}")
        if action.id == "q_pair" and action.cost != 20:
            raise RuntimeError("Strict rerun requires ratio-1.0 paired probes costing 20")
        for row in added:
            row.stratum["strict_phase"] = phase
        self.actual_phase_calls[phase] += actual
        self.actual_action_calls[action.id] += actual
        if self.actual_phase_calls["burn_in"] > 60:
            raise RuntimeError("Strict burn-in exceeds 60 calls")
        if self.actual_phase_calls["search"] > 320:
            raise RuntimeError("Strict search exceeds 320 calls")

    def validate_accounting(self) -> dict[str, Any]:
        phases, segments = self._observations_by_phase()
        counts = Counter(row.action_id for row in self.store.rows)
        burn = sum(int(row.target_calls) for row in phases["burn_in"])
        search = sum(int(row.target_calls) for row in phases["search"])
        selection = self.ledger.selection_spent
        initialization_charge = sum(
            int(entry["units"]) for entry in self.ledger.entries
            if entry["phase"] == "burn_in"
        )
        search_charge = sum(
            int(entry["units"]) for entry in self.ledger.entries
            if entry["phase"] == "search"
        )
        probe_segments_valid = all(
            len(segment["observations"]) == 20
            and sorted(Counter(row.prompt_hash for row in segment["observations"]).values()) == [10, 10]
            for segment in segments
        )
        self.actual_phase_calls = Counter({
            phase: sum(int(row.target_calls) for row in phase_rows)
            for phase, phase_rows in phases.items()
        })
        self.actual_action_calls = counts
        checks = {
            "burn_in_exactly_60": burn == 60 == self.actual_phase_calls["burn_in"],
            "search_at_most_320": search <= 320 and search == search_charge,
            "selection_exactly_60": selection == 60,
            "adaptive_spent_reconciles": self.ledger.adaptive_spent == initialization_charge + search_charge,
            "total_at_most_440": burn + search + selection <= 440,
            "paired_probes_exactly_20": probe_segments_valid,
            "actual_action_counts_reconcile": dict(counts) == dict(self.actual_action_calls),
            "no_incomplete_action": self._active_action is None,
            "search_log_complete": len(self.log) == sum(
                1 for entry in self.ledger.entries if entry["phase"] == "search"
            ),
        }
        return {
            "status": "PASS" if all(checks.values()) else "INVALID",
            "checks": checks,
            "burn_in_calls": burn,
            "policy_controlled_search_calls": search,
            "selection_calls": selection,
            "total_calls": burn + search + selection,
            "adaptive_spent": self.ledger.adaptive_spent,
            "initialization_ledger_charge": initialization_charge,
            "actual_action_calls": dict(counts),
            "note": "Actual initialization is 60 calls. Policy-controlled search excludes the shared q_pair initialization; ledger charges are reconciled independently.",
        }

    def run(self, policy: Any, kind: str, verbose: bool = True) -> dict[str, Any]:
        if self.store.rows and self.belief is None:
            self._refit()
        result = super().run(policy, kind, verbose)
        report = self.validate_accounting()
        if report["status"] != "PASS":
            raise RuntimeError(f"Strict accounting INVALID: {report['checks']}")
        result["budget_validation"] = report
        result["shared_burn_in"] = self.shared_burn_in is not None
        return result
