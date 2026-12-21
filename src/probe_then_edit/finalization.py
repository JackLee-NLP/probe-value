"""Opt-in, behavior-preserving finalization instrumentation for EpisodeRunner."""

from __future__ import annotations

from typing import Any

import numpy as np

from .episode import EpisodeRunner
from .selection import DSelectEvaluator


def _candidate_state(runner: EpisodeRunner) -> dict[str, Any]:
    """Capture candidate beliefs and V0 after search, without model calls."""
    candidates = sorted(runner.registry.prompts)
    empirical = runner.store.stats()
    posterior_means = {
        h: runner.v0.posterior_mean(runner.belief, h) for h in candidates
    }
    posterior_variances: dict[str, float | None] = {}
    for h in candidates:
        if runner.belief is None:
            posterior_variances[h] = None
            continue
        x = runner._row(h, runner.belief.names, 0.0)
        posterior_variances[h] = float(x @ runner.belief.covariance @ x)
    v0_scores = {h: runner.v0(runner.belief, h) for h in candidates}
    ranking = sorted(candidates, key=lambda h: (-v0_scores[h], h))
    posterior_ranking = sorted(candidates, key=lambda h: (-posterior_means[h], h))
    return {
        "candidate_prompt_hashes": candidates,
        "belief_retained": runner.belief is not None,
        "posterior_means": posterior_means,
        "posterior_variances": posterior_variances,
        "posterior_mean_ranking": posterior_ranking,
        "v0_scores": v0_scores,
        "candidate_ranking": ranking,
        "ranking_rule": "descending V0 score, then ascending full prompt hash; V0 uses eligible empirical means according to the frozen protocol",
        "empirical_search_statistics": {
            h: {"n": int(empirical.get(h, {}).get("n", 0)),
                "mean": float(empirical[h]["mean"]) if h in empirical else None}
            for h in candidates
        },
    }


def run_with_finalization_logging(runner: EpisodeRunner, policy: Any, kind: str,
                                  verbose: bool = True) -> dict[str, Any]:
    """Run the production path and retain all finalization decision inputs.

    Shortlist construction and DSelectEvaluator are the production objects. Only
    the score callable is wrapped to retain its per-item observations and value.
    """
    runner._objective_kind = kind
    if runner.checkpoint_path is not None and runner.checkpoint_path.exists():
        runner._load_checkpoint()
    runner._burn_in()
    runner._search(policy, kind, verbose=verbose)

    candidate_state = _candidate_state(runner)
    shortlist = runner.builder.build(runner.store)
    previous = getattr(runner, "_finalization_progress", None) or {}
    selection_observations = previous.get("selection_observations", {})
    selection_scores = previous.get("selection_scores", {})
    if not isinstance(selection_observations, dict) or not isinstance(selection_scores, dict):
        raise RuntimeError("Invalid finalization checkpoint")
    if set(selection_observations) != set(selection_scores):
        raise RuntimeError("Finalization checkpoint has incomplete candidate scoring")
    unknown = set(selection_scores) - set(shortlist)
    if unknown:
        raise RuntimeError(f"Finalization checkpoint shortlist mismatch: {sorted(unknown)}")
    for prompt_hash, rows in selection_observations.items():
        if [row.get("example_id") for row in rows] != list(runner.select_ids):
            raise RuntimeError("Finalization checkpoint item order mismatch")
        expected = float(np.mean([row["correctness"] for row in rows]))
        if not np.isclose(expected, selection_scores[prompt_hash]):
            raise RuntimeError("Finalization checkpoint score mismatch")

    runner._finalization_progress = {
        "phase": "selection_in_progress",
        "candidate_state": candidate_state,
        "shortlist": shortlist,
        "selection_item_ids": list(runner.select_ids),
        "selection_observations": selection_observations,
        "selection_scores": selection_scores,
    }
    runner._save_checkpoint()
    print(f"    [{runner.episode_id}] FINALIZATION shortlist={shortlist} "
          f"resume_scored={len(selection_scores)}/{len(shortlist)}", flush=True)

    def logging_score(prompt_hash: str, ids: list[str]) -> float:
        scores = runner.adapter(prompt_hash, ids)
        selection_observations[prompt_hash] = [
            {"example_id": example_id, "correctness": score.correctness,
             "format_compliance": score.format_compliance,
             "parse_status": score.parse_status, "raw": score.raw}
            for example_id, score in zip(ids, scores)
        ]
        value = float(np.mean([score.correctness for score in scores]))
        selection_scores[prompt_hash] = value
        runner._finalization_progress.update({
            "selection_observations": selection_observations,
            "selection_scores": selection_scores,
        })
        runner._save_checkpoint()
        return value

    # DSelectEvaluator charges only candidates that were not completed before
    # interruption; previously charged selection work is read from the state.
    pending = [h for h in shortlist if h not in selection_scores]
    if pending:
        DSelectEvaluator(
            runner.select_ids,
            runner.protocol.raw["shortlist"]["slice_size"],
        ).evaluate(pending, logging_score, runner.ledger)
    final = (sorted(selection_scores.items(), key=lambda item: (-item[1], item[0]))[0][0]
             if selection_scores else None)

    if final is not None and final not in selection_scores:
        raise RuntimeError("Instrumented terminal selection has no retained score")
    if set(selection_scores) != set(shortlist):
        raise RuntimeError("Selection-score coverage differs from the shortlist")
    return {
        "final_prompt_hash": final,
        "shortlist": shortlist,
        "adaptive_spent": runner.ledger.adaptive_spent,
        "selection_spent": runner.ledger.selection_spent,
        "burn_in_spent": runner.ledger.burn_in_spent,
        "log": runner.log,
        "refit_diagnostics": runner._refit_diagnostics,
        "finalization": {
            **candidate_state,
            "shortlist": shortlist,
            "shortlist_rule": "top-k eligible empirical search means, then ascending full prompt hash",
            "selection_scores": selection_scores,
            "selection_score_definition": "mean correctness on the frozen D_select slice",
            "selection_observations": selection_observations,
            "selection_item_ids": list(runner.select_ids),
            "selection_spent": runner.ledger.selection_spent,
            "terminal_prompt_hash": final,
            "terminal_selection_rule": "descending D_select score, then ascending full prompt hash",
        },
    }


class InstrumentedEpisodeRunner(EpisodeRunner):
    """EpisodeRunner with opt-in finalization evidence; search is unchanged."""

    def run(self, policy: Any, kind: str, verbose: bool = True) -> dict[str, Any]:
        return run_with_finalization_logging(self, policy, kind, verbose)
