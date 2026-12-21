"""Offline reconstruction of Case A Greedy posterior and shortlist evidence.

Reads the frozen rerun checkpoint and production fitting/shortlist code only.
Does not modify the checkpoint or call a model.
    python scripts/audit_case_a_posterior.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from probe_then_edit import Protocol
from probe_then_edit.core import Observation, Score
from probe_then_edit.finalization import _candidate_state
from probe_then_edit.shortlist import ShortlistBuilder
from probe_then_edit.strict_finalization import StrictFinalizationRunner
from scripts.run_strict_finalization_audit import REGISTRY, make_threshold_actions

DEFAULT_CHECKPOINT = Path(
    "results/finalization_audit_strict/A_gsm8k_s11/checkpoints/"
    "threshold_gsm8k_greedy_s11_d20.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct(checkpoint: Path) -> dict[str, Any]:
    episode = json.loads(checkpoint.read_text(encoding="utf-8"))
    protocol = Protocol.load(ROOT / "protocol.yaml")
    protocol.raw["belief_model"]["allowed_interactions"] = ["F:R"]
    protocol.raw["budget"]["adaptive_budget_B"] = 380
    protocol.raw["budget"]["common_selection_allowance"] = 60
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = 440
    protocol.raw["shortlist"]["slice_size"] = 20
    runner = StrictFinalizationRunner(
        episode["episode_id"], protocol, make_threshold_actions(), REGISTRY,
        lambda prompt_hash, ids: [], np.zeros(1), ["unused"], [], 11,
    )
    runner.store.rows = [
        Observation(
            row["episode_id"], row["action_id"], row["prompt_hash"],
            row["example_id"], Score(**row["score"]), row["target_calls"],
            row.get("tokens", 0), row.get("stratum", {}),
        )
        for row in episode["observations"]
    ]
    runner._refit()
    reconstructed = _candidate_state(runner)
    shortlist = ShortlistBuilder(
        protocol.raw["shortlist"]["k"],
        protocol.raw["shortlist"]["minimum_evaluations_per_prompt"],
        protocol.raw["shortlist"]["slice_size"],
    ).build(runner.store)
    saved = episode["finalization"]
    checks = {
        "saved_posterior_is_uninformative": not saved["belief_retained"]
        and all(value == 0.5 for value in saved["posterior_means"].values())
        and all(value is None for value in saved["posterior_variances"].values()),
        "reconstructed_belief_retained": reconstructed["belief_retained"],
        "primary_fit": runner._refit_diagnostics[-1].get("level") == "primary",
        "shortlist_reconstructed_exactly": shortlist == saved["shortlist"],
        "empirical_statistics_reconstructed_exactly": reconstructed["empirical_search_statistics"] == saved["empirical_search_statistics"],
        "v0_scores_reconstructed_from_empirical_means": reconstructed["v0_scores"] == saved["v0_scores"],
        "v0_ranking_reconstructed_exactly": reconstructed["candidate_ranking"] == saved["candidate_ranking"],
        "saved_posterior_differs_from_reconstruction": reconstructed["posterior_means"] != saved["posterior_means"],
    }
    return {
        "status": "PASS" if all(checks.values()) else "INVALID",
        "case": "A",
        "task": "gsm8k",
        "model": episode["model"],
        "seed": episode["seed"],
        "planner": episode["planner"],
        "source_checkpoint": checkpoint.as_posix(),
        "source_checkpoint_sha256": sha256(checkpoint),
        "offline_only": True,
        "api_calls": 0,
        "checks": checks,
        "observation_count": len(runner.store.rows),
        "saved_finalization": saved,
        "reconstructed_finalization": {**reconstructed, "shortlist": shortlist},
        "reconstructed_refit_diagnostics": runner._refit_diagnostics,
        "finding": (
            "The saved 0.5 posterior means and null variances are a resume artifact: "
            "completed search was skipped and no final refit was performed. The "
            "production primary Laplace fit succeeds from the saved observations. "
            "The saved shortlist is exactly reproduced by empirical search means."
        ),
        "modification_policy": "No original or rerun result was modified; this is a separate offline audit.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path,
                        default=Path("results/finalization_audit_strict/case_a_greedy_offline_audit.json"))
    args = parser.parse_args()
    report = reconstruct(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": args.output.as_posix(),
                      "belief_retained": report["reconstructed_finalization"]["belief_retained"],
                      "shortlist_exact": report["checks"]["shortlist_reconstructed_exactly"]}, indent=2))
    if report["status"] != "PASS":
        raise RuntimeError("Case A offline posterior audit failed")


if __name__ == "__main__":
    main()
