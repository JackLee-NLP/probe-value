"""Validate strict finalization reruns and write the four requested JSON reports.

Offline only. Original frozen results are read, never modified.
    python scripts/analyze_strict_finalization.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = Path("results/finalization_audit_strict")
CASES = (
    ("A", "gsm8k", "openai/gpt-4o-mini", "gsm8k_10"),
    ("B", "ifbench", "openai/gpt-4o-mini", "second_task_corrected_static"),
    ("C", "ifbench", "deepseek/deepseek-v4.1-flash-1017", "second_model_deepseek/ifbench"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    if not path.is_file():
        raise RuntimeError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def original(case: tuple[str, str, str, str]) -> dict[str, Any]:
    label, task, model, directory = case
    root = ROOT / "results/experiment_package" / directory
    if label == "B":
        rows = load(root / "summary.json")["rows"]
        by_planner = {row["resolved_planner_name"]: row for row in rows if row["seed"] == 11}
        return {planner: {"terminal_prompt": by_planner[planner]["final_prompt"],
                          "terminal_utility": by_planner[planner]["terminal_utility"]}
                for planner in ("greedy", "horizon2")}
    row = next(row for row in load(root / "matched_summary.json")["rows"] if row["seed"] == 11)
    return {"greedy": {"terminal_prompt": row["greedy_terminal"], "terminal_utility": row["greedy_utility"]},
            "horizon2": {"terminal_prompt": row["h2_terminal"], "terminal_utility": row["h2_utility"]}}


def validate_episode(episode: dict[str, Any], threshold: dict[str, Any]) -> dict[str, Any]:
    observations = episode["observations"]
    if not all(row.get("phase") in {"burn_in", "search"} for row in observations):
        raise RuntimeError(f"Missing explicit observation phases: {episode['episode_id']}")
    burn = [row for row in observations if row["phase"] == "burn_in"]
    search = [row for row in observations if row["phase"] == "search"]
    probes = [row for row in observations if row["action_id"] == "q_pair"]
    probe_by_prompt: dict[str, int] = {}
    for row in probes:
        probe_by_prompt[row["prompt_hash"]] = probe_by_prompt.get(row["prompt_hash"], 0) + 1
    finalization = episode["finalization"]
    selection = finalization["selection_observations"]
    scores = finalization["selection_scores"]
    expected_terminal = min(scores, key=lambda h: (-scores[h], h)) if scores else None
    result = next(row for row in threshold["results"] if row["resolved_planner_name"] == episode["resolved_planner_name"])
    evaluation = threshold["terminal_evaluations"][episode["final_prompt"]]
    reconstructed = Decimal(sum(row["correctness"] for row in evaluation["per_item"])) / evaluation["n_items"]
    checks = {
        "budget_60_320_60": len(burn) == 60 and len(search) <= 320 and episode["selection_spent"] == 60 and len(burn) + len(search) + episode["selection_spent"] <= 440,
        "adaptive_spent_reconciles": episode["adaptive_spent"] == episode["budget_validation"]["initialization_ledger_charge"] + len(search),
        "probe_20_per_action": len(probes) % 20 == 0 and all(count % 10 == 0 for count in probe_by_prompt.values()),
        "candidate_integrity": episode["candidate_prompt_hashes"] == sorted(episode["candidate_prompt_hashes"]),
        "evaluation_integrity": finalization["selection_item_ids"] == threshold["meta"]["selection_item_ids"] and [row["example_id"] for row in evaluation["per_item"]] == threshold["meta"]["terminal_test_item_ids"],
        "finalization_integrity": set(selection) == set(finalization["shortlist"]) and expected_terminal == episode["final_prompt"],
        "selection_score_integrity": all(
            len(selection[h]) == 20
            and abs(Decimal(sum(row["correctness"] for row in selection[h])) / Decimal(20)
                    - Decimal(str(scores[h]))) <= Decimal("1e-12")
            for h in selection
        ),
        "response_provenance": all(row.get("response_provenance") == "fresh_api_no_cache" for row in observations),
        "terminal_utility_reconstructs": abs(reconstructed - Decimal(str(result["terminal_utility"]))) <= Decimal("1e-12"),
        "source_hashes_present": bool(threshold["meta"].get("source_hashes")),
        "posterior_evidence_present": (
            finalization.get("belief_retained", False)
            and all(value is not None for value in finalization.get("posterior_variances", {}).values())
        ),
    }
    return {"episode_id": episode["episode_id"], "status": "VALID" if all(checks.values()) else "INVALID",
            "checks": checks, "burn_in_calls": len(burn), "policy_controlled_search_calls": len(search),
            "selection_calls": episode["selection_spent"], "total_calls": len(burn) + len(search) + episode["selection_spent"],
            "search_observation_count_including_burn_edits": len(observations),
            "adaptive_spent": episode["adaptive_spent"]}


def arm(episode: dict[str, Any], threshold: dict[str, Any]) -> dict[str, Any]:
    finalization = episode["finalization"]
    result = next(row for row in threshold["results"] if row["resolved_planner_name"] == episode["resolved_planner_name"])
    return {
        "actions": [row["chosen_action"] for row in episode["log"]],
        "action_costs": [row["chosen_cost"] for row in episode["log"]],
        "remaining_budget": [row["remaining"] for row in episode["log"]],
        "posterior_ranking": finalization["posterior_mean_ranking"],
        "posterior_expected_utility": finalization["posterior_means"],
        "posterior_variance": finalization["posterior_variances"],
        "shortlist": finalization["shortlist"],
        "selection_scores": finalization["selection_scores"],
        "selection_outcomes": finalization["selection_observations"],
        "terminal_prompt": episode["final_prompt"],
        "terminal_utility": result["terminal_utility"],
        "terminal_item_outcomes": threshold["terminal_evaluations"][episode["final_prompt"]]["per_item"],
        "policy_controlled_search_calls": len([row for row in episode["observations"] if row["phase"] == "search"]),
        "burn_in_calls": len([row for row in episode["observations"] if row["phase"] == "burn_in"]),
        "selection_calls": episode["selection_spent"],
        "adaptive_spent": episode["adaptive_spent"],
        "response_provenance": "fresh_api_no_cache",
    }


def analyze(root: Path) -> dict[str, Any]:
    cases = []
    validations = []
    provenance = []
    comparisons = []
    for case in CASES:
        label, task, model, _ = case
        case_dir = root / f"{label}_{task}_s11"
        threshold = load(case_dir / "threshold_results.json")
        episodes = {row["resolved_planner_name"]: row for row in threshold["episodes"]}
        if set(episodes) != {"greedy", "horizon2"}:
            raise RuntimeError(f"Matched pair missing: {case_dir}")
        arms = {planner: arm(episodes[planner], threshold) for planner in ("greedy", "horizon2")}
        for episode in episodes.values():
            validations.append(validate_episode(episode, threshold))
        greedy, h2 = arms["greedy"], arms["horizon2"]
        old = original(case)
        reproduction = {}
        for planner in ("greedy", "horizon2"):
            prompt_same = arms[planner]["terminal_prompt"] == old[planner]["terminal_prompt"]
            utility_same = Decimal(str(arms[planner]["terminal_utility"])) == Decimal(str(old[planner]["terminal_utility"]))
            reproduction[planner] = {"original": old[planner], "terminal_prompt_reproduced": prompt_same,
                                     "terminal_utility_reproduced": utility_same,
                                     "exact_terminal_reproduction": prompt_same and utility_same}
        comparison = {
            "case": label, "task": task, "model": model, "seed": 11,
            "trajectory_divergence": greedy["actions"] != h2["actions"],
            "posterior_ranking_divergence": greedy["posterior_ranking"] != h2["posterior_ranking"],
            "shortlist_membership_divergence": set(greedy["shortlist"]) != set(h2["shortlist"]),
            "terminal_prompt_divergence": greedy["terminal_prompt"] != h2["terminal_prompt"],
            "incremental_terminal_utility": Decimal(str(h2["terminal_utility"])) - Decimal(str(greedy["terminal_utility"])),
            "reproduction": reproduction,
        }
        comparisons.append(comparison)
        cases.append({"case": label, "task": task.upper(), "model": model, "seed": 11,
                      **arms, "mechanism_comparison": comparison,
                      "evaluation_sets": {"selection_item_ids": threshold["meta"]["selection_item_ids"],
                                          "terminal_test_item_ids": threshold["meta"]["terminal_test_item_ids"]},
                      "source_threshold_results": (case_dir / "threshold_results.json").as_posix()})
        provenance.append({"case": label, "model": model, "cache_path": None,
                           "fresh_api_responses": True, "cross_run_cache_reuse": False,
                           "shared_burn_in_within_pair": True,
                           "source_hashes": threshold["meta"]["source_hashes"],
                           "threshold_results_sha256": sha256(case_dir / "threshold_results.json")})
    status = "VALID" if all(row["status"] == "VALID" for row in validations) else "INVALID"
    results = {"experiment": "finalization_mechanism_analysis", "configuration": "historical_ratio_1_60_320_60",
               "status": status, "cases": cases, "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    budget = {"status": status, "expected": {"burn_in": 60, "search_max": 320, "selection": 60, "total_max": 440},
              "episodes": validations}
    execution = {"status": status, "fresh_api_responses": True, "cache_path": None,
                 "cross_run_cache_reuse": False, "cases": provenance}
    comparison = {"status": status, "cases": comparisons,
                  "original_results_modified": False}
    write(root / "finalization_mechanism_results.json", results)
    write(root / "budget_validation_report.json", budget)
    write(root / "execution_provenance.json", execution)
    write(root / "original_vs_rerun_comparison.json", comparison)
    if status != "VALID":
        raise RuntimeError("Strict finalization validation failed; see budget_validation_report.json")
    return {"status": status, "episodes": len(validations), "root": root.as_posix()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    print(json.dumps(analyze(args.results_root), indent=2))


if __name__ == "__main__":
    main()
