"""Offline analysis of instrumented finalization reruns; makes no API calls.

Usage:
    python scripts/analyze_finalization_mechanism.py

Reads only frozen original results, finalization-audit artifacts, and local data.
Writes finalization_mechanism_results.json. Missing evidence is marked MISSING;
it is never inferred from another run or from a prompt hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

DEFAULT_AUDIT = Path("results/finalization_audit")
DEFAULT_ORIGINAL = Path("results/experiment_package")
DEFAULT_OUTPUT = Path("results/finalization_audit/finalization_mechanism_results.json")
CASES = (
    {"case": "terminal_collapse", "task": "gsm8k", "model": "openai/gpt-4o-mini",
     "seed": 11, "directory": "gsm8k_gpt4omini_s11", "original": "gsm8k_10"},
    {"case": "positive_terminal_value", "task": "ifbench", "model": "openai/gpt-4o-mini",
     "seed": 11, "directory": "ifbench_gpt4omini_s11", "original": "second_task_corrected_static"},
    {"case": "negative_terminal_value", "task": "ifbench", "model": "deepseek/deepseek-v4.1-flash-1017",
     "seed": 11, "directory": "ifbench_deepseek_s11", "original": "second_model_deepseek/ifbench"},
)
REQUIRED_FINALIZATION = (
    "posterior_mean_ranking", "posterior_means", "posterior_variances",
    "candidate_ranking", "v0_scores", "shortlist", "selection_scores",
    "selection_item_ids", "terminal_prompt_hash",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path, sources: list[dict[str, Any]]) -> Any:
    if not path.is_file():
        raise RuntimeError(f"Required frozen artifact is missing: {path}")
    sources.append({"path": path.as_posix(), "sha256": sha256(path)})
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def decimal_text(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    return str(Decimal(str(value)))


def require(record: dict[str, Any], fields: tuple[str, ...], context: str) -> None:
    missing = [key for key in fields if key not in record or record[key] is None]
    if missing:
        raise RuntimeError(f"{context}: missing required fields {missing}")


def original_rows(original_root: Path, case: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    directory = original_root / case["original"]
    if case["task"] == "ifbench" and case["model"] == "openai/gpt-4o-mini":
        summary = load(directory / "summary.json", sources)
        rows = [row for row in summary["rows"] if row["seed"] == case["seed"]]
        by_planner = {row["resolved_planner_name"]: row for row in rows}
        return {
            planner: {"terminal_prompt": by_planner[planner]["final_prompt"],
                      "terminal_utility": by_planner[planner]["terminal_utility"]}
            for planner in ("greedy", "horizon2")
        }
    summary = load(directory / "matched_summary.json", sources)
    row = next(row for row in summary["rows"] if row["seed"] == case["seed"])
    return {
        "greedy": {"terminal_prompt": row["greedy_terminal"], "terminal_utility": row["greedy_utility"]},
        "horizon2": {"terminal_prompt": row["h2_terminal"], "terminal_utility": row["h2_utility"]},
    }


def local_records(task: str, path: Path) -> list[dict[str, Any]]:
    """Read the same local records as the experiment loader, without datasets."""
    if task == "gsm8k":
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise RuntimeError(f"GSM8K local data must be a JSON list: {path}")
        return records
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            records.append({
                "id": str(item["key"]), "question": item["prompt"],
                "answer": "", "instruction_id_list": item["instruction_id_list"],
                "kwargs": item["kwargs"],
                "instruction_family": item["instruction_id_list"][0],
            })
    return records


def frozen_split(task: str, sources: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Recompute deterministic IDs from required local data; never download."""
    from probe_then_edit import DatasetPartitioner

    data_path = ROOT / ("data/gsm8k_test.json" if task == "gsm8k" else "IFBench/data/IFBench_test.jsonl")
    if not data_path.is_file():
        raise RuntimeError(f"Local frozen dataset is required; downloads are forbidden: {data_path}")
    records = local_records(task, data_path)
    group_key = "instruction_family" if task == "ifbench" else "supporting_document_combination"
    sizes = ({"D_source": 30, "D_H1": 30, "D_search": 100,
              "D_select": 60, "D_mechanism": 30, "D_test": 50}
             if task == "ifbench" else
             {"D_source": 150, "D_H1": 150, "D_search": 300,
              "D_select": 150, "D_mechanism": 150, "D_test": 300})
    splits = DatasetPartitioner(task=task, group_key=group_key).partition(records, sizes=sizes, seed=11)
    sources.append({"path": data_path.as_posix(), "sha256": sha256(data_path)})
    return {name: [str(row["id"]) for row in splits[name]] for name in ("D_select", "D_test")}


def selection_ids(seed: int, d_select_ids: list[str], size: int) -> list[str]:
    rng = np.random.default_rng(90210 + seed)
    return [str(value) for value in rng.choice(d_select_ids, size=size, replace=False)]


def execution_provenance(case_dir: Path, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify observed monitor events; do not infer freshness from cache size."""
    log_path = case_dir.parent / "live_progress.log"
    if not log_path.is_file():
        return {"status": "UNAVAILABLE", "reason": "live_progress.log not retained",
                "fresh_api_calls": None, "cache_hits": None,
                "deterministic_replay": False,
                "note": "No claim of fresh calls or replay can be made without monitor evidence."}
    sources.append({"path": log_path.as_posix(), "sha256": sha256(log_path)})
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # Cache initialization is present in the persisted child output even when
    # launcher START/RESUME lines were not written to the shared log.
    case_events: list[str] = []
    active = False
    for line in text.splitlines():
        if "[cache] loaded" in line and "entries from" in line:
            active = f"{case_dir.name}\\api_cache.json" in line or f"{case_dir.name}/api_cache.json" in line
        if active and (" API_CALL " in line or " CACHE_HIT " in line):
            case_events.append(line)
    fresh = sum(" API_CALL " in line for line in case_events)
    cached = sum(" CACHE_HIT " in line for line in case_events)
    return {
        "status": "OBSERVED" if case_events else "UNAVAILABLE",
        "fresh_api_calls": fresh if case_events else None,
        "cache_hits": cached if case_events else None,
        "deterministic_replay": False,
        "execution_type": "live_model_requests_with_persistent_response_cache" if fresh else "cache_only_observed" if cached else "unverified",
        "note": "API_CALL denotes a request not found in the local response cache; CACHE_HIT denotes reuse of a previously stored response. This is not an archived-observation replay. Counts cover retained monitor lines, including resumed attempts.",
        "monitor_log": log_path.as_posix(),
    }


def extract_arm(case: dict[str, Any], case_dir: Path, planner: str,
                result: dict[str, Any], split: dict[str, list[str]],
                sources: list[dict[str, Any]]) -> dict[str, Any]:
    requested = "tvoi" if planner == "horizon2" else planner
    checkpoint = case_dir / "checkpoints" / f"threshold_{case['task']}_{requested}_s{case['seed']}_d20.json"
    episode = load(checkpoint, sources)
    require(episode, ("task", "seed", "final_prompt", "log", "observations", "finalization",
                      "adaptive_spent", "burn_in_spent", "selection_spent"), str(checkpoint))
    finalization = episode["finalization"]
    require(finalization, REQUIRED_FINALIZATION, str(checkpoint))
    if episode["task"] != case["task"] or episode["seed"] != case["seed"]:
        raise RuntimeError(f"Identity mismatch: {checkpoint}")
    if finalization["terminal_prompt_hash"] != episode["final_prompt"]:
        raise RuntimeError(f"Terminal identity mismatch: {checkpoint}")
    if result["final_prompt"] != episode["final_prompt"]:
        raise RuntimeError(f"Result/checkpoint terminal mismatch: {checkpoint}")
    expected_selection = selection_ids(case["seed"], split["D_select"], episode["d_select_size"])
    actual_selection = [str(value) for value in finalization["selection_item_ids"]]
    terminal = result.get("terminal_evaluation")
    require(terminal, ("n_items", "per_item", "accuracy"), f"terminal evaluation {checkpoint}")
    test_ids = [str(row["example_id"]) for row in terminal["per_item"]]
    actions = [step["chosen_action"] for step in episode["log"]]
    action_costs = [step["chosen_cost"] for step in episode["log"]]
    remaining = [step["remaining"] for step in episode["log"]]
    search_observations = [row for row in episode["observations"] if row.get("action_id") not in {"burn_p0", "burn_pa"}]
    search_calls = sum(int(row.get("target_calls", 1)) for row in search_observations)
    return {
        "actions": actions,
        "action_costs": action_costs,
        "remaining_budget": remaining,
        "posterior_ranking": finalization["posterior_mean_ranking"],
        "posterior_expected_utility": finalization["posterior_means"],
        "posterior_variance": finalization["posterior_variances"],
        "v0_policy_ranking": finalization["candidate_ranking"],
        "v0_policy_scores": finalization["v0_scores"],
        "shortlist": finalization["shortlist"],
        "selection_scores": finalization["selection_scores"],
        "terminal_prompt": episode["final_prompt"],
        "terminal_utility": result["terminal_utility"],
        "search_calls": search_calls,
        "search_observation_count": len(search_observations),
        "adaptive_spent": episode["adaptive_spent"],
        "burn_in_spent": episode["burn_in_spent"],
        "selection_spent": episode["selection_spent"],
        "selection_item_ids": actual_selection,
        "selection_set_matches_frozen": actual_selection == expected_selection,
        "terminal_test_item_ids": test_ids,
        "terminal_test_set_matches_frozen": test_ids == split["D_test"],
        "terminal_test_n": terminal["n_items"],
        "source_checkpoint": checkpoint.as_posix(),
        "resumed_from_checkpoint": episode.get("resumed_from_checkpoint", False),
    }


def compare(greedy: dict[str, Any], horizon2: dict[str, Any]) -> dict[str, Any]:
    delta = Decimal(str(horizon2["terminal_utility"])) - Decimal(str(greedy["terminal_utility"]))
    return {
        "trajectory_divergence": greedy["actions"] != horizon2["actions"],
        "posterior_ranking_divergence": greedy["posterior_ranking"] != horizon2["posterior_ranking"],
        "v0_policy_ranking_divergence": greedy["v0_policy_ranking"] != horizon2["v0_policy_ranking"],
        "shortlist_divergence": greedy["shortlist"] != horizon2["shortlist"],
        "shortlist_membership_divergence": set(greedy["shortlist"]) != set(horizon2["shortlist"]),
        "selection_score_differences": {
            h: decimal_text(Decimal(str(horizon2["selection_scores"][h])) - Decimal(str(greedy["selection_scores"][h])))
            for h in sorted(set(greedy["selection_scores"]) & set(horizon2["selection_scores"]))
        },
        "terminal_prompt_divergence": greedy["terminal_prompt"] != horizon2["terminal_prompt"],
        "terminal_utility_delta": decimal_text(delta),
        "search_calls_equal": greedy["search_calls"] == horizon2["search_calls"],
        "search_call_difference_h2_minus_greedy": horizon2["search_calls"] - greedy["search_calls"],
        "stage_chain": "posterior_ranking -> shortlist -> terminal_prompt -> terminal_utility",
    }


def analyze(audit_root: Path, original_root: Path, output: Path) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    cases = []
    for case in CASES:
        case_dir = audit_root / case["directory"]
        threshold = load(case_dir / "threshold_results.json", sources)
        require(threshold, ("results", "episodes", "terminal_evaluations", "meta"), str(case_dir))
        if threshold["meta"].get("target_model") != case["model"]:
            raise RuntimeError(f"Model provenance mismatch: {case_dir}")
        results = {row["resolved_planner_name"]: row for row in threshold["results"]}
        if set(results) != {"greedy", "horizon2"}:
            raise RuntimeError(f"Matched pair incomplete: {case_dir}")
        split = frozen_split(case["task"], sources)
        arms = {}
        for planner in ("greedy", "horizon2"):
            result = dict(results[planner])
            result["terminal_evaluation"] = threshold["terminal_evaluations"].get(result["final_prompt"])
            arms[planner] = extract_arm(case, case_dir, planner, result, split, sources)
        original = original_rows(original_root, case, sources)
        reproduction = {}
        for planner in ("greedy", "horizon2"):
            prompt_same = arms[planner]["terminal_prompt"] == original[planner]["terminal_prompt"]
            utility_same = Decimal(str(arms[planner]["terminal_utility"])) == Decimal(str(original[planner]["terminal_utility"]))
            reproduction[planner] = {
                "original_terminal_prompt": original[planner]["terminal_prompt"],
                "original_terminal_utility": decimal_text(original[planner]["terminal_utility"]),
                "terminal_prompt_reproduced": prompt_same,
                "terminal_utility_reproduced": utility_same,
                "exact_terminal_reproduction": prompt_same and utility_same,
            }
        cases.append({
            "case": case["case"], "task": case["task"].upper(), "model": case["model"], "seed": case["seed"],
            **arms,
            "mechanism_comparison": compare(arms["greedy"], arms["horizon2"]),
            "reproduction": reproduction,
            "evaluation_sets": {
                "selection_set_matches_frozen": all(arm["selection_set_matches_frozen"] for arm in arms.values()),
                "terminal_test_set_matches_frozen": all(arm["terminal_test_set_matches_frozen"] for arm in arms.values()),
                "selection_n": len(arms["greedy"]["selection_item_ids"]),
                "terminal_test_n": arms["greedy"]["terminal_test_n"],
                "selection_ids_sha256": hashlib.sha256(json.dumps(arms["greedy"]["selection_item_ids"]).encode()).hexdigest(),
                "terminal_test_ids_sha256": hashlib.sha256(json.dumps(arms["greedy"]["terminal_test_item_ids"]).encode()).hexdigest(),
            },
            "execution": execution_provenance(case_dir, sources),
            "source_threshold_results": (case_dir / "threshold_results.json").as_posix(),
        })
    result = {
        "experiment": "finalization_mechanism_analysis",
        "status": "COMPLETE",
        "offline_analysis": True,
        "api_calls_performed_by_analysis": 0,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "analysis_script": {"path": Path(__file__).as_posix(), "sha256": sha256(Path(__file__))},
        "cases": cases,
        "sources": sources,
        "notes": [
            "Posterior expected utility is the posterior predictive correctness mean, not realized terminal test utility.",
            "Posterior variance is x^T covariance x at difficulty zero; it is not a variance of terminal utility.",
            "Rerun evidence is reported separately from the original frozen experiments and does not overwrite them.",
            "Fresh API calls and cache hits are counted from retained monitor events, not inferred from cache size.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = analyze(args.audit_root, args.original_root, args.output)
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]),
                      "output": args.output.as_posix(), "api_calls": 0}, indent=2))


if __name__ == "__main__":
    main()
