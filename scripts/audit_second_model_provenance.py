"""Offline provenance audit for second-model artifacts; performs no API calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from probe_then_edit.objectives import HORIZON2_OBJECTIVE_VERSION, OBJECTIVE_FORMULA_HASH
from adapters.data_loader import build_splits, load_gsm8k, load_ifbench

SEEDS = (11, 23, 37, 41, 53)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/experiment_package/second_model"))
    parser.add_argument("--requested-model", required=True)
    args = parser.parse_args()
    expected_sizes = {"gsm8k": 300, "ifbench": 38}
    split_hashes = {}
    for task, loader in (("gsm8k", load_gsm8k), ("ifbench", load_ifbench)):
        splits = build_splits(loader(), task=task, seed=11)
        split_hashes[task] = {
            name: _hash([str(row["id"]) for row in rows])
            for name, rows in splits.items()
        }
    cells = []
    failures = []
    negative_gsm8k = []
    for task in ("gsm8k", "ifbench"):
        for seed in SEEDS:
            path = args.root / task / f"seed_{seed}" / "threshold_results.json"
            summary = _load(path)
            meta = summary.get("meta", {})
            episodes = summary.get("episodes", [])
            results = summary.get("results", [])
            evaluations = summary.get("terminal_evaluations", {})
            denominators = sorted({row.get("n_items") for row in evaluations.values()})
            h2 = [row for row in episodes if row.get("resolved_planner_name") == "horizon2"]
            checks = {
                "requested_model_matches": meta.get("target_model") == args.requested_model,
                "two_episodes": len(episodes) == 2,
                "two_results": len(results) == 2,
                "h2_objective_version": len(h2) == 1 and h2[0].get("objective_version") == HORIZON2_OBJECTIVE_VERSION,
                "denominator_matches": denominators == [expected_sizes[task]],
                "cold_start": all(row.get("cold_start") is True for row in episodes),
            }
            for name, passed in checks.items():
                if not passed:
                    failures.append({"task": task, "seed": seed, "check": name})
            for result in results:
                if result.get("resolved_planner_name") == "horizon2":
                    greedy = next(row for row in results if row["resolved_planner_name"] == "greedy")
                    if task == "gsm8k" and result["terminal_utility"] < greedy["terminal_utility"]:
                        negative_gsm8k.append({"seed": seed, "denominators": denominators})
            cells.append({
                "task": task, "seed": seed, "checks": checks,
                "terminal_denominators": denominators,
                "returned_model": "unverifiable_not_recorded",
                "actual_provider": "unverifiable_not_recorded",
                "system_fingerprint": "unverifiable_not_recorded",
            })
    report = {
        "status": "PASS_WITH_UNVERIFIABLE_PROVIDER_FIELDS" if not failures else "FAIL",
        "requested_model": args.requested_model,
        "returned_model": "unverifiable_not_recorded_by_api_model_patch",
        "actual_provider": "unverifiable_not_recorded_by_api_model_patch",
        "provider_fixed": "unverifiable_no_provider_order_in_request_payload",
        "fallback_disabled": "unverifiable_no_allow_fallbacks_in_request_payload",
        "temperature": 0.0,
        "reasoning_configuration": {"enabled": False},
        "objective_version": HORIZON2_OBJECTIVE_VERSION,
        "objective_formula_hash": OBJECTIVE_FORMULA_HASH,
        "task_split_hashes": split_hashes,
        "expected_terminal_denominators": expected_sizes,
        "negative_gsm8k_cells": negative_gsm8k,
        "cells": cells, "failures": failures,
        "api_calls_performed": 0,
    }
    out = args.root / "provenance_audit.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cells"}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
