from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "extract_frozen_results", Path(__file__).parents[1] / "scripts" / "extract_frozen_results.py"
)
extract = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extract
assert SPEC.loader is not None
SPEC.loader.exec_module(extract)


def _episode(task, seed, planner, prompt, utility, actions, costs, *, ratio=1.0):
    return {
        "task": task, "seed": seed, "d_select_size": 20,
        "planner": planner, "resolved_planner_name": planner,
        "final_prompt": prompt, "terminal_utility": utility,
        "adaptive_spent": 80 + sum(costs), "probe_cost_ratio": ratio, "burn_in_spent": 80,
        "log": [{"chosen_action": action, "chosen_role": "probe" if action.startswith("q_") else "edit",
                 "remaining": 80 + sum(costs) - sum(costs[:index + 1])}
                for index, (action, cost) in enumerate(zip(actions, costs))],
    }


def _result(task, seed, planner, prompt, utility, episode):
    return {"task": task, "seed": seed, "d_select_size": 20, "planner": planner,
            "resolved_planner_name": planner, "final_prompt": prompt,
            "terminal_utility": utility, "adaptive_spent": episode["adaptive_spent"]}


def _evaluation(prompt, outcomes):
    return {"accuracy": sum(outcomes.values()) / len(outcomes), "n_items": len(outcomes),
            "per_item": [{"example_id": key, "correctness": value, "raw": "retained"} for key, value in outcomes.items()]}


def _write_pair(root: Path, task: str, seed: int, h2_outcomes=None, greedy_outcomes=None,
                *, h2_prompt="h" * 64, greedy_prompt="g" * 64, missing_h2_cost=False):
    condition = root / ("second_task_corrected_static" if task == "ifbench" else f"{task}_10")
    seed_dir = condition / f"seed_{seed}"
    seed_dir.mkdir(parents=True)
    h2_outcomes = h2_outcomes or {"a": 1, "b": 1}
    greedy_outcomes = greedy_outcomes or {"a": 1, "b": 0}
    h2_utility = sum(h2_outcomes.values()) / len(h2_outcomes)
    greedy_utility = sum(greedy_outcomes.values()) / len(greedy_outcomes)
    h2 = _episode(task, seed, "horizon2", h2_prompt, h2_utility,
                  ["q_pair", "edit_F"], [20, 20])
    if missing_h2_cost:
        del h2["probe_cost_ratio"]
    greedy = _episode(task, seed, "greedy", greedy_prompt, greedy_utility,
                      ["edit_F", "edit_F"], [20, 20])
    results = [_result(task, seed, "horizon2", h2_prompt, h2_utility, h2),
               _result(task, seed, "greedy", greedy_prompt, greedy_utility, greedy)]
    value = {"episodes": [h2, greedy], "results": results,
             "terminal_evaluations": {h2_prompt: _evaluation(h2_prompt, h2_outcomes),
                                      greedy_prompt: _evaluation(greedy_prompt, greedy_outcomes)}}
    (seed_dir / "threshold_results.json").write_text(json.dumps(value), encoding="utf-8")
    checkpoints = seed_dir / "checkpoints"
    checkpoints.mkdir()
    for episode in (h2, greedy):
        (checkpoints / f"threshold_{task}_{episode['planner']}_s{seed}_d20.json").write_text(json.dumps(episode), encoding="utf-8")
    pair = {"seed": seed, "d_select_size": 20, "h2_terminal": h2_prompt, "greedy_terminal": greedy_prompt,
            "h2_utility": h2_utility, "greedy_utility": greedy_utility,
            "h2_n_probe": 1, "h2_probe_spent": 20, "h2_edit_spent": 20, "h2_probe_budget_fraction": 0.5}
    summary_name = "summary.json" if task == "ifbench" else "matched_summary.json"
    (condition / summary_name).write_text(json.dumps({"rows": [pair]}), encoding="utf-8")


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _freeze(root: Path):
    files = [{"path": path.relative_to(root.parent.parent).as_posix(),
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
             for path in sorted(root.rglob("*.json"))]
    manifest = root.parent / "FINAL_ARTIFACT_MANIFEST.json"
    manifest.write_text(json.dumps({"files": files}), encoding="utf-8")


def test_pipeline_offline_fail_closed_and_reproducible(tmp_path):
    root = tmp_path / "results" / "experiment_package"
    for task in ("gsm8k", "ifbench"):
        _write_pair(root, task, 11)
        _write_pair(root, task, 23, {"a": 1, "b": 1}, {"a": 1, "b": 1},
                    h2_prompt="g" * 64, greedy_prompt="g" * 64)
    _freeze(root)
    sources = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*.json")}
    out = tmp_path / "derived"
    first = extract.run(root, out)
    assert first["status"] == "COMPLETE_WITH_SUPPRESSIONS"
    assert first["offline"] and first["api_calls_performed"] == 0
    census = _read_csv(out / "outcome_census.csv")
    assert sum(int(row["total_pairs"]) for row in census if row["scope"] == "condition") == 4
    assert next(row for row in census if row["scope"] == "pooled")["positive"] == "2"
    assert next(row for row in census if row["scope"] == "pooled")["zero"] == "2"
    transitions = _read_csv(out / "item_transitions.csv")
    assert len(transitions) == 2
    assert all(row["verification_flag"] == "True" for row in transitions)
    availability = json.loads((out / "availability_report.json").read_text())
    assert availability["A1"]["available"] is False
    assert availability["A3"]["available"] is True
    stage = _read_csv(out / "stagewise.csv")
    assert all(row["posterior_ranking_retained"] == "False" for row in stage)
    for path, before in sources.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    deterministic_files = ["outcome_census.csv", "probe_allocation.csv", "dispersion.csv", "item_transitions.csv", "stagewise.csv", "availability_report.json"]
    before = {name: (out / name).read_bytes() for name in deterministic_files}
    extract.run(root, out)
    assert all((out / name).read_bytes() == before[name] for name in deterministic_files)


def test_missing_h2_drops_pair_and_missing_cost_does_not_impute(tmp_path):
    root = tmp_path / "results" / "experiment_package"
    _write_pair(root, "gsm8k", 11, missing_h2_cost=True)
    seed_dir = root / "gsm8k_10" / "seed_11"
    result = json.loads((seed_dir / "threshold_results.json").read_text())
    result["results"] = [row for row in result["results"] if row["planner"] == "greedy"]
    (seed_dir / "threshold_results.json").write_text(json.dumps(result), encoding="utf-8")
    # Remove the summary fallback as well: this source is an incomplete pair.
    (root / "gsm8k_10" / "matched_summary.json").write_text(json.dumps({"rows": []}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="V3"):
        extract.run(root, tmp_path / "derived")
    manifest = json.loads((tmp_path / "derived" / "extraction_manifest.json").read_text())
    assert manifest["status"] == "FAIL"
    assert any(event["event"] == "PAIR_DROPPED" for event in manifest["exclusion_log"])


def test_cost_accounting_uses_decimal_and_explicit_fraction():
    row = extract.action_cost({"chosen_action": "q_pair"}, "q_pair", Decimal("0.5"))
    assert row == Decimal("10")
    assert extract.decimal_value(0.1) == Decimal("0.1")
    assert extract.decimal_value(None) is None
    assert extract.decimal_value(True) is None


def test_denominator_failure_is_isolated_not_imputed(tmp_path):
    root = tmp_path / "results" / "experiment_package"
    _write_pair(root, "gsm8k", 11)
    path = root / "gsm8k_10" / "seed_11" / "threshold_results.json"
    value = json.loads(path.read_text())
    for record in value["results"] + value["episodes"]:
        if record["planner"] == "horizon2":
            record["terminal_utility"] = 0.333
    prompt = value["results"][0]["final_prompt"]
    value["terminal_evaluations"][prompt]["accuracy"] = 0.333
    path.write_text(json.dumps(value), encoding="utf-8")
    summary_path = root / "gsm8k_10" / "matched_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["rows"][0]["h2_utility"] = 0.333
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    _freeze(root)
    with pytest.raises(RuntimeError, match="V3"):
        extract.run(root, tmp_path / "derived")
    manifest = json.loads((tmp_path / "derived" / "extraction_manifest.json").read_text())
    assert manifest["integrity_checks"]["V1"]["isolated"] >= 1
    assert next(row for row in _read_csv(tmp_path / "derived" / "outcome_census.csv") if row["scope"] == "pooled")["status"].startswith("UNAVAILABLE")
    rows = _read_csv(tmp_path / "derived" / "denominator_integrity.csv")
    assert any(row["status"] == "FAIL" and row["excluded_from_aggrethresholds"] == "True" for row in rows)


def test_full_hash_identity_detects_distinct_common_prefixes():
    pairs = [{"h2_terminal": "abcdef012345", "greedy_terminal": "abcdef099999"}]
    collisions = extract.prefix_collisions(pairs)
    assert len(collisions) == 1
    assert collisions[0]["left"] != collisions[0]["right"]
