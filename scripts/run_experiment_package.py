"""Run and aggrethreshold the preregistered experiment package in thresholded stages.

Only --execute makes model/API calls. Each stage requires the preceding stage's
frozen PASS artifact. Phase D is never invoked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

GSM8K_SEEDS = (11, 23, 37, 41, 53, 67, 79, 97, 113, 131)
REMAINING_SEEDS = (23, 37, 53, 79, 97, 113, 131)
EXTENSION_SEEDS = (11, 23, 37, 41, 53)
COST_RATIOS = (0.5, 1.0, 2.0)
STAGES = ("gsm8k-10", "ifbench-headroom", "second-task", "correct-static", "audit-ifbench", "second-model", "mechanism")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _run(command: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def _controls() -> None:
    python = sys.executable
    _run([python, "-m", "pytest", "tests/test_horizon2_objective.py", "-q"])
    _run([python, "scripts/run_repro_audit.py", "phase-b2-threshold"])
    _run([python, "-m", "pytest", "tests", "-q"])


def _threshold_command(seed: int, planners: list[str], out: Path, model: str | None = None,
                  task: str = "gsm8k", probe_cost_ratio: float | None = None,
                  resume_failed: bool = False) -> list[str]:
    command = [
        sys.executable, "scripts/run_threshold_check.py", "--tasks", task,
        "--seeds", str(seed), "--planners", *planners,
        "--d-select-size", "20", "--results-dir", str(out),
        "--cold-start", "--workers", "1",
    ]
    if model:
        command += ["--model", model]
    if probe_cost_ratio is not None:
        command += ["--probe-cost-ratio", str(probe_cost_ratio)]
    if model and model != "openai/gpt-4o-mini":
        command += ["--disable-reasoning"]
    if resume_failed:
        command += ["--resume-failed"]
    return command


def _episode_metrics(episode: dict) -> dict:
    log = episode.get("log", [])
    actions = [step["chosen_action"] for step in log]
    roles = [step.get("chosen_role") for step in log]

    def actual_cost(step: dict) -> float:
        for container in (step, step.get("planner", {})):
            for key in ("chosen_cost", "action_cost", "cost"):
                if container.get(key) is not None:
                    return float(container[key])
        # Historical artifacts predate per-step cost logging. Their explicit
        # episode-level ratio is the only compatible fallback; never infer a
        # mechanism cost from an action name.
        if "probe_cost_ratio" in episode:
            return 20.0 * episode["probe_cost_ratio"] if step.get("chosen_role") == "probe" else 20.0
        raise RuntimeError("Aggregation requires actual per-step action cost")

    action_costs = [actual_cost(step) for step in log]
    probe_spent = sum(cost for cost, role in zip(action_costs, roles) if role == "probe")
    edit_spent = sum(cost for cost, role in zip(action_costs, roles) if role == "edit")
    margins = [
        step.get("planner", {}).get("selection_margin")
        for step in log if step.get("planner", {}).get("selection_margin") is not None
    ]
    adaptive_spent = episode.get("adaptive_spent")
    if adaptive_spent is None:
        raise RuntimeError("Episode is missing adaptive_spent")
    burn_in_spent = episode.get("burn_in_spent")
    if burn_in_spent is None and "probe_cost_ratio" in episode:
        burn_in_spent = 40.0 + 20.0 * episode["probe_cost_ratio"]
    if burn_in_spent is None:
        raise RuntimeError("Episode is missing burn_in_spent")
    search_spent = float(adaptive_spent) - float(burn_in_spent)
    if abs(probe_spent + edit_spent - search_spent) > 1e-9:
        raise RuntimeError(
            f"Action-cost accounting mismatch: probe={probe_spent}, edit={edit_spent}, search={search_spent}"
        )
    return {
        "n_steps": len(log), "n_probe": roles.count("probe"), "n_edit": roles.count("edit"),
        "probe_spent": probe_spent, "edit_spent": edit_spent,
        "probe_budget_fraction": probe_spent / search_spent if search_spent else 0.0,
        "first_action": actions[0] if actions else None,
        "action_sequence": actions, "action_cost_sequence": action_costs,
        "minimum_selection_margin": min(margins) if margins else None,
    }


def aggrethreshold_pairs(paths: dict[int, Path], out_dir: Path, *, freeze: bool) -> dict:
    rows = []
    item_changes = []
    for seed, path in sorted(paths.items()):
        summary = _load(path / "threshold_results.json")
        episodes = summary.get("episodes", [])
        results = summary.get("results", [])
        if len(episodes) != 2 or len(results) != 2:
            raise RuntimeError(f"Seed {seed}: expected two episodes and terminal results")
        by_planner = {row["resolved_planner_name"]: row for row in results}
        episode_by_planner = {row["resolved_planner_name"]: row for row in episodes}
        if set(by_planner) != {"greedy", "horizon2"}:
            raise RuntimeError(f"Seed {seed}: matched pair missing")
        greedy = by_planner["greedy"]
        h2 = by_planner["horizon2"]
        gain = h2["terminal_utility"] - greedy["terminal_utility"]
        h2_metrics = _episode_metrics(episode_by_planner["horizon2"])
        greedy_metrics = _episode_metrics(episode_by_planner["greedy"])
        rows.append({
            "seed": seed,
            "h2_first_action": h2_metrics["first_action"],
            "greedy_first_action": greedy_metrics["first_action"],
            "h2_terminal": h2["final_prompt"], "greedy_terminal": greedy["final_prompt"],
            "h2_utility": h2["terminal_utility"], "greedy_utility": greedy["terminal_utility"],
            "incremental_gain": gain,
            "terminal_divergence": h2["final_prompt"] != greedy["final_prompt"],
            "trajectory_divergence": h2_metrics["action_sequence"] != greedy_metrics["action_sequence"],
            **{f"h2_{key}": value for key, value in h2_metrics.items()},
        })
        if h2["final_prompt"] != greedy["final_prompt"]:
            evaluations = summary.get("terminal_evaluations", {})
            h2_items = evaluations.get(h2["final_prompt"], {}).get("per_item", [])
            greedy_items = evaluations.get(greedy["final_prompt"], {}).get("per_item", [])
            greedy_by_id = {row["example_id"]: row for row in greedy_items}
            for h2_item in h2_items:
                greedy_item = greedy_by_id.get(h2_item["example_id"])
                if greedy_item is not None and h2_item["correctness"] != greedy_item["correctness"]:
                    item_changes.append({
                        "seed": seed, "example_id": h2_item["example_id"],
                        "greedy_correct": greedy_item["correctness"],
                        "h2_correct": h2_item["correctness"],
                    })
    if len(rows) != len(paths):
        raise RuntimeError("Matched-pair aggregation incomplete")
    gains = np.asarray([row["incremental_gain"] for row in rows], dtype=float)
    rng = np.random.default_rng(20261118)
    bootstrap = np.asarray([
        rng.choice(gains, size=len(gains), replace=True).mean()
        for _ in range(10000)
    ])
    summary = {
        "status": "PASS", "matched_pairs": len(rows),
        "mean_incremental_gain": float(gains.mean()),
        "positive_negative_zero": {
            "positive": int((gains > 1e-12).sum()),
            "negative": int((gains < -1e-12).sum()),
            "zero": int((np.abs(gains) <= 1e-12).sum()),
        },
        "terminal_divergence_rate": float(np.mean([row["terminal_divergence"] for row in rows])),
        "trajectory_divergence_rate": float(np.mean([row["trajectory_divergence"] for row in rows])),
        "bootstrap_mean_gain_ci95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "paired_item_changes": item_changes,
        "rows": rows,
        "phase_d_authorized": False,
    }
    _write(out_dir / "matched_summary.json", summary)
    if freeze:
        _write(out_dir / "FROZEN.json", {
            "status": "PASS", "matched_pairs": len(rows),
            "summary_sha256": _hash(summary), "phase_d_authorized": False,
        })
    return summary


def _require_frozen(path: Path, expected_pairs: int) -> None:
    marker = _load(path)
    if marker.get("status") != "PASS" or marker.get("matched_pairs") != expected_pairs:
        raise RuntimeError(f"Required frozen stage missing or incomplete: {path}")


def _combine_existing_pair(h2_path: Path, greedy_path: Path, out_path: Path) -> None:
    """Combine already evaluated cells offline; never rerun either planner."""
    h2 = _load(h2_path / "threshold_results.json")
    greedy = _load(greedy_path / "threshold_results.json")
    if len(h2.get("episodes", [])) != 1 or len(greedy.get("episodes", [])) != 1:
        raise RuntimeError("Existing matched inputs must each contain one episode")
    if len(h2.get("results", [])) != 1 or len(greedy.get("results", [])) != 1:
        raise RuntimeError("Existing matched inputs must each contain one terminal result")
    combined = {
        "episodes": greedy["episodes"] + h2["episodes"],
        "results": greedy["results"] + h2["results"],
        "tuc_rows": [],
        "terminal_evaluations": {
            **greedy.get("terminal_evaluations", {}),
            **h2.get("terminal_evaluations", {}),
        },
        "provenance": {
            "mode": "offline_existing_matched_pair",
            "h2_source": h2_path.as_posix(), "greedy_source": greedy_path.as_posix(),
            "api_calls_performed": 0,
        },
    }
    _write(out_path / "threshold_results.json", combined)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/experiment_package"))
    parser.add_argument("--model", default="openai/gpt-4o-mini")
    parser.add_argument("--second-model")
    parser.add_argument("--aggrethreshold-only", action="store_true")
    parser.add_argument("--existing-h2-template",
                        default="results/corrected_h2_seed{seed}/seed_{seed}/results")
    parser.add_argument("--existing-greedy-template",
                        default="results/matched_greedy_seed{seed}")
    parser.add_argument("--aggrethreshold-ratio", type=float, choices=COST_RATIOS,
                        help="Aggrethreshold one completed mechanism ratio without API calls")
    parser.add_argument("--resume-failed", action="store_true",
                        help="Resume incomplete mechanism cells; preserve completed cells and frozen ratios")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage == "gsm8k-10":
        stage_dir = args.out / "gsm8k_10"
        paths = {seed: stage_dir / f"seed_{seed}" for seed in GSM8K_SEEDS}
        new_paths = {seed: paths[seed] for seed in REMAINING_SEEDS}
        if args.execute and not args.aggrethreshold_only:
            _controls()
            for seed, path in new_paths.items():
                if path.exists() and any(path.iterdir()):
                    raise FileExistsError(f"Cold-start directory is not empty: {path}")
                _run(_threshold_command(seed, ["greedy", "tvoi"], path, args.model))
        if args.aggrethreshold_only or args.execute:
            for seed in (11, 41, 67):
                _combine_existing_pair(
                    Path(args.existing_h2_template.format(seed=seed)),
                    Path(args.existing_greedy_template.format(seed=seed)),
                    paths[seed],
                )
            aggrethreshold_pairs(paths, stage_dir, freeze=True)
        else:
            print(json.dumps({"stage": args.stage, "new_matched_cells": len(new_paths), "episodes": 2 * len(new_paths)}, indent=2))
        return

    _require_frozen(args.out / "gsm8k_10" / "FROZEN.json", len(GSM8K_SEEDS))
    if args.stage == "ifbench-headroom":
        stage_dir = args.out / "ifbench_headroom"
        plan = {"status": "dry_run", "oracle_minimum_gain": 0.05, "seeds": EXTENSION_SEEDS}
        if not args.execute:
            print(json.dumps(plan, indent=2))
            return
        from adapters.api_model import get_openrouter_api_key
        from adapters.api_model_patch import make_scored_adapter, make_ifbench_scorer
        from adapters.data_loader import load_ifbench, build_splits
        from scripts.run_threshold_check import PROMPTS, evaluate_prompts_on_test
        records = load_ifbench()
        splits = build_splits(records, task="ifbench", seed=11)
        # Screen on D_source + D_H1 + D_search + D_select, disjoint from D_test.
        oracle_records = [
            row for name in ("D_source", "D_H1", "D_search", "D_select")
            for row in splits[name]
        ]
        ids = [row["id"] for row in oracle_records]
        test_ids = [row["id"] for row in splits["D_test"]]
        intersection = sorted(set(ids) & set(test_ids))
        if intersection:
            raise RuntimeError(f"Headroom/D_test overlap: {intersection}")
        adapter = make_scored_adapter(
            api_key=get_openrouter_api_key(args.model), model=args.model,
            prompt_registry={prompt.hash: prompt.text for prompt in PROMPTS.values()},
            gold_lookup={row["id"]: {"scorer_per_example": True, **row} for row in records},
            question_lookup={row["id"]: row["question"] for row in records},
            scorer_fn=make_ifbench_scorer, max_workers=1,
        )
        evaluations = evaluate_prompts_on_test(adapter, [prompt.hash for prompt in PROMPTS.values()], ids)
        static_utility = evaluations[PROMPTS["p0"].hash]["accuracy"]
        oracle_hash = max(evaluations, key=lambda h: evaluations[h]["accuracy"])
        oracle_utility = evaluations[oracle_hash]["accuracy"]
        gain = oracle_utility - static_utility
        passed = gain >= 0.05
        result = {
            "status": "PASS" if passed else "FAIL",
            "static_utility": static_utility, "oracle_utility": oracle_utility,
            "oracle_headroom": gain, "oracle_prompt": oracle_hash,
            "n_items": len(ids), "evaluations": evaluations,
            "headroom_ids_sha256": _hash(ids), "dtest_ids_sha256": _hash(test_ids),
            "intersection_count": len(intersection), "split_builder_seed": 11,
        }
        _write(stage_dir / "headroom.json", result)
        if not passed:
            raise RuntimeError("IFBench oracle headroom below 0.05; replace the task before continuing")
        _write(stage_dir / "FROZEN.json", {"status": "PASS", "matched_pairs": 1, "summary_sha256": _hash(result)})
        return

    if args.stage == "second-task":
        _require_frozen(args.out / "ifbench_headroom" / "FROZEN.json", 1)
        stage_dir = args.out / "second_task"
        paths = {seed: stage_dir / f"seed_{seed}" for seed in EXTENSION_SEEDS}
        planners = ["static", "greedy", "myopic", "tvoi", "uncertainty"]
        if not args.execute:
            print(json.dumps({"stage": args.stage, "seeds": EXTENSION_SEEDS, "planners": planners}, indent=2))
            return
        _controls()
        for seed, path in paths.items():
            if path.exists() and any(path.iterdir()):
                raise FileExistsError(f"Cold-start directory is not empty: {path}")
            _run(_threshold_command(seed, planners, path, args.model, task="ifbench"))
        rows = []
        for seed, path in paths.items():
            summary = _load(path / "threshold_results.json")
            if len(summary.get("episodes", [])) != 5 or len(summary.get("results", [])) != 5:
                raise RuntimeError(f"IFBench seed {seed}: incomplete five-arm result")
            rows.extend(summary["results"])
        result = {"status": "PASS", "matched_pairs": 5, "rows": rows, "phase_d_authorized": False}
        _write(stage_dir / "summary.json", result)
        _write(stage_dir / "FROZEN.json", {"status": "PASS", "matched_pairs": 5, "summary_sha256": _hash(result)})
        return

    if args.stage == "correct-static":
        # Preserve the invalidated stage and reconstruct only independent static
        # rows after auditing adaptive initialization and split disjointness.
        source_dir = args.out / "second_task"
        stage_dir = args.out / "second_task_corrected_static"
        invalid_marker = source_dir / "INVALIDATED_FOR_STATIC_BASELINE_ANALYSIS.json"
        _write(invalid_marker, {
            "reason": "static finalized from post-burn-in belief argmax instead of forcing P0",
            "original_summary_sha256": "941c59f446f0f415cbd519fc2d91364962de68d42ea9ed221a1bab6f1c80a8d7",
        })
        from scripts.run_threshold_check import PROMPTS
        for seed in EXTENSION_SEEDS:
            summary = _load(source_dir / f"seed_{seed}" / "threshold_results.json")
            for episode in summary["episodes"]:
                if episode["planner"] == "static":
                    continue
                if episode.get("declared_p0_hash", PROMPTS["p0"].hash) != PROMPTS["p0"].hash:
                    raise RuntimeError("Adaptive initialization contaminated; rerun all adaptive arms")
        plan = {"status": "dry_run", "static_terminal": PROMPTS["p0"].hash,
                "adaptive_reruns": 0, "static_rows": 5}
        if not args.execute:
            print(json.dumps(plan, indent=2))
            return
        from adapters.api_model import get_openrouter_api_key
        from adapters.api_model_patch import make_scored_adapter, make_ifbench_scorer
        from adapters.data_loader import load_ifbench, build_splits
        from scripts.run_threshold_check import evaluate_prompts_on_test
        records = load_ifbench()
        splits = build_splits(records, task="ifbench", seed=11)
        test_ids = [row["id"] for row in splits["D_test"]]
        adapter = make_scored_adapter(
            api_key=get_openrouter_api_key(args.model), model=args.model,
            prompt_registry={prompt.hash: prompt.text for prompt in PROMPTS.values()},
            gold_lookup={row["id"]: {"scorer_per_example": True, **row} for row in records},
            question_lookup={row["id"]: row["question"] for row in records},
            scorer_fn=make_ifbench_scorer, max_workers=1,
        )
        evaluation = evaluate_prompts_on_test(adapter, [PROMPTS["p0"].hash], test_ids)[PROMPTS["p0"].hash]
        rows = []
        for seed in EXTENSION_SEEDS:
            source = _load(source_dir / f"seed_{seed}" / "threshold_results.json")
            adaptive_episodes = [row for row in source["episodes"] if row["planner"] != "static"]
            adaptive_results = [row for row in source["results"] if row["planner"] != "static"]
            static_episode = {
                "episode_id": f"threshold_ifbench_static_s{seed}_d20", "task": "ifbench",
                "seed": seed, "planner": "static", "requested_planner_name": "static",
                "resolved_planner_name": "static", "objective_version": "not-applicable",
                "d_select_size": 20, "declared_p0_hash": PROMPTS["p0"].hash,
                "initial_active_prompt": PROMPTS["p0"].hash,
                "final_prompt": PROMPTS["p0"].hash, "adaptive_spent": 0,
                "selection_spent": 0, "n_steps": 0, "log": [], "observations": [],
                "status": "completed", "static_semantics": "forced_p0",
            }
            static_result = {
                "task": "ifbench", "seed": seed, "planner": "static",
                "requested_planner_name": "static", "resolved_planner_name": "static",
                "objective_version": "not-applicable", "d_select_size": 20,
                "final_prompt": PROMPTS["p0"].hash, "Acc": evaluation["accuracy"],
                "terminal_utility": evaluation["accuracy"], "n_steps": 0,
                "adaptive_spent": 0, "selection_spent": 0, "status": "completed",
            }
            corrected = {
                **source, "episodes": adaptive_episodes + [static_episode],
                "results": adaptive_results + [static_result],
                "terminal_evaluations": {**source.get("terminal_evaluations", {}), PROMPTS["p0"].hash: evaluation},
            }
            _write(stage_dir / f"seed_{seed}" / "threshold_results.json", corrected)
            rows.extend(corrected["results"])
        result = {
            "status": "PASS", "matched_pairs": 5, "rows": rows,
            "prompt_identity": {
                "predeclared_p0": PROMPTS["p0"].hash,
                "static_terminal": PROMPTS["p0"].hash,
                "oracle_injected_as_initialization": False,
            },
            "phase_d_authorized": False,
        }
        _write(stage_dir / "summary.json", result)
        _write(stage_dir / "FROZEN.json", {"status": "PASS", "matched_pairs": 5, "summary_sha256": _hash(result)})
        return

    if args.stage == "audit-ifbench":
        _require_frozen(args.out / "second_task_corrected_static" / "FROZEN.json", 5)
        from adapters.data_loader import load_ifbench, build_splits
        records = load_ifbench()
        splits = build_splits(records, task="ifbench", seed=11)
        headroom = _load(args.out / "ifbench_headroom" / "headroom.json")
        headroom_ids = {
            str(row["id"]) for name in ("D_source", "D_H1", "D_search", "D_select")
            for row in splits[name]
        }
        test_ids = {str(row["id"]) for row in splits["D_test"]}
        overlap = sorted(headroom_ids & test_ids)
        if overlap:
            raise RuntimeError(f"IFBench headroom/D_test overlap: {overlap}")
        comparisons = {name: [] for name in ("horizon2", "myopic", "uncertainty")}
        for seed in EXTENSION_SEEDS:
            summary = _load(args.out / "second_task_corrected_static" / f"seed_{seed}" / "threshold_results.json")
            results = {row["resolved_planner_name"]: row for row in summary["results"]}
            evaluations = summary["terminal_evaluations"]
            greedy_prompt = results["greedy"]["final_prompt"]
            greedy_items = {row["example_id"]: row for row in evaluations[greedy_prompt]["per_item"]}
            for planner, changes in comparisons.items():
                prompt = results[planner]["final_prompt"]
                for item in evaluations[prompt]["per_item"]:
                    baseline = greedy_items[item["example_id"]]
                    if item["correctness"] != baseline["correctness"]:
                        changes.append({
                            "seed": seed, "example_id": item["example_id"],
                            "greedy_correct": baseline["correctness"],
                            "planner_correct": item["correctness"],
                        })
        audit = {
            "status": "PASS", "headroom_n": len(headroom_ids),
            "d_test_n": len(test_ids), "intersection_count": len(overlap),
            "headroom_ids_sha256": _hash(sorted(headroom_ids)),
            "dtest_ids_sha256": _hash(sorted(test_ids)), "split_builder_seed": 11,
            "paired_item_changes": comparisons,
            "paired_item_change_counts": {name: len(rows) for name, rows in comparisons.items()},
        }
        _write(args.out / "second_task_corrected_static" / "split_item_audit.json", audit)
        _write(args.out / "second_task_corrected_static" / "AUDIT_PASS.json", {
            "status": "PASS", "audit_sha256": _hash(audit),
        })
        print(json.dumps({key: value for key, value in audit.items() if key != "paired_item_changes"}, indent=2))
        return

    if args.stage == "second-model":
        if not args.second_model:
            raise ValueError("--second-model is required")
        _require_frozen(args.out / "second_task_corrected_static" / "FROZEN.json", 5)
        if _load(args.out / "second_task_corrected_static" / "AUDIT_PASS.json").get("status") != "PASS":
            raise RuntimeError("IFBench split/item audit has not passed")
        stage_dir = args.out / "second_model"
        plan = {"tasks": ["gsm8k", "ifbench"], "seeds": EXTENSION_SEEDS,
                "planners": ["greedy", "horizon2"], "model": args.second_model}
        if not args.execute:
            print(json.dumps(plan, indent=2))
            return
        _controls()
        for task in plan["tasks"]:
            paths = {seed: stage_dir / task / f"seed_{seed}" for seed in EXTENSION_SEEDS}
            for seed, path in paths.items():
                if path.exists() and any(path.iterdir()):
                    raise FileExistsError(f"Cold-start directory is not empty: {path}")
                _run(_threshold_command(seed, ["greedy", "tvoi"], path, args.second_model, task=task))
            aggrethreshold_pairs(paths, stage_dir / task, freeze=True)
        return

    _require_frozen(args.out / "second_task_corrected_static" / "FROZEN.json", 5)
    stage_dir = args.out / "mechanism"
    plan = {"task": "gsm8k", "seeds": EXTENSION_SEEDS,
            "planners": ["greedy", "horizon2"], "probe_cost_ratios": COST_RATIOS}
    if args.aggrethreshold_ratio is not None:
        ratio = args.aggrethreshold_ratio
        paths = {seed: stage_dir / f"ratio_{ratio}" / f"seed_{seed}" for seed in EXTENSION_SEEDS}
        aggrethreshold_pairs(paths, stage_dir / f"ratio_{ratio}", freeze=True)
        return
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    _controls()
    for ratio in COST_RATIOS:
        ratio_dir = stage_dir / f"ratio_{ratio}"
        if args.resume_failed and (ratio_dir / "FROZEN.json").exists():
            print("RATIO_ALREADY_FROZEN", ratio, flush=True)
            continue
        paths = {seed: ratio_dir / f"seed_{seed}" for seed in EXTENSION_SEEDS}
        for seed, path in paths.items():
            if path.exists() and any(path.iterdir()) and not args.resume_failed:
                raise FileExistsError(f"Cold-start directory is not empty: {path}")
            _run(_threshold_command(
                seed, ["greedy", "tvoi"], path, args.model,
                probe_cost_ratio=ratio, resume_failed=args.resume_failed,
            ))
        aggrethreshold_pairs(paths, ratio_dir, freeze=True)


if __name__ == "__main__":
    main()
