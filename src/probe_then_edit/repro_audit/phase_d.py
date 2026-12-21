"""Phase D: conditional seed-67 greedy cold-start trials with paid opt-in."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from probe_then_edit import EpisodeRunner, GreedyPolicy

from .common import audit_provenance, canonical_hash, load_json, write_csv, write_json
from .phase_c import clopper_pearson
from .recording_adapter import RecordingOpenRouterAdapter
from .replay import make_protocol


def prerequisites_met(phase_b1_summary: Path, phase_c_summary: Path) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if phase_b1_summary.exists():
        b1 = load_json(phase_b1_summary)
        episodes = b1.get("episodes", [])
        complete = [episode for episode in episodes if episode.get("n_complete", 0) > 0]
        if not complete:
            reasons.append("Phase B1 has no complete terminal replay; local terminal determinism is unverified.")
        if any(episode.get("local_terminal_determinism") is not True for episode in complete):
            reasons.append("Phase B1 complete replay is not locally deterministic.")
        if b1.get("acceptance_passed") is not True:
            reasons.append("Phase B1 complete-fixture acceptance has not passed.")
    else:
        reasons.append(f"Phase B1 complete-fixture summary is missing: {phase_b1_summary}")
    if phase_c_summary.exists():
        c = load_json(phase_c_summary)
        if not any(row.get("raw_variation_count", 0) > 0 or row.get("semantic_variation_count", 0) > 0 for row in c):
            reasons.append("Phase C observed no raw or semantic variation.")
    else:
        reasons.append(f"Phase C summary is missing: {phase_c_summary}")
    return not reasons, reasons


def _first_divergence(records: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> dict[str, Any]:
    for index, (left, right) in enumerate(zip(records, baseline)):
        if left["canonical_request_hash"] != right["canonical_request_hash"]:
            return {"request_index": index, "kind": "canonical_request_differs"}
        if left["raw_sha256"] != right["raw_sha256"]:
            return {"request_index": index, "kind": "raw_response_differs",
                    "left_request_hash": left["canonical_request_hash"],
                    "right_request_hash": right["canonical_request_hash"]}
    if len(records) != len(baseline):
        return {"request_index": min(len(records), len(baseline)), "kind": "request_count_differs"}
    return {"request_index": None, "kind": "none observed"}


def run_phase_d(out_root: Path, protocol_path: Path, dataset_path: Path,
                trials: int = 10, seed: int = 67, d_select_size: int = 20,
                model: str = "openai/gpt-4o-mini", provider: str = "openai",
                execute: bool = False, ignore_prerequisites: bool = False,
                phase_b1_summary: Path = Path("results/repro_audit/phase_b1_complete/replay_summary.json"),
                phase_c_summary: Path = Path("results/repro_audit/phase_c/api_isolation_summary.json")) -> dict[str, Any]:
    if trials < 1:
        raise ValueError("trials must be positive")
    eligible, reasons = prerequisites_met(phase_b1_summary, phase_c_summary)
    plan = {
        "seed": seed, "planner": "greedy", "trials": trials, "d_select_size": d_select_size,
        "model": model, "provider": provider, "allow_fallbacks": False,
        "checkpoint_restore": False, "cross_trial_cache": False, "max_workers": 1,
        "prerequisites_met": eligible, "prerequisite_reasons": reasons,
        "prerequisites_bypassed_for_authorized_diagnostic": ignore_prerequisites,
        "interpretation_limit": "Variation is consistent with stochastic/backend response variation; not proof of pure random API jitter.",
    }
    write_json(out_root / "cold_start_plan.json", plan)
    if not execute:
        return {**plan, "status": "dry_run"}
    if not eligible and not ignore_prerequisites:
        raise RuntimeError("Phase-D prerequisites failed: " + " ".join(reasons))

    from adapters.api_model import get_openrouter_api_key
    from adapters.api_model_patch import score_gsm8k
    from adapters.data_loader import build_splits, load_gsm8k
    from scripts.run_threshold_check import PROMPTS, REGISTRY, make_threshold_actions

    records = load_gsm8k(dataset_path)
    splits = build_splits(records, task="gsm8k", seed=11)
    search_ids = [row["id"] for row in splits["D_search"]]
    select_ids = [row["id"] for row in splits["D_select"]]
    questions = {row["id"]: row["question"] for row in records}
    answers = {row["id"]: row["answer"] for row in records}
    prompts = {prompt.hash: prompt.text for prompt in PROMPTS.values()}
    api_key = get_openrouter_api_key(model)
    trial_rows: list[dict[str, Any]] = []
    baseline_requests: list[dict[str, Any]] | None = None

    for trial in range(trials):
        trial_dir = out_root / f"trial_{trial:02d}"
        if trial_dir.exists():
            raise FileExistsError(f"Refusing to reuse trial directory: {trial_dir}")
        trial_dir.mkdir(parents=True, exist_ok=False)
        forbidden = list(trial_dir.glob("*.json")) + list(trial_dir.glob("*.state.json"))
        if forbidden:
            raise RuntimeError(f"Cold-start directory is not empty: {forbidden}")
        rng = np.random.default_rng(90210 + seed)
        select_slice = list(rng.choice(select_ids, size=d_select_size, replace=False))
        adapter = RecordingOpenRouterAdapter(
            api_key=api_key, model=model, prompt_registry=prompts,
            gold_lookup=answers, question_lookup=questions, scorer_fn=score_gsm8k,
            output_path=trial_dir / "requests.json", provider=provider, seed=seed,
        )
        protocol = make_protocol(protocol_path, d_select_size)
        launch = {
            "trial": trial, "seed": seed, "planner": "greedy",
            "checkpoint_existed_before_launch": False, "cache_existed_before_launch": False,
            "protocol_hash": protocol.hash, "dataset_sha256": canonical_hash(records),
            "d_search_ids": search_ids, "d_select_slice_ids": select_slice,
            "audit_environment": audit_provenance(Path.cwd()),
        }
        write_json(trial_dir / "launch_provenance.json", launch)
        runner = EpisodeRunner(
            episode_id=f"repro_greedy_s{seed}_trial{trial:02d}", protocol=protocol,
            actions=make_threshold_actions(), registry=REGISTRY, model_adapter=adapter,
            example_difficulties=np.zeros(len(search_ids)), d_search_ids=search_ids,
            d_select_slice_ids=select_slice, seed=seed, checkpoint_path=None,
        )
        result = runner.run(GreedyPolicy(), "greedy")
        # Include exact order/slices and selection observations for full replay.
        fixture = {
            "episode_id": runner.episode_id, "task": "gsm8k", "seed": seed,
            "planner": "greedy", "d_select_size": d_select_size,
            "final_prompt": result["final_prompt_hash"], "log": result["log"],
            "d_search_ids": search_ids, "d_select_slice_ids": select_slice,
            "example_difficulties": {example_id: 0.0 for example_id in search_ids},
            "observations": [{"episode_id": runner.episode_id,
                "action_id": "recorded", "prompt_hash": row["prompt_hash"],
                "example_id": row["example_id"], "score": row["score"],
                "stratum": {"difficulty": 0.0}} for row in adapter.records],
        }
        write_json(trial_dir / "replay_fixture.json", fixture)
        divergence = _first_divergence(adapter.records, baseline_requests) if baseline_requests is not None else {"request_index": None, "kind": "baseline trial"}
        if baseline_requests is None:
            baseline_requests = adapter.records
        trial_rows.append({
            "trial": trial, "final_prompt": result["final_prompt_hash"],
            "action_sequence": ">".join(step["chosen_action"] for step in result["log"]),
            "n_requests": len(adapter.records), "n_request_errors": sum(bool(row["error"]) for row in adapter.records),
            "first_divergence_request_index": divergence["request_index"], "first_divergence_kind": divergence["kind"],
            "actual_providers": sorted({str(row["actual_provider"]) for row in adapter.records}),
            "system_fingerprints": sorted({str(row["system_fingerprint"]) for row in adapter.records}),
        })
        write_csv(out_root / "cold_start_trials.csv", trial_rows)

    counts = Counter(row["final_prompt"] for row in trial_rows)
    varying = sum(count > 0 for count in counts.values()) > 1
    lower, upper = clopper_pearson(max(counts.values(), default=0), len(trial_rows)) if trial_rows else (0.0, 0.0)
    summary = {
        **plan, "status": "complete", "terminal_prompt_counts": dict(counts),
        "cross_trial_terminal_variation_observed": varying,
        "n_trials": len(trial_rows),
        "note": "Ten trials detect existence, not a precise population flip rate. See per-trial raw-response divergence.",
        "largest_terminal_share_exact_ci95": [lower, upper],
    }
    write_json(out_root / "cold_start_summary.json", summary)
    lines = [
        "# Phase D Cold-Start Greedy Trials", "", f"- Trials: **{len(trial_rows)}**",
        f"- Terminal prompts: **{dict(counts)}**",
        f"- Cross-trial terminal variation observed: **{varying}**", "",
        summary["interpretation_limit"], "",
        "This single-seed result does not establish that API variation generally obscures planner effects.",
    ]
    (out_root / "cold_start_trials.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_d"))
    parser.add_argument("--protocol", type=Path, default=Path("protocol.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("data/gsm8k_test.json"))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--execute", action="store_true", help="Authorize paid cold-start API trials")
    parser.add_argument("--ignore-prerequisites", action="store_true", help="Explicitly run as a diagnostic despite unmet thresholds; not confirmatory")
    parser.add_argument("--phase-b1-summary", type=Path, default=Path("results/repro_audit/phase_b1_complete/replay_summary.json"))
    parser.add_argument("--phase-c-summary", type=Path, default=Path("results/repro_audit/phase_c/api_isolation_summary.json"))
    args = parser.parse_args()
    result = run_phase_d(args.out, args.protocol, args.dataset, trials=args.trials, seed=args.seed,
                         provider=args.provider, execute=args.execute, ignore_prerequisites=args.ignore_prerequisites,
                         phase_b1_summary=args.phase_b1_summary, phase_c_summary=args.phase_c_summary)
    print(f"Phase D status={result['status']} output={args.out}")


if __name__ == "__main__":
    main()
