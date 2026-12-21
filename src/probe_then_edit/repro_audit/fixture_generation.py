"""Generate one complete, paid seed-67 greedy fixture for Phase B1.

This is fixture construction, not a confirmatory Phase-D trial.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from probe_then_edit import EpisodeRunner, GreedyPolicy

from .common import audit_provenance, canonical_hash, file_hash, load_json, write_json
from .recording_adapter import RecordingOpenRouterAdapter
from .replay import make_protocol


def _action_for_observation(record: dict[str, Any], actions: list[Any], runner: EpisodeRunner,
                            observation_index: int) -> tuple[str, str]:
    """Recover phase/action from the runner's deterministic request schedule."""
    cursor = 0
    ordered = sorted((a for a in actions if a.id in {"burn_p0", "burn_pa", "q_pair"}), key=lambda a: a.id)
    ordered += [next(a for a in actions if a.id == step["chosen_action"]) for step in runner.log]
    for action in ordered:
        phase = "burn_in" if action.id in {"burn_p0", "burn_pa", "q_pair"} else "search"
        count = action.cost
        if cursor <= observation_index < cursor + count:
            return action.id, phase
        cursor += count
    selection_start = cursor
    del selection_start
    return "selection", "selection"


def build_fixture(record: dict[str, Any], requests: list[dict[str, Any]],
                  protocol_path: Path, dataset_path: Path, registry: dict[str, Any]) -> dict[str, Any]:
    observations = []
    for index, request in enumerate(requests):
        observations.append({
            "observation_index": index,
            "episode_id": record["episode_id"],
            "action_id": request.get("action_id", "recorded"),
            "phase": request.get("phase", "unrecorded"),
            "prompt_hash": request["prompt_hash"], "example_id": request["example_id"],
            "score": request["score"], "stratum": {"difficulty": 0.0},
            "canonical_request_hash": request["canonical_request_hash"],
            "actual_provider": request.get("actual_provider"),
            "system_fingerprint": request.get("system_fingerprint"),
        })
    return {
        **record, "fixture_version": 1, "fixture_purpose": "phase_b1_fixture_generation",
        "protocol_hash": record["protocol_hash"], "protocol_file_sha256": file_hash(protocol_path),
        "dataset_sha256": file_hash(dataset_path), "prompt_registry": registry,
        "prompt_registry_sha256": canonical_hash(registry),
        "observations": observations, "request_order": [r["canonical_request_hash"] for r in requests],
    }


def fixture_coverage(fixture: dict[str, Any], protocol_path: Path) -> dict[str, Any]:
    """Execute one offline replay and verify complete search+selection coverage."""
    from .replay import replay_episode
    result = replay_episode(fixture, protocol_path)
    selection_observations = [o for o in fixture["observations"] if o.get("phase") == "selection"]
    return {
        "complete": result["status"] == "complete",
        "status": result["status"], "reason": result["reason"],
        "n_observations": len(fixture["observations"]),
        "n_selection_observations": len(selection_observations),
        "n_canonical_requests": len(fixture["request_order"]),
        "exact_observation_order_recorded": all(
            o.get("observation_index") == i for i, o in enumerate(fixture["observations"])),
        "final_prompt": result["final_prompt"],
        "expected_final_prompt": fixture["final_prompt"],
        "terminal_matches_fixture": result["final_prompt"] == fixture["final_prompt"],
    }


def generate_fixture(out_dir: Path, protocol_path: Path, dataset_path: Path,
                     provider: str, execute: bool = False, seed: int = 67,
                     d_select_size: int = 20, model: str = "openai/gpt-4o-mini") -> dict[str, Any]:
    plan = {
        "purpose": "phase_b1_fixture_generation", "task": "gsm8k", "seed": seed,
        "planner": "greedy", "d_select_size": d_select_size, "trials": 1,
        "provider": provider, "fallback": False, "checkpoint_restore": False,
        "cross_run_cache": False, "workers": 1, "paid_execution": execute,
        "not_a_phase_d_trial": True,
    }
    write_json(out_dir / "fixture_generation_plan.json", plan)
    if not execute:
        return {**plan, "status": "dry_run"}
    if (out_dir / "replay_fixture.json").exists() or (out_dir / "fixture_coverage.json").exists():
        raise FileExistsError(
            f"Completed fixture artifacts already exist in {out_dir}; use a new --out directory."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    from adapters.api_model import get_openrouter_api_key
    from adapters.api_model_patch import score_gsm8k
    from adapters.data_loader import build_splits, load_gsm8k
    from scripts.run_threshold_check import PROMPTS, REGISTRY, make_threshold_actions

    records = load_gsm8k(dataset_path)
    splits = build_splits(records, task="gsm8k", seed=11)
    search_ids = [row["id"] for row in splits["D_search"]]
    select_ids = [row["id"] for row in splits["D_select"]]
    rng = np.random.default_rng(90210 + seed)
    select_slice = list(rng.choice(select_ids, size=d_select_size, replace=False))
    prompts = {prompt.hash: prompt.text for prompt in PROMPTS.values()}
    registry = {prompt.hash: {"text": prompt.text, "components": prompt.components,
                              "parent_hash": prompt.parent_hash, "edit_id": prompt.edit_id}
                for prompt in PROMPTS.values()}
    protocol = make_protocol(protocol_path, d_select_size)
    monitor_started = time.monotonic()
    expected_calls = 400 + protocol.raw["shortlist"]["k"] * d_select_size

    def progress(event: str, payload: dict[str, Any]) -> None:
        elapsed = max(time.monotonic() - monitor_started, 1e-9)
        if event == "started":
            print(f"[Fixture] START request {payload['request_index'] + 1}/{expected_calls} "
                  f"example={payload['example_id']} prompt={payload['prompt_hash'][:8]}",
                  flush=True)
            return
        if event == "resumed":
            print(f"[Fixture] RESUMED request {payload['request_index'] + 1}/{expected_calls} "
                  f"example={payload['example_id']} (no API call)", flush=True)
            return
        completed = payload["request_index"] + 1
        rate = completed / elapsed
        eta = (expected_calls - completed) / rate if rate else None
        eta_text = "unknown" if eta is None else f"{eta / 60:.1f} min"
        print(f"[Fixture] DONE {completed}/{expected_calls} | "
              f"latency={payload['latency_seconds']:.1f}s | elapsed={elapsed / 60:.1f} min | "
              f"ETA={eta_text} | correct={payload['score']['correctness']} | "
              f"error={payload['error'] or 'none'}", flush=True)

    adapter = RecordingOpenRouterAdapter(
        api_key=get_openrouter_api_key(model), model=model, prompt_registry=prompts,
        gold_lookup={r["id"]: r["answer"] for r in records},
        question_lookup={r["id"]: r["question"] for r in records}, scorer_fn=score_gsm8k,
        output_path=out_dir / "requests.json", provider=provider, seed=seed,
        progress_callback=progress, resume=True,
    )
    launch = {
        **plan, "protocol_hash": protocol.hash, "dataset_sha256": file_hash(dataset_path),
        "prompt_registry_sha256": canonical_hash(registry),
        "d_search_ids": search_ids, "d_select_slice_ids": select_slice,
        "example_difficulties": {eid: 0.0 for eid in search_ids},
        "audit_environment": audit_provenance(Path.cwd()),
    }
    write_json(out_dir / "launch_provenance.json", launch)
    runner = EpisodeRunner(
        episode_id="phase_b1_fixture_greedy_s67", protocol=protocol,
        actions=make_threshold_actions(), registry=REGISTRY, model_adapter=adapter,
        example_difficulties=np.zeros(len(search_ids)), d_search_ids=search_ids,
        d_select_slice_ids=select_slice, seed=seed, checkpoint_path=None,
    )
    result = runner.run(GreedyPolicy(), "greedy", verbose=False)
    record = {
        "episode_id": runner.episode_id, "task": "gsm8k", "seed": seed,
        "planner": "greedy", "d_select_size": d_select_size,
        "final_prompt": result["final_prompt_hash"], "log": result["log"],
        "d_search_ids": search_ids, "d_select_slice_ids": select_slice,
        "example_difficulties": {eid: 0.0 for eid in search_ids},
        "protocol_hash": protocol.hash,
    }
    # Label observations by deterministic schedule, including selection calls.
    actions = make_threshold_actions()
    schedule: list[tuple[str, str, int]] = []
    for action in sorted((a for a in actions if a.id in {"burn_p0", "burn_pa", "q_pair"}), key=lambda a: a.id):
        schedule.append((action.id, "burn_in", action.cost))
    for step in result["log"]:
        action = next(a for a in actions if a.id == step["chosen_action"])
        schedule.append((action.id, "search", action.cost))
    for request in adapter.records:
        index = request["request_index"]
        cursor = 0
        action_id, phase = "selection", "selection"
        for candidate_id, candidate_phase, count in schedule:
            if cursor <= index < cursor + count:
                action_id, phase = candidate_id, candidate_phase
                break
            cursor += count
        request["action_id"], request["phase"] = action_id, phase
    write_json(out_dir / "requests.json", adapter.records)
    fixture = build_fixture(record, adapter.records, protocol_path, dataset_path, registry)
    write_json(out_dir / "replay_fixture.json", fixture)
    coverage = fixture_coverage(fixture, protocol_path)
    write_json(out_dir / "fixture_coverage.json", coverage)
    if not coverage["complete"] or not coverage["terminal_matches_fixture"]:
        raise RuntimeError(f"Fixture coverage failed: {coverage}")
    return {**plan, "status": "complete", "coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_b1_fixture_generation"))
    parser.add_argument("--protocol", type=Path, default=Path("protocol.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("data/gsm8k_test.json"))
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--execute", action="store_true", help="Authorize one paid fixture-generation episode")
    args = parser.parse_args()
    result = generate_fixture(args.out, args.protocol, args.dataset, args.provider, args.execute)
    print(f"Fixture generation status={result['status']} output={args.out}")


if __name__ == "__main__":
    main()
