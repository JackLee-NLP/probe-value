"""Phase B1: repeat fixed-observation replay without network access."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .common import canonical_hash, file_hash, load_json, write_csv, write_json
from .replay import MissingObservation, replay_episode, summarize_replays

PLANNERS = ("greedy", "no_probe", "myopic", "uncertainty", "tvoi")
CHECKPOINT_FORMAT_VERSION = 3


def _checkpoint_path(out_dir: Path, episode_id: str) -> Path:
    safe_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in episode_id)
    return out_dir / "checkpoints" / f"{safe_id}.json"


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _load_checkpoint(path: Path, source_sha256: str, repetitions: int,
                     protocol_sha256: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if (payload.get("format_version") != CHECKPOINT_FORMAT_VERSION
            or payload.get("source_sha256") != source_sha256
            or payload.get("repetitions") != repetitions
            or payload.get("protocol_sha256") != protocol_sha256
            or payload.get("execution_mode") != "literal"):
        return []
    return payload.get("results", [])


def _run_trial(record: dict[str, Any], protocol_path: Path, fixture_path: Path) -> dict[str, Any]:
    try:
        return replay_episode(record, protocol_path, fixture_path=fixture_path)
    except (MissingObservation, ValueError, KeyError) as exc:
        return {
            "status": "error", "reason": f"{type(exc).__name__}: {exc}",
            "final_prompt": None, "action_sequence": [],
            "observation_count": 0, "adapter_calls": 0,
            "fixture_path": str(fixture_path),
        }


def run_phase_b1(checkpoint_dir: Path, out_dir: Path, protocol_path: Path,
                 repetitions: int = 100, planners: tuple[str, ...] = PLANNERS,
                 seed: int | None = None, workers: int = 1,
                 resume: bool = True, executor_class=ProcessPoolExecutor) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    execution_mode = "literal"
    protocol_sha256 = file_hash(protocol_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(checkpoint_dir.glob("threshold_*.json"))
    if seed is not None:
        paths = [path for path in paths if f"_s{seed}_" in path.name]
    selected_paths = [
        path for path in paths
        if load_json(path).get("planner") in planners
    ]
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    progress_lock = threading.Lock()
    started = time.monotonic()
    total_trials = len(selected_paths) * repetitions
    completed_trials = 0
    newly_completed = 0
    last_report = 0.0
    for path in selected_paths:
        record = load_json(path)
        episode_id = record.get("episode_id", path.stem)
        source_sha256 = canonical_hash(record)
        checkpoint = _checkpoint_path(out_dir, episode_id)
        results = _load_checkpoint(
            checkpoint, source_sha256, repetitions, protocol_sha256,
        ) if resume else []
        results = results[:repetitions]
        pending = [trial for trial in range(repetitions)
                   if trial >= len(results) or results[trial] is None]
        completed_trials += sum(result is not None for result in results)

        def report(force: bool = False) -> None:
            nonlocal last_report
            now = time.monotonic()
            if not force and now - last_report < 1.0:
                return
            last_report = now
            elapsed = max(now - started, 1e-9)
            rate = newly_completed / elapsed
            remaining = total_trials - completed_trials
            eta = remaining / rate if rate else None
            with progress_lock:
                eta_text = "complete" if remaining == 0 else "estimating" if eta is None else f"{eta / 60:.1f} min"
                print(f"[Phase B1] {completed_trials}/{total_trials} trials completed | "
                      f"new={newly_completed} | {rate:.2f} new/s | ETA {eta_text} | "
                      f"mode={execution_mode} | workers={workers}", flush=True)

        report(force=True)
        if pending:
            # Every pending trial executes the complete replay independently.
            # Processes avoid Python's GIL; only immutable setup is cached in
            # each worker. No result is copied from another repetition.
            with executor_class(max_workers=workers) as executor:
                futures = {
                    executor.submit(_run_trial, record, protocol_path, path): trial
                    for trial in pending
                }
                unsaved = 0
                for future in as_completed(futures):
                    trial = futures[future]
                    result = future.result()
                    while len(results) <= trial:
                        results.append(None)
                    results[trial] = result
                    completed_trials += 1
                    newly_completed += 1
                    unsaved += 1
                    if unsaved >= 5 or completed_trials == total_trials:
                        _write_checkpoint(checkpoint, {
                            "format_version": CHECKPOINT_FORMAT_VERSION,
                            "episode_id": episode_id, "source": str(path),
                            "source_sha256": source_sha256, "protocol_sha256": protocol_sha256,
                            "repetitions": repetitions, "execution_mode": execution_mode,
                            "results": results,
                        })
                        unsaved = 0
                    report()
        results = [result for result in results if result is not None]
        summary = summarize_replays(results)
        summary["execution_mode"] = execution_mode
        summary["unique_executions"] = len(results)
        summaries.append({
            "episode_id": episode_id, "planner": record["planner"],
            "seed": record["seed"], "source": str(path), "source_sha256": source_sha256,
            "checkpoint": str(checkpoint), **summary,
        })
        for trial, result in enumerate(results):
            rows.append({
                "episode_id": episode_id, "planner": record["planner"],
                "seed": record["seed"], "trial": trial, "status": result["status"],
                "final_prompt": result["final_prompt"], "action_sequence": ">".join(result["action_sequence"]),
                "reason": result["reason"],
            })
    write_csv(out_dir / "replay_trials.csv", rows)
    write_json(out_dir / "replay_summary.json", {
        "repetitions_requested": repetitions, "execution_mode": execution_mode,
        "episodes": summaries,
    })
    lines = [
        "# Phase B1 Fixed-Observation Replay", "",
        f"- Requested repetitions per episode: **{repetitions}**",
        f"- Episodes found: **{len(summaries)}**",
        f"- Trials completed: **{completed_trials}/{total_trials}**",
        f"- Execution mode: **{execution_mode}**",
        f"- Workers: **{workers}**; checkpoints: `{out_dir / 'checkpoints'}`", "",
        "No API calls are possible in this phase. Missing observations fail closed.",
        "Every repetition executes the complete replay independently; no result is memoized or cloned.", "",
        "| Episode | Planner | Complete | Search only | Unique terminals | Unique action sequences | Determinism |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['episode_id']} | {summary['planner']} | {summary.get('n_complete', 0)} | "
            f"{summary.get('n_search_only', 0)} | {len(summary.get('unique_terminal_prompts', []))} | "
            f"{len(summary.get('unique_action_sequences', []))} | {summary.get('local_terminal_determinism', 'unverifiable')} |"
        )
    lines.extend(["", "Historical checkpoints omit D_select observations and original cursor order. "
                  "Their `search_only` status is not evidence of local or API determinism."])
    (out_dir / "fixed_observation_replay.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"episodes": summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("results/threshold_check/checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_b1"))
    parser.add_argument("--protocol", type=Path, default=Path("protocol.yaml"))
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--planners", nargs="+", choices=PLANNERS, default=list(PLANNERS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Independent replay processes; every repetition is fully executed.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore existing Phase-B1 checkpoints and restart all trials.")
    args = parser.parse_args()
    result = run_phase_b1(
        args.checkpoints, args.out, args.protocol, args.repetitions,
        tuple(args.planners), args.seed, workers=args.workers,
        resume=not args.no_resume,
    )
    print(f"Replayed {len(result['episodes'])} episodes; output={args.out}")


if __name__ == "__main__":
    main()
