"""Replay one complete fixture 100 times and enforce Phase-B1 acceptance."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .common import canonical_hash, load_json, write_csv, write_json
from .replay import replay_episode, summarize_replays


def _first_divergence(results: list[dict[str, Any]], expected: dict[str, Any]) -> dict[str, Any] | None:
    baseline = next((r for r in results if r["status"] == "complete"), None)
    for trial, result in enumerate(results):
        reasons = []
        if result["status"] != "complete":
            reasons.append(f"status={result['status']}: {result['reason']}")
        if baseline is not None:
            if result["action_sequence"] != baseline["action_sequence"]:
                index = next((i for i, (a, b) in enumerate(zip(result["action_sequence"], baseline["action_sequence"])) if a != b),
                             min(len(result["action_sequence"]), len(baseline["action_sequence"])))
                reasons.append(f"first action divergence at step {index}")
            if result["final_prompt"] != baseline["final_prompt"]:
                reasons.append("terminal prompt differs")
        if result["final_prompt"] != expected.get("final_prompt"):
            reasons.append("terminal differs from recorded fixture")
        if reasons:
            return {"trial": trial, "reasons": reasons, "result": result,
                    "baseline": baseline, "fixture_sha256": canonical_hash(expected)}
    return None


def run_complete_replay(fixture_path: Path, out_dir: Path, protocol_path: Path,
                        repetitions: int = 100) -> dict[str, Any]:
    fixture = load_json(fixture_path)
    results = []
    for trial in range(repetitions):
        result = replay_episode(fixture, protocol_path, fixture_path=fixture_path)
        results.append(result)
        print(f"[Phase B1 complete] {trial + 1}/{repetitions} status={result['status']} "
              f"terminal={str(result['final_prompt'])[:8]}", flush=True)
    summary = summarize_replays(results)
    acceptance = {
        "n_complete_100": summary["n_complete"] == repetitions,
        "n_search_only_0": summary["n_search_only"] == 0,
        "n_incomplete_0": summary["n_incomplete"] == 0,
        "unique_terminal_prompts_1": len(summary["unique_terminal_prompts"]) == 1,
        "unique_action_sequences_1": len(summary["unique_action_sequences"]) == 1,
        "local_terminal_determinism": summary["local_terminal_determinism"] is True,
        "local_action_determinism": summary["local_action_determinism"] is True,
    }
    passed = all(acceptance.values())
    payload = {
        "fixture": str(fixture_path), "fixture_sha256": canonical_hash(fixture),
        "repetitions_requested": repetitions, "execution_mode": "literal",
        "acceptance": acceptance, "acceptance_passed": passed,
        "episodes": [{"episode_id": fixture["episode_id"], "planner": fixture["planner"],
                      "seed": fixture["seed"], **summary}],
    }
    write_json(out_dir / "replay_summary.json", payload)
    write_csv(out_dir / "replay_trials.csv", [{
        "trial": i, "status": r["status"], "final_prompt": r["final_prompt"],
        "action_sequence": ">".join(r["action_sequence"]), "reason": r["reason"],
    } for i, r in enumerate(results)])
    divergence = _first_divergence(results, fixture)
    if not passed:
        write_json(out_dir / "first_divergence.json", divergence or {"reason": "Acceptance failed; see replay summary."})
    lines = [
        "# Phase B1 Complete-Fixture Replay", "",
        f"- Fixture: `{fixture_path}`", f"- Repetitions: **{repetitions}**",
        f"- Complete: **{summary['n_complete']}**", f"- Search only: **{summary['n_search_only']}**",
        f"- Incomplete: **{summary['n_incomplete']}**",
        f"- Unique terminal prompts: **{len(summary['unique_terminal_prompts'])}**",
        f"- Unique action sequences: **{len(summary['unique_action_sequences'])}**",
        f"- Acceptance: **{'PASS' if passed else 'FAIL'}**", "",
        "Every repetition executed the complete search and terminal selection offline.",
    ]
    (out_dir / "fixed_observation_replay.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path("results/repro_audit/phase_b1_fixture_generation/replay_fixture.json"))
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_b1_complete"))
    parser.add_argument("--protocol", type=Path, default=Path("protocol.yaml"))
    parser.add_argument("--repetitions", type=int, default=100)
    args = parser.parse_args()
    result = run_complete_replay(args.fixture, args.out, args.protocol, args.repetitions)
    print(f"Complete replay acceptance={'PASS' if result['acceptance_passed'] else 'FAIL'} output={args.out}")
    raise SystemExit(0 if result["acceptance_passed"] else 1)


if __name__ == "__main__":
    main()
