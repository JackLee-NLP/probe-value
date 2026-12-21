"""Run only the authorized corrected-Horizon-2 GSM8K smoke configuration.

This command makes paid API calls only with --execute and a valid offline threshold
artifact. It never expands into Phase D.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from probe_then_edit.objectives import HORIZON2_OBJECTIVE_VERSION, OBJECTIVE_FORMULA_HASH

SEEDS = (11, 41, 67)


def _source_provenance() -> dict[str, str]:
    """Record a commit when available, otherwise hash the executable sources."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"git_commit": commit, "provenance_mode": "git"}
    except (OSError, subprocess.CalledProcessError):
        digest = hashlib.sha256()
        source_paths = sorted([
            *ROOT.glob("src/probe_then_edit/**/*.py"),
            *ROOT.glob("scripts/*.py"),
            *ROOT.glob("adapters/*.py"),
            ROOT / "protocol.yaml",
        ])
        for path in source_paths:
            digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return {
            "git_commit": "unavailable_not_a_git_repository",
            "git_diff_hash": "unavailable_not_a_git_repository",
            "source_tree_hash": digest.hexdigest(),
            "provenance_mode": "source_tree_hash",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorization", type=Path, default=Path("results/repro_audit/objective_validity/empirical_smoke_authorization.json"))
    parser.add_argument("--out", type=Path, default=Path("results/corrected_h2_smoke"))
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Run one thresholded seed; use 67 first")
    args = parser.parse_args()
    selected_seeds = (args.seed,) if args.seed is not None else SEEDS
    plan = {
        "dataset": "GSM8K", "seeds": list(selected_seeds),
        "planners": ["horizon2"], "requested_legacy_planner": "tvoi",
        "resolved_planner": "horizon2", "objective_version": HORIZON2_OBJECTIVE_VERSION,
        "objective_formula_hash": OBJECTIVE_FORMULA_HASH,
        "d_select_size": 20, "cold_start": True, "resume": False,
        "cached_planner_decisions": False, "phase_d": False,
    }
    if not args.execute:
        print(json.dumps({"status": "dry_run", **plan}, indent=2))
        return
    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    required = {
        "objective_tests_pass": True,
        "behavioral_tests_pass": "6/6",
        "regression_pass": True,
        "b1_replay_pass": True,
        "authorized": True,
    }
    if any(authorization.get(key) != value for key, value in required.items()):
        raise RuntimeError("Empirical smoke is not authorized; no model/API calls made")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Cold-start output directory must be empty")
    provenance = _source_provenance()
    for seed in selected_seeds:
        seed_dir = args.out / f"seed_{seed}"
        if seed_dir.exists():
            raise FileExistsError(f"Refusing checkpoint/cache reuse: {seed_dir}")
        seed_dir.mkdir(parents=True, exist_ok=False)
        metadata = {**plan, "seed": seed, **provenance}
        (seed_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        command = [
            sys.executable, "scripts/run_threshold_check.py", "--tasks", "gsm8k",
            "--seeds", str(seed), "--planners", "tvoi", "--d-select-size", "20",
            "--results-dir", str(seed_dir / "results"),
        ]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join([
            str(ROOT), str(ROOT / "src"), environment.get("PYTHONPATH", ""),
        ])
        subprocess.run(command, check=True, cwd=ROOT, env=environment)
        summary_path = seed_dir / "results" / "threshold_results.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        episodes = summary.get("episodes", [])
        results = summary.get("results", [])
        if len(episodes) != 1 or len(results) != 1:
            raise RuntimeError(
                f"Seed {seed}: expected one episode and one terminal result, "
                f"got episodes={len(episodes)}, results={len(results)}"
            )
        episode = episodes[0]
        result = results[0]
        utility = result.get("terminal_utility", result.get("Acc"))
        if (episode.get("status") != "completed"
                or not episode.get("log") or not episode.get("final_prompt")
                or episode.get("objective_version") != HORIZON2_OBJECTIVE_VERSION
                or episode["final_prompt"] != result.get("final_prompt")
                or utility is None):
            raise RuntimeError(f"Seed {seed}: episode/result acceptance failed")
        print("SEED_ACCEPTED", {
            "seed": seed, "n_steps": episode["n_steps"],
            "final_prompt": episode["final_prompt"][:8],
            "terminal_utility": utility,
            "persisted_episode_count": len(episodes),
            "persisted_result_count": len(results),
        }, flush=True)


if __name__ == "__main__":
    main()
