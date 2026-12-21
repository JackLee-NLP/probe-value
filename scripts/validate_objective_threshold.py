"""Run the offline objective-validity threshold in its required fail-closed order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from probe_then_edit.repro_audit.common import write_json
from probe_then_edit.repro_audit.complete_replay import run_complete_replay
from probe_then_edit.repro_audit.objective_artifacts import (
    generate_objective_artifacts, write_specification,
)


def _run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/objective_validity"))
    parser.add_argument("--b1-repetitions", type=int, default=100)
    parser.add_argument("--skip-b1-replay", action="store_true", help="Diagnostic only; never authorizes smoke")
    args = parser.parse_args()
    python = sys.executable
    authorization_path = args.out / "empirical_smoke_authorization.json"
    authorization_path.parent.mkdir(parents=True, exist_ok=True)
    authorization_path.unlink(missing_ok=True)
    payload = {
        "objective_tests_pass": False,
        "behavioral_tests_pass": "0/6",
        "regression_pass": False,
        "b1_replay_pass": False,
        "authorized": False,
        "phase_d_authorized": False,
    }
    try:
        _run([python, "-m", "pytest", "tests/test_horizon2_objective.py", "-q"])
        generated = generate_objective_artifacts(args.out)
        write_specification(args.out, generated)
        payload["objective_tests_pass"] = generated["accepted"]
        _run([python, "scripts/run_repro_audit.py", "phase-b2-threshold", "--out", str(args.out / "behavioral")])
        behavioral = json.loads((args.out / "behavioral" / "threshold_synthetic_results.json").read_text())
        behavioral_count = sum(test["passed"] for test in behavioral["tests"])
        payload["behavioral_tests_pass"] = f"{behavioral_count}/6"
        _run([python, "-m", "pytest", "tests", "-q"])
        payload["regression_pass"] = True
        b1_pass = False
        if not args.skip_b1_replay:
            replay_result = run_complete_replay(
                Path("results/repro_audit/phase_b1_fixture_generation/replay_fixture.json"),
                args.out / "b1_replay", Path("protocol.yaml"),
                repetitions=args.b1_repetitions,
            )
            b1_pass = replay_result.get("acceptance_passed") is True
        payload["b1_replay_pass"] = b1_pass
        authorized = all([
            generated["accepted"], behavioral_count == 6, b1_pass,
        ])
        payload["authorized"] = authorized
        write_json(authorization_path, payload)
        write_specification(
            args.out, generated, empirical_smoke_authorized=authorized,
        )
        if not authorized:
            raise RuntimeError("Objective threshold did not authorize empirical smoke")
        print("Offline objective threshold: PASS; limited smoke authorized; Phase D remains BLOCKED")
    except Exception:
        payload["authorized"] = False
        payload["phase_d_authorized"] = False
        write_json(authorization_path, payload)
        raise


if __name__ == "__main__":
    main()
