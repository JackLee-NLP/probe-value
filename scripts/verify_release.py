"""Run offline checks for the source and frozen evidence without API calls."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from analyze_strict_finalization import analyze
from audit_case_a_posterior import reconstruct


ROOT = Path(__file__).resolve().parent.parent


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    completed = subprocess.run(
        command, cwd=ROOT, check=False, capture_output=True, text=True,
    )
    if completed.returncode:
        print(completed.stdout, end="", flush=True)
        print(completed.stderr, end="", flush=True)
        raise subprocess.CalledProcessError(completed.returncode, command)


def main() -> None:
    output = ROOT / "results" / "validation"
    output.mkdir(parents=True, exist_ok=True)
    run([
        sys.executable,
        "scripts/validate_objective_threshold.py",
        "--out",
        str(output / "objective_validity"),
        "--b1-repetitions",
        "100",
    ])

    strict_root = ROOT / "results" / "finalization_audit_strict"
    with tempfile.TemporaryDirectory(prefix="probe-release-strict-") as temporary:
        strict_copy = Path(temporary) / "strict"
        shutil.copytree(strict_root, strict_copy)
        try:
            analyze(strict_copy)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Strict audit unexpectedly accepted the missing Case A posterior")
        report = json.loads((strict_copy / "budget_validation_report.json").read_text(encoding="utf-8"))
        invalid = [row for row in report["episodes"] if row["status"] != "VALID"]
        expected_id = "strict_gsm8k_greedy_s11_d20"
        if len(invalid) != 1 or invalid[0]["episode_id"] != expected_id:
            raise RuntimeError(f"Unexpected strict-audit failures: {invalid}")
        failed_checks = [name for name, passed in invalid[0]["checks"].items() if not passed]
        if failed_checks != ["posterior_evidence_present"]:
            raise RuntimeError(f"Unexpected Case A failed checks: {failed_checks}")
    print("Strict audit expected defect: PASS", flush=True)

    case_a = reconstruct(
        strict_root / "A_gsm8k_s11" / "checkpoints" / "threshold_gsm8k_greedy_s11_d20.json"
    )
    if case_a["status"] != "PASS" or case_a["api_calls"] != 0:
        raise RuntimeError("Case A offline reconstruction failed")
    case_a_path = output / "case_a_greedy_offline_audit.json"
    case_a_path.write_text(json.dumps(case_a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("RELEASE CHECK: PASS")
    print("- Objective threshold, behavioral controls, regression, and 100 complete replays passed")
    print("- Strict audit has only the documented Case A saved-posterior defect")
    print("- Case A primary Laplace fit and shortlist reconstructed offline: PASS")


if __name__ == "__main__":
    main()
