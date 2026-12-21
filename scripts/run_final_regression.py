"""Run and record the final offline regression verdict from its exit code."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    output = Path("results/final_regression.txt")
    command = [sys.executable, "-m", "pytest", "tests", "-q"]
    completed = subprocess.run(command, capture_output=True, text=True)
    output.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    record = {
        "status": "PASS" if completed.returncode == 0 else "FAIL",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": "python -m pytest tests -q", "returncode": completed.returncode,
        "output_file": output.as_posix(),
    }
    Path("results/final_regression.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(completed.stdout, end="")
    print(record)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
