"""Run the frozen Phase A-D reproducibility diagnostics.

Examples (from the repository root):
  python scripts/run_repro_audit.py phase-a
  python scripts/run_repro_audit.py phase-b1 --repetitions 100
  python scripts/run_repro_audit.py phase-b2
  python scripts/run_repro_audit.py phase-c                 # manifest only
  python scripts/run_repro_audit.py phase-d                 # plan only

Paid execution additionally requires --execute and, for Phase C, --provider.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

COMMANDS = {
    "phase-a": "probe_then_edit.repro_audit.phase_a",
    "phase-b1": "probe_then_edit.repro_audit.phase_b1",
    "phase-b1-fixture": "probe_then_edit.repro_audit.fixture_generation",
    "phase-b1-complete": "probe_then_edit.repro_audit.complete_replay",
    "phase-b2": "probe_then_edit.repro_audit.phase_b2",
    "phase-b2-threshold": "probe_then_edit.repro_audit.threshold_synthetic",
    "phase-c": "probe_then_edit.repro_audit.phase_c",
    "phase-d": "probe_then_edit.repro_audit.phase_d",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f"Usage: python scripts/run_repro_audit.py {{{','.join(COMMANDS)}}} [options]")
    from importlib import import_module
    command = sys.argv[1]
    sys.argv = [f"run_repro_audit.py {command}", *sys.argv[2:]]
    import_module(COMMANDS[command]).main()


if __name__ == "__main__":
    main()
