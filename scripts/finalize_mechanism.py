"""Freeze the three completed cost-ratio summaries after hash validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("results/experiment_package/mechanism")
RATIOS = (0.5, 1.0, 2.0)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_hash(value) -> str:
    # Match run_experiment_package._hash, which created FROZEN.json.
    blob = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main() -> None:
    rows = []
    for ratio in RATIOS:
        root = ROOT / f"ratio_{ratio}"
        summary = load(root / "matched_summary.json")
        frozen = load(root / "FROZEN.json")
        if summary.get("status") != "PASS" or summary.get("matched_pairs") != 5:
            raise RuntimeError(f"Ratio {ratio}: incomplete or failed summary")
        if len(summary.get("rows", [])) != 5:
            raise RuntimeError(f"Ratio {ratio}: expected five rows")
        if frozen.get("summary_sha256") != canonical_hash(summary):
            raise RuntimeError(f"Ratio {ratio}: summary hash mismatch")
        if frozen.get("phase_d_authorized") is not False:
            raise RuntimeError(f"Ratio {ratio}: Phase D authorization violation")
        rows.append({
            "probe_cost_ratio": ratio,
            "matched_pairs": summary["matched_pairs"],
            "mean_probe_count": sum(row["h2_n_probe"] for row in summary["rows"]) / 5,
            "mean_probe_budget_fraction": sum(row["h2_probe_budget_fraction"] for row in summary["rows"]) / 5,
            "mean_incremental_gain": summary["mean_incremental_gain"],
            "positive_negative_zero": summary["positive_negative_zero"],
            "trajectory_divergence_rate": summary["trajectory_divergence_rate"],
            "terminal_divergence_rate": summary["terminal_divergence_rate"],
            "bootstrap_mean_gain_ci95": summary["bootstrap_mean_gain_ci95"],
            "summary_sha256": frozen["summary_sha256"],
        })
    overview = {
        "status": "PASS", "stage": "cost_ratio_mechanism", "ratios": list(RATIOS),
        "rows": rows, "phase_d_authorized": False, "new_experiments_authorized": False,
    }
    overview_hash = canonical_hash(overview)
    (ROOT / "mechanism_overview.json").write_text(json.dumps(overview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "FINAL_FROZEN.json").write_text(json.dumps({
        "status": "PASS", "overview_sha256": overview_hash,
        "new_experiments_authorized": False, "phase_d_authorized": False,
    }, indent=2) + "\n", encoding="utf-8")
    print("MECHANISM_FROZEN", {"ratios": len(rows), "overview_sha256": overview_hash})


if __name__ == "__main__":
    main()
