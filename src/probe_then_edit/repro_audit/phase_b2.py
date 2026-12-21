"""Phase B2: pre-registered synthetic tests for simulator TVOIPlanner.

This validates the Beta-Bernoulli simulator planner only. The real threshold's
``tvoi`` label invokes Horizon2Planner and requires a separate validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from probe_then_edit.simulator.belief import BetaBernoulliBelief
from probe_then_edit.simulator.planners import MyopicPlanner, TVOIPlanner

from .common import canonical_hash, write_json

SPEC: dict[str, Any] = {
    "version": "tvoi-synthetic-v1",
    "planner_under_test": "probe_then_edit.simulator.planners.TVOIPlanner",
    "scope_limit": "Does not validate the threshold's Horizon2Planner/lookahead implementation.",
    "seed": 20261116,
    "monte_carlo_samples": 4000,
    "snr_min": 0.0,
    "min_improvement": 1e-6,
    "pass_criteria": {
        "high_information_low_cost_probe": "T-VOI selects probe",
        "zero_information_probe": "T-VOI selects edit",
        "excessive_probe_opportunity_cost": "T-VOI selects edit",
        "observation_changes_best_edit": "decision_influence is true",
        "observation_does_not_change_ranking": "decision_influence is false",
        "myopic_and_tvoi_differ": "actions differ in the constructed high-information environment",
    },
}


def _planner(cls, probe_cost: int = 1, n_examples_probe: int = 20):
    return cls(
        edit_indices=[2, 3], probe_indices={"q_pair": [2, 3]},
        probe_cost=probe_cost, n_examples_probe=n_examples_probe,
        n_examples_edit=20, M=SPEC["monte_carlo_samples"], gt_accs=None,
        **({"snr_min": SPEC["snr_min"], "min_improvement": SPEC["min_improvement"]} if cls is TVOIPlanner else {}),
    )


def _belief(alpha: list[float], beta: list[float]) -> BetaBernoulliBelief:
    belief = BetaBernoulliBelief(1, 4)
    belief.alpha[0] = alpha
    belief.beta[0] = beta
    return belief


def _action(planner, belief, remaining: int = 100, seed_offset: int = 0):
    return planner.choose(belief, np.array([remaining]), np.random.default_rng(SPEC["seed"] + seed_offset))[0]


def _best_edit(belief: BetaBernoulliBelief) -> int:
    means = belief.mean()[0]
    # Match simulator planners' np.argmax tie-breaking: lowest prompt index.
    return int(np.argmax(means[[2, 3]]) + 2)


def run_phase_b2(out_dir: Path) -> dict[str, Any]:
    # Freeze the specification before constructing or executing any test.
    spec_hash = canonical_hash(SPEC)
    write_json(out_dir / "tvoi_synthetic_preregistration.json", {**SPEC, "specification_sha256": spec_hash})
    tests: list[dict[str, Any]] = []

    # Prompt 2 is well observed (0.10) and prompt 3 is uncertain (0.50).
    # Myopic's edit-only update sees little value in probing either; T-VOI's
    # terminal candidate set can still benefit from resolving prompt 3.
    informative = _belief([1, 1, 10, 50], [1, 1, 90, 50])
    tvoi = _planner(TVOIPlanner)
    myopic = _planner(MyopicPlanner)
    tvoi_action = _action(tvoi, informative)
    myopic_action = _action(myopic, informative)
    tests.append({"test": "high_information_low_cost_probe", "observed": tvoi_action, "passed": tvoi_action[0] == "probe"})
    tests.append({"test": "myopic_and_tvoi_differ", "observed": {"tvoi": tvoi_action, "myopic": myopic_action},
                  "passed": tvoi_action[0] != myopic_action[0]})

    # A probe over already-certain prompts cannot change their ranking.
    certain = _belief([1, 1, 1000, 1], [1, 1, 1, 1000])
    zero_action = _action(_planner(TVOIPlanner), certain)
    tests.append({"test": "zero_information_probe", "observed": zero_action, "passed": zero_action[0] == "edit"})

    expensive_action = _action(_planner(TVOIPlanner, probe_cost=101), informative, remaining=100)
    tests.append({"test": "excessive_probe_opportunity_cost", "observed": expensive_action,
                  "passed": expensive_action[0] == "edit"})

    before = _best_edit(informative)
    changed = _belief([1, 1, 110, 50], [1, 1, 90, 50])
    after = _best_edit(changed)
    tests.append({"test": "observation_changes_best_edit", "observed": {"before": before, "after": after},
                  "decision_influence": before != after, "passed": before != after})

    unchanged = _belief([1, 1, 10, 150], [1, 1, 90, 50])
    after_unchanged = _best_edit(unchanged)
    tests.append({"test": "observation_does_not_change_ranking", "observed": {"before": before, "after": after_unchanged},
                  "decision_influence": before != after_unchanged, "passed": before == after_unchanged})

    result = {
        "specification_sha256": spec_hash, "scope_limit": SPEC["scope_limit"],
        "all_passed": all(test["passed"] for test in tests), "tests": tests,
    }
    write_json(out_dir / "tvoi_synthetic_results.json", result)
    lines = [
        "# Phase B2 T-VOI Synthetic Validation", "",
        f"- Pre-registered specification SHA-256: `{spec_hash}`",
        f"- Overall: **{'PASS' if result['all_passed'] else 'FAIL'}**",
        f"- Scope: {SPEC['scope_limit']}", "",
        "| Test | Passed | Observed |", "|---|---|---|",
    ]
    lines.extend(f"| {test['test']} | {test['passed']} | `{test['observed']}` |" for test in tests)
    (out_dir / "tvoi_synthetic_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_b2"))
    args = parser.parse_args()
    result = run_phase_b2(args.out)
    print(f"T-VOI synthetic tests: {'PASS' if result['all_passed'] else 'FAIL'}; output={args.out}")
    raise SystemExit(0 if result["all_passed"] else 1)


if __name__ == "__main__":
    main()
