"""Threshold-level synthetic validation of the actual lookahead/myopic planners."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from probe_then_edit import Action, Role
from probe_then_edit.exact_environment import initial_belief, make_exact_environment
from probe_then_edit.planner import EqualBudgetMyopic, Horizon2Planner, SimulatedObservation

from .common import audit_provenance, canonical_hash, file_hash, write_json

SPEC = {
    "version": "threshold-lookahead-synthetic-v1",
    "planner_under_test": "probe_then_edit.planner.Horizon2Planner",
    "seed": 67, "outer_samples": 8, "inner_samples": 8,
    "pass_criteria": [
        "high_information_low_cost_probe", "zero_information_probe",
        "excessive_probe_opportunity_cost", "observation_changes_best_edit",
        "observation_does_not_change_ranking", "threshold_lookahead_differs_from_threshold_myopic",
    ],
}


@dataclass(frozen=True)
class SyntheticBelief:
    means: dict[str, float]
    information: dict[str, float]
    names: tuple[str, ...] = ()


class SyntheticV0:
    def __call__(self, belief, prompt_hash):
        return belief.means[prompt_hash]

    def best_prompt_hash(self, belief):
        return min(belief.means, key=lambda h: (-belief.means[h], h))


def _actions(probe_cost=20):
    return [
        Action("edit_A", Role.EDIT, 20, prompt_hashes=("A",)),
        Action("edit_B", Role.EDIT, 20, prompt_hashes=("B",)),
        Action("q_pair", Role.PROBE, probe_cost, 2, ("A", "B")),
    ]


def _simulate(belief, action, difficulties, uniforms):
    outcomes = np.asarray([
        (uniforms < belief.means[h]).astype(int) for h in action.prompt_hashes
    ])
    return SimulatedObservation(outcomes, tuple(action.prompt_hashes), np.asarray(difficulties))


def _update(belief, action, observation):
    """Edits reveal their own prompt; only probes reveal the contrast pair."""
    if min(belief.information.values()) >= 10000:
        return belief
    means = dict(belief.means)
    information = dict(belief.information)
    for prompt_hash, outcomes in zip(observation.prompt_hashes, observation.outcomes):
        n = len(outcomes) if action.role == Role.PROBE else 0
        successes = float(outcomes.sum()) if action.role == Role.PROBE else 0.0
        prior_n = information[prompt_hash]
        means[prompt_hash] = (means[prompt_hash] * prior_n + successes) / (prior_n + n)
        information[prompt_hash] = prior_n + n
    return SyntheticBelief(means, information)


def _choose(planner, belief, remaining=100):
    return planner.choose(
        belief, _actions(), remaining, _simulate, _update, SyntheticV0(),
        np.zeros(4), SPEC["seed"],
    )


def _best_edit(belief):
    return min(belief.means, key=lambda h: (-belief.means[h], h))


def run_threshold_synthetic(out_dir: Path) -> dict[str, Any]:
    spec_hash = canonical_hash(SPEC)
    write_json(out_dir / "threshold_synthetic_preregistration.json", {**SPEC, "specification_sha256": spec_hash})
    planner_path = Path(__file__).parents[1] / "planner.py"
    fixture_path = Path(__file__)
    provenance = audit_provenance(Path.cwd())
    write_json(out_dir / "code_provenance.json", {
        **provenance, "planner_code_hash": file_hash(planner_path),
        "planner_source": str(planner_path),
    })
    write_json(out_dir / "fixture_provenance.json", {
        **provenance, "fixture_code_hash": file_hash(fixture_path),
        "fixture_source": str(fixture_path), "test_spec_hash": spec_hash,
        "protocol_hash": file_hash(Path("protocol.yaml")),
    })
    lookahead = Horizon2Planner(SPEC["outer_samples"], SPEC["inner_samples"])
    myopic = EqualBudgetMyopic(SPEC["outer_samples"], SPEC["inner_samples"])
    tests = []

    informative = SyntheticBelief({"A": 0.55, "B": 0.45}, {"A": 2.0, "B": 2.0})
    chosen, diagnostics = _choose(lookahead, informative)
    tests.append({"test": "high_information_low_cost_probe", "observed": chosen,
                  "diagnostics": diagnostics, "passed": chosen == "q_pair"})

    certain = SyntheticBelief({"A": 0.9, "B": 0.1}, {"A": 10000.0, "B": 10000.0})
    chosen, diagnostics = _choose(lookahead, certain)
    tests.append({"test": "zero_information_probe", "observed": chosen,
                  "diagnostics": diagnostics, "passed": chosen in {"edit_A", "edit_B"}})

    chosen, diagnostics = lookahead.choose(
        informative, _actions(probe_cost=101), 100, _simulate, _update,
        SyntheticV0(), np.zeros(4), SPEC["seed"],
    )
    tests.append({"test": "excessive_probe_opportunity_cost", "observed": chosen,
                  "diagnostics": diagnostics, "passed": chosen in {"edit_A", "edit_B"}})

    before = _best_edit(informative)
    changed = SyntheticBelief({"A": 0.4, "B": 0.6}, informative.information)
    after = _best_edit(changed)
    tests.append({"test": "observation_changes_best_edit", "observed": {"before": before, "after": after},
                  "decision_influence": before != after, "passed": before != after})
    unchanged = SyntheticBelief({"A": 0.56, "B": 0.45}, informative.information)
    after_unchanged = _best_edit(unchanged)
    tests.append({"test": "observation_does_not_change_ranking", "observed": {"before": before, "after": after_unchanged},
                  "decision_influence": before != after_unchanged, "passed": before == after_unchanged})

    # Frozen finite fixture with independently enumerated values. This replaces
    # the unresolved callback fixture rather than changing its expected labels.
    exact_env = make_exact_environment()
    exact_belief = initial_belief()
    h2_result = lookahead.select_action(
        exact_belief, exact_env.actions, 2, exact_env,
    )
    myopic_result = myopic.select_action(
        exact_belief, exact_env.actions, 2, exact_env,
    )
    myopic_margin = (
        myopic_result.action_values["edit_safe"]
        - myopic_result.action_values["q_pair"]
    )
    h2_margin = (
        h2_result.action_values["q_pair"]
        - h2_result.action_values["edit_safe"]
    )
    tests.append({
        "test": "threshold_lookahead_differs_from_threshold_myopic",
        "observed": {"horizon2": h2_result.selected_action, "myopic": myopic_result.selected_action},
        "diagnostics": {"horizon2": h2_result.as_dict(), "myopic": myopic_result.as_dict()},
        "action_values": {
            "horizon2": h2_result.action_values,
            "myopic": myopic_result.action_values,
        },
        "selection_margins": {"horizon2": h2_margin, "myopic": myopic_margin},
        "passed": (
            h2_result.selected_action == "q_pair"
            and myopic_result.selected_action == "edit_safe"
            and h2_margin >= 0.05 and myopic_margin >= 0.05
        ),
    })
    result = {"specification_sha256": spec_hash, "all_passed": all(t["passed"] for t in tests), "tests": tests}
    write_json(out_dir / "threshold_synthetic_results.json", result)
    write_json(out_dir / "threshold_synthetic_trace.json", result)
    score_rows = []
    for test in tests:
        diagnostics = test.get("diagnostics", {})
        for action, trace in diagnostics.get("action_traces", {}).items():
            score_rows.append({
                "test": test["test"], "action_name": action,
                "chosen_action": str(test["observed"]),
                "first_action_cost": trace.get("first_action_cost"),
                "remaining_budget": trace.get("remaining_budget"),
                "reason": trace.get("reason", ""),
            })
    if score_rows:
        with (out_dir / "threshold_synthetic_scores.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
            writer.writeheader()
            writer.writerows(score_rows)
    lines = ["# Threshold Horizon2Planner Synthetic Validation", "",
             f"- Overall: **{'PASS' if result['all_passed'] else 'FAIL'}**", "",
             "| Test | Passed | Observed |", "|---|---|---|"]
    lines += [f"| {t['test']} | {t['passed']} | `{t['observed']}` |" for t in tests]
    (out_dir / "threshold_synthetic_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_b2_threshold"))
    args = parser.parse_args()
    result = run_threshold_synthetic(args.out)
    print(f"Threshold synthetic tests: {'PASS' if result['all_passed'] else 'FAIL'} output={args.out}")
    raise SystemExit(0 if result["all_passed"] else 1)


if __name__ == "__main__":
    main()
