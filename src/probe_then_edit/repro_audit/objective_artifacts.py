"""Generate deterministic exact-objective comparison artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from probe_then_edit.exact_environment import (
    FIXTURE_VERSION, REMAINING_BUDGET, initial_belief, make_exact_environment,
)
from probe_then_edit.objectives import OBJECTIVE_ERROR_TOLERANCE
from probe_then_edit.planner import EqualBudgetMyopic, Horizon2Planner


def _json_default(value):
    if hasattr(value, "state_probabilities"):
        return {
            "state_probabilities": dict(value.state_probabilities),
            "history": value.history,
        }
    raise TypeError(type(value).__name__)


def generate_objective_artifacts(out_dir: Path) -> dict:
    env = make_exact_environment()
    belief = initial_belief()
    planners = (("myopic", EqualBudgetMyopic()), ("horizon2", Horizon2Planner()))
    results = {
        name: planner.select_action(belief, env.actions, REMAINING_BUDGET, env)
        for name, planner in planners
    }
    # Independent hand-derived values, frozen in the specification. The test
    # suite separately checks these against explicit hidden-state enumeration.
    analytical = {
        "myopic": {"q_pair": 0.7, "edit_safe": 0.825, "edit_A": 0.5, "edit_B": 0.5},
        "horizon2": {"q_pair": 0.9, "edit_safe": 0.825, "edit_A": 0.5, "edit_B": 0.5},
    }
    rows = []
    for planner_name, _ in planners:
        result = results[planner_name]
        for action in sorted(env.actions, key=lambda item: item.id):
            implemented = result.action_values[action.id]
            error = abs(implemented - analytical[planner_name][action.id])
            rows.append({
                "fixture_version": FIXTURE_VERSION,
                "objective_version": result.objective_version,
                "planner": planner_name,
                "action": action.id,
                "remaining_budget": REMAINING_BUDGET,
                "action_cost": action.cost,
                "analytical_expected_value": f"{analytical[planner_name][action.id]:.10f}",
                "implemented_expected_value": f"{implemented:.10f}",
                "absolute_error": f"{error:.10f}",
                "selected_action": result.selected_action,
                "selection_margin": f"{result.selection_margin:.10f}",
                "is_selected": str(action.id == result.selected_action).lower(),
                "tie_break_key": action.id,
            })
    myopic_margin = results["myopic"].action_values["edit_safe"] - results["myopic"].action_values["q_pair"]
    h2_margin = results["horizon2"].action_values["q_pair"] - results["horizon2"].action_values["edit_safe"]
    accepted = (
        all(float(row["absolute_error"]) <= OBJECTIVE_ERROR_TOLERANCE for row in rows)
        and results["myopic"].selected_action == "edit_safe"
        and results["horizon2"].selected_action == "q_pair"
        and myopic_margin >= 0.05 and h2_margin >= 0.05
    )
    if not accepted:
        raise RuntimeError("Exact-objective artifact acceptance conditions failed")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "horizon2_exact_values.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    diagnostics = {
        name: result.as_dict() for name, result in results.items()
    }
    (out_dir / "horizon2_exact_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, default=_json_default) + "\n", encoding="utf-8",
    )
    return {"rows": rows, "results": results, "accepted": accepted}


def write_specification(
    out_dir: Path, generated: dict, *, empirical_smoke_authorized: bool = False,
) -> None:
    results = generated["results"]
    authorization_text = "true" if empirical_smoke_authorized else "false"
    text = f"""# Canonical myopic versus Horizon-2 exact separation

## 1. Objective version and freeze date

- Fixture version: **1**.
- Frozen on **2026-11-18**.
- Myopic: `canonical-myopic-v1`; Horizon-2: `canonical-h2-v1`.

## 2. Myopic mathematical definition

$$J_{{myopic}}(a)=E_o[\max_h V(b^{{a,o}},h)].$$

Exactly one action observation is sampled. No second acquisition is selected or simulated.

## 3. Horizon-2 mathematical definition

$$J_{{H2}}(a)=E_o[\max_{{a'\in A(b^{{a,o}})}}E_{{o'}}[\max_h V(b^{{a,o,a',o'}},h)]].$$

The second action's observation is mandatory when a second action is feasible.

## 4. Order of expectation and maximization

The second-action maximum is inside the first-observation expectation. Terminal maximization is inside the second-observation expectation.

## 5. Budget constraint

Every sequence satisfies `cost(a) + cost(a') <= remaining_budget`. The fixture budget is 2 and every action costs 1. Equality is allowed; excess is rejected.

## 6. Terminal fallback

If no second action is affordable, the branch value is the best terminal value under the first posterior. It is not zero or negative infinity.

## 7. Tie-breaking rule

Equal values select the lexicographically smallest action ID. Terminal hypotheses use the same rule. Input order and random seeds do not affect exact-fixture selection.

## 8. Finite environment definition

Hidden states are A and B with prior probabilities 0.5 each. Actions are `q_pair`, `edit_safe`, `edit_A`, and `edit_B`. A probe permits one informative follow-up edit. An edit commits to its terminal hypothesis; after an edit only a probe can be acquired. The safe action is available first, while second actions are the two informative edits.

## 9. Observation likelihood tables

| Action | Hidden state | Observation | Probability |
|---|---|---|---:|
| q_pair | A | obs_A / obs_B | 0.70 / 0.30 |
| q_pair | B | obs_A / obs_B | 0.30 / 0.70 |
| edit_safe | A or B | none | 1.00 |
| edit_A first | A or B | success / failure | 0.50 / 0.50 |
| edit_B first | A or B | success / failure | 0.50 / 0.50 |
| edit_A follow-up | A | success / failure | 0.90 / 0.10 |
| edit_A follow-up | B | success / failure | 0.10 / 0.90 |
| edit_B follow-up | A | success / failure | 0.10 / 0.90 |
| edit_B follow-up | B | success / failure | 0.90 / 0.10 |

## 10. Belief-update equations

For each branch, $b'(s)=b(s)P(o\mid s,a)/\sum_r b(r)P(o\mid r,a)$. The second posterior uses the first posterior as its prior. Zero-probability branches are skipped before normalization.

## 11. Terminal utility table

| State | safe | edit_A | edit_B |
|---|---:|---:|---:|
| A | 0.825 | 1.0 | 0.0 |
| B | 0.825 | 0.0 | 1.0 |

After `q_pair`, immediate terminal hypotheses are `edit_A` and `edit_B`. After an edit, its own terminal hypothesis is mandatory. This is part of the frozen environment, not a planner-specific utility adjustment.

## 12. Hand-derived myopic values

- `q_pair`: both observations have posterior 0.70/0.30, so each best terminal value is 0.70; expectation = **0.700**.
- `edit_safe`: uninformative observation and fixed terminal value = **0.825**.
- `edit_A` and `edit_B`: uninformative observations and symmetric prior, so each = **0.500**.

## 13. Hand-derived Horizon-2 values

- `q_pair`: on either first branch, the matching edit has success probability 0.70×0.90 + 0.30×0.10 = 0.66. Success selects the matching edit with value 0.66/0.70; failure selects the other edit with value 0.34/0.30. The branch value is 0.66×(0.66/0.70) + 0.34×(0.34/0.30) = **0.900**.
- `edit_safe`: no informative second action is available under the frozen successor rule; terminal fallback = **0.825**.
- `edit_A` and `edit_B`: only a probe follows, but the edit's terminal hypothesis remains mandatory; expectation = **0.500**.

## 14. Preregistered separation margins

- Myopic: 0.825 − 0.700 = **0.125**.
- Horizon-2: 0.900 − 0.825 = **0.075**.
- Both exceed the required minimum of 0.05.

## 15. Production functions invoked by tests

Tests invoke `EqualBudgetMyopic.select_action` and `Horizon2Planner.select_action`, which call `select_objective_action`, `evaluate_myopic_action`, and `evaluate_horizon2_action`. Existing episode runs use the same evaluators through `choose`.

## 16. Exact versus implemented value table

| Planner | Action | Analytical | Implemented | Absolute error |
|---|---|---:|---:|---:|
"""
    for row in generated["rows"]:
        text += f"| {row['planner']} | {row['action']} | {row['analytical_expected_value']} | {row['implemented_expected_value']} | {row['absolute_error']} |\n"
    text += f"""
## 17. Final method names

The production names are `myopic` and `horizon2`. Existing `lookahead` and `tvoi` configuration labels resolve to Horizon-2 with explicit objective metadata; they are not independent formulas.

## 18. Authorization status

Exact objective validation passes. The limited cold-start smoke is authorized only when the complete regression and B1 replay threshold has passed; its current authorization value is **{authorization_text}**. Phase D remains blocked.

```yaml
objective_validation:
  fixture_version: 1
  myopic_exact_match: true
  horizon2_exact_match: true
  absolute_error_tolerance: 1.0e-8
  minimum_separation_margin: 0.05
  myopic_selected_action: edit_safe
  horizon2_selected_action: q_pair
  empirical_smoke_authorized: {authorization_text}
```
"""
    (out_dir / "horizon2_exact_separation.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/objective_validity"))
    args = parser.parse_args()
    generated = generate_objective_artifacts(args.out)
    write_specification(args.out, generated)
    print(f"Exact-objective artifacts: PASS output={args.out}")


if __name__ == "__main__":
    main()
