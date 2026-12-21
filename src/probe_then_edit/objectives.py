"""Canonical myopic and two-action Horizon-2 acquisition objectives.

The environment protocol is deliberately small. Production Monte Carlo adapters
and finite exact-enumeration fixtures share these valuation functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any, Iterable, Protocol

PROBABILITY_TOLERANCE = 1e-12
OBJECTIVE_ERROR_TOLERANCE = 1e-8
MYOPIC_OBJECTIVE_VERSION = "canonical-myopic-v1"
HORIZON2_OBJECTIVE_VERSION = "canonical-h2-v1"
OBJECTIVE_FORMULA = {
    "myopic": "E_o[max_h V(b^(a,o),h)]",
    "horizon2": "E_o[max_a' E_o'[max_h V(b^(a,o,a',o'),h)]]",
    "terminal_fallback": "best_terminal_value(first_posterior)",
    "tie_break": "lexicographically smallest action ID",
}
OBJECTIVE_FORMULA_HASH = sha256(
    json.dumps(OBJECTIVE_FORMULA, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


class ObjectiveVersionMismatch(RuntimeError):
    """Raised when a checkpoint belongs to a different acquisition formula."""


class ObjectiveEnvironment(Protocol):
    def observation_distribution(self, belief: Any, action: Any) -> Iterable[tuple[Any, float]]: ...
    def update_belief(self, belief: Any, action: Any, observation: Any) -> Any: ...
    def terminal_value(self, belief: Any, hypothesis: Any) -> float: ...
    def available_actions(self, belief: Any) -> Iterable[Any]: ...
    def available_terminal_hypotheses(self, belief: Any) -> Iterable[Any]: ...


def deterministic_action_key(action: Any) -> str:
    return str(action.id)


def _checked_distribution(
    environment: ObjectiveEnvironment, belief: Any, action: Any,
) -> list[tuple[Any, float]]:
    branches = list(environment.observation_distribution(belief, action))
    if not branches:
        raise ValueError(f"Action {action.id!r} has no observation distribution")
    probabilities = [float(probability) for _, probability in branches]
    if any(not math.isfinite(p) or p < 0.0 for p in probabilities):
        raise ValueError(f"Action {action.id!r} has an invalid observation probability")
    if abs(sum(probabilities) - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError(f"Action {action.id!r} observation probabilities do not sum to one")
    return [(observation, p) for (observation, _), p in zip(branches, probabilities) if p > 0.0]


def _posterior(environment: ObjectiveEnvironment, belief: Any, action: Any, observation: Any) -> Any:
    posterior = environment.update_belief(belief, action, observation)
    state_probabilities = getattr(posterior, "state_probabilities", None)
    if state_probabilities is not None:
        total = math.fsum(float(p) for p in state_probabilities.values())
        if any(not math.isfinite(float(p)) or p < 0.0 for p in state_probabilities.values()):
            raise ValueError("Posterior contains an invalid state probability")
        if abs(total - 1.0) > PROBABILITY_TOLERANCE:
            raise ValueError("Posterior state probabilities do not sum to one")
    return posterior


def best_terminal_value(environment: ObjectiveEnvironment, belief: Any) -> tuple[float, str | None]:
    candidates = []
    for hypothesis in environment.available_terminal_hypotheses(belief):
        hypothesis_id = str(getattr(hypothesis, "id", hypothesis))
        value = float(environment.terminal_value(belief, hypothesis))
        if not math.isfinite(value):
            raise ValueError(f"Terminal hypothesis {hypothesis_id!r} has non-finite value")
        candidates.append((value, hypothesis_id))
    if not candidates:
        return -math.inf, None
    # max() with a nethresholded ID implements value-descending, ID-ascending order.
    value, hypothesis_id = max(candidates, key=lambda item: (item[0], _ReverseString(item[1])))
    return value, hypothesis_id


class _ReverseString:
    def __init__(self, value: str):
        self.value = value

    def __lt__(self, other: "_ReverseString") -> bool:
        return self.value > other.value


def _best_action(candidates: list[tuple[float, str]]) -> tuple[float, str | None]:
    if not candidates:
        return -math.inf, None
    return max(candidates, key=lambda item: (item[0], _ReverseString(item[1])))


def evaluate_myopic_action(
    belief: Any,
    action: Any,
    remaining_budget: float,
    environment: ObjectiveEnvironment,
    *,
    return_diagnostics: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    """Evaluate exactly one action observation followed by a terminal choice."""
    if action.cost > remaining_budget:
        result = (-math.inf, {"reason": "first_action_over_budget", "branches": []})
        return result if return_diagnostics else result[0]
    expected_value = 0.0
    branches = {}
    for observation, probability in _checked_distribution(environment, belief, action):
        posterior = _posterior(environment, belief, action, observation)
        terminal_value, terminal_hypothesis = best_terminal_value(environment, posterior)
        expected_value += probability * terminal_value
        branches[str(observation)] = {
            "probability": probability,
            "posterior": posterior,
            "terminal_value": terminal_value,
            "selected_terminal_hypothesis": terminal_hypothesis,
        }
    diagnostics = {
        "first_action": action.id,
        "first_action_cost": action.cost,
        "remaining_budget": remaining_budget,
        "first_observation_branches": branches,
    }
    return (expected_value, diagnostics) if return_diagnostics else expected_value


def evaluate_horizon2_action(
    belief: Any,
    action: Any,
    remaining_budget: float,
    environment: ObjectiveEnvironment,
    *,
    return_diagnostics: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    """Evaluate a feasible second action and its observation inside E_first_obs."""
    if action.cost > remaining_budget:
        result = (-math.inf, {"reason": "first_action_over_budget", "branches": []})
        return result if return_diagnostics else result[0]
    second_budget = remaining_budget - action.cost
    expected_value = 0.0
    branches = {}
    for first_observation, first_probability in _checked_distribution(environment, belief, action):
        first_posterior = _posterior(environment, belief, action, first_observation)
        second_candidates = []
        second_diagnostics = {}
        feasible_second_actions = []
        for second_action in sorted(
            environment.available_actions(first_posterior), key=deterministic_action_key,
        ):
            if second_action.cost > second_budget:
                continue
            feasible_second_actions.append(second_action.id)
            second_value = 0.0
            second_observation_branches = {}
            for second_observation, second_probability in _checked_distribution(
                environment, first_posterior, second_action,
            ):
                second_posterior = _posterior(
                    environment, first_posterior, second_action, second_observation,
                )
                terminal_value, terminal_hypothesis = best_terminal_value(
                    environment, second_posterior,
                )
                second_value += second_probability * terminal_value
                second_observation_branches[str(second_observation)] = {
                    "probability": second_probability,
                    "posterior": second_posterior,
                    "terminal_value": terminal_value,
                    "selected_terminal_hypothesis": terminal_hypothesis,
                }
            second_candidates.append((second_value, second_action.id))
            second_diagnostics[second_action.id] = {
                "value": second_value,
                "cost": second_action.cost,
                "observation_branches": second_observation_branches,
            }
        best_second_value, selected_second_action = _best_action(second_candidates)
        fallback = not second_candidates
        if fallback:
            best_second_value, terminal_hypothesis = best_terminal_value(
                environment, first_posterior,
            )
        else:
            terminal_hypothesis = None
        expected_value += first_probability * best_second_value
        branches[str(first_observation)] = {
            "probability": first_probability,
            "posterior": first_posterior,
            "remaining_budget": second_budget,
            "feasible_second_actions": feasible_second_actions,
            "second_action_values": {
                action_id: details["value"]
                for action_id, details in second_diagnostics.items()
            },
            "second_action_diagnostics": second_diagnostics,
            "selected_second_action": selected_second_action,
            "terminal_fallback": fallback,
            "branch_value": best_second_value,
            "fallback_terminal_hypothesis": terminal_hypothesis,
        }
    diagnostics = {
        "first_action": action.id,
        "first_action_cost": action.cost,
        "remaining_budget": remaining_budget,
        "first_observation_branches": branches,
    }
    return (expected_value, diagnostics) if return_diagnostics else expected_value


@dataclass(frozen=True)
class ObjectiveSelection:
    planner_name: str
    objective_version: str
    action_values: dict[str, float]
    selected_action: str | None
    selection_margin: float
    remaining_budget: float
    first_action_cost: float | None
    second_action_values_by_first_observation: dict[str, Any]
    tie_break_key: str | None
    action_diagnostics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "planner_name": self.planner_name,
            "objective_version": self.objective_version,
            "action_values": self.action_values,
            "q_values": self.action_values,
            "selected_action": self.selected_action,
            "selection_margin": self.selection_margin,
            "remaining_budget": self.remaining_budget,
            "first_action_cost": self.first_action_cost,
            "second_action_values_by_first_observation": self.second_action_values_by_first_observation,
            "tie_break_key": self.tie_break_key,
            "tie_break_rule": OBJECTIVE_FORMULA["tie_break"],
            "action_diagnostics": self.action_diagnostics,
            "action_traces": self.action_diagnostics,
        }


def select_objective_action(
    planner_name: str,
    belief: Any,
    actions: Iterable[Any],
    remaining_budget: float,
    environment: ObjectiveEnvironment,
) -> ObjectiveSelection:
    if planner_name not in {"myopic", "horizon2"}:
        raise ValueError(f"Unknown canonical planner: {planner_name}")
    evaluator = evaluate_myopic_action if planner_name == "myopic" else evaluate_horizon2_action
    version = MYOPIC_OBJECTIVE_VERSION if planner_name == "myopic" else HORIZON2_OBJECTIVE_VERSION
    action_values = {}
    action_diagnostics = {}
    for action in sorted(actions, key=deterministic_action_key):
        value, diagnostics = evaluator(
            belief, action, remaining_budget, environment, return_diagnostics=True,
        )
        action_values[action.id] = value
        action_diagnostics[action.id] = diagnostics
    finite = [(value, action_id) for action_id, value in action_values.items() if math.isfinite(value)]
    best_value, selected = _best_action(finite)
    other_values = [value for value, action_id in finite if action_id != selected]
    margin = best_value - max(other_values) if selected is not None and other_values else 0.0
    selected_cost = next((a.cost for a in actions if a.id == selected), None)
    second_values = (
        action_diagnostics.get(selected, {}).get("first_observation_branches", {})
        if planner_name == "horizon2" else {}
    )
    return ObjectiveSelection(
        planner_name, version, action_values, selected, margin,
        remaining_budget, selected_cost, second_values, selected,
        action_diagnostics,
    )
