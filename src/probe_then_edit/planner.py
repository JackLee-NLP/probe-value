"""Planners with standard 2D CRN (Common Random Numbers).

CRNStream is 2D: all candidate actions share the same uniform at each MC
node. This matches the pilot simulator and standard variance-reduction
practice. The earlier 3D variant (per-prompt slots) was reverted because
it changed the estimator's bias direction and broke comparability with
the simulator.
"""

from dataclasses import dataclass
import json
import numpy as np
from .core import Role
from .objectives import (
    HORIZON2_OBJECTIVE_VERSION,
    MYOPIC_OBJECTIVE_VERSION,
    select_objective_action,
)


@dataclass(frozen=True)
class SimulatedObservation:
    outcomes: np.ndarray
    prompt_hashes: tuple[str, ...]
    difficulties: np.ndarray

    def __post_init__(self):
        outcomes_arr = np.asarray(self.outcomes)
        expected = (len(self.prompt_hashes), len(self.difficulties))
        if outcomes_arr.shape != expected:
            raise ValueError(
                f'prompt-by-example outcomes required: '
                f'got outcomes.shape={outcomes_arr.shape}, '
                f'expected={expected}, '
                f'len(prompt_hashes)={len(self.prompt_hashes)}, '
                f'len(difficulties)={len(self.difficulties)}, '
                f'prompt_hashes={[h[:8] for h in self.prompt_hashes]}'
            )


class CRNStream:
    """Standard 2D Common Random Numbers stream.

    - outer[m] : shape (n,), shared across all actions at MC sample m
    - inner[m, j] : shape (n,), shared across all actions at (m, j)
    - tie : scalar, for deterministic tie-breaking
    """
    def __init__(self, seed, M, M2, n):
        r = np.random.default_rng(seed)
        self.outer = r.random((M, n))
        self.inner = r.random((M, M2, n))
        self.tie = r.random()


def _no_probe_edit(b, actions, v0):
    """Best edit by predicted mean when no probe is taken."""
    best_id, best_val = None, -np.inf
    for a in actions:
        if a.role != Role.EDIT or not a.prompt_hashes:
            continue
        val = v0(b, a.prompt_hashes[0])
        if val > best_val:
            best_val, best_id = val, a.id
    return best_id


class MonteCarloObjectiveEnvironment:
    """Adapt existing simulation callbacks to the canonical environment API."""

    def __init__(self, belief, actions, simulate, update, v0, difficulties, crn):
        self.belief = belief
        self.actions = tuple(actions)
        self.simulate = simulate
        self.update = update
        self.v0 = v0
        self.difficulties = difficulties
        self.crn = crn
        self._outer_index = 0
        self._inner_index = 0

    def available_actions(self, belief):
        return self.actions

    def available_terminal_hypotheses(self, belief):
        registry = getattr(self.v0, "registry", None)
        if registry is not None:
            return tuple(sorted(registry.prompts))
        best = self.v0.best_prompt_hash(belief)
        return () if best is None else (best,)

    def terminal_value(self, belief, hypothesis):
        return float(self.v0(belief, hypothesis))

    def observation_distribution(self, belief, action):
        if belief is self.belief:
            count = self.crn.outer.shape[0]
            observations = []
            for _ in range(count):
                uniforms = self.crn.outer[self._outer_index % count]
                self._outer_index += 1
                observations.append(self.simulate(belief, action, self.difficulties, uniforms))
        else:
            count = self.crn.inner.shape[1]
            observations = []
            for _ in range(count):
                row = (self._inner_index // count) % self.crn.inner.shape[0]
                column = self._inner_index % count
                uniforms = self.crn.inner[row, column]
                self._inner_index += 1
                observations.append(self.simulate(belief, action, self.difficulties, uniforms))
        # Each Monte Carlo draw has equal probability within this action branch.
        return tuple((observation, 1.0 / count) for observation in observations)

    def update_belief(self, belief, action, observation):
        return self.update(belief, action, observation)


class _CanonicalPlanner:
    planner_name = ""
    objective_version = ""

    def __init__(self, M=10, M2=10):
        self.M = M
        self.M2 = M2

    @classmethod
    def from_protocol(cls, protocol):
        return cls(protocol.M, protocol.M2)

    def select_action(self, belief, actions, remaining_budget, environment):
        """Production exact-environment entry point used by oracle tests."""
        return select_objective_action(
            self.planner_name, belief, actions, remaining_budget, environment,
        )

    def choose(self, b, actions, remaining, simulate, update, v0, difficulties, seed):
        acts = sorted(
            [a for a in actions if a.role in {Role.EDIT, Role.PROBE}],
            key=lambda action: action.id,
        )
        if not any(a.cost <= remaining for a in acts):
            return None, {
                "reason": "no_affordable_first_action", "q_values": {},
                "planner_name": self.planner_name, "objective_version": self.objective_version,
            }
        crn = CRNStream(seed, self.M, self.M2, len(difficulties))
        environment = MonteCarloObjectiveEnvironment(
            b, acts, simulate, update, v0, difficulties, crn,
        )
        selection = select_objective_action(
            self.planner_name, b, acts, remaining, environment,
        )
        diagnostics = selection.as_dict()
        diagnostics["no_probe_best_edit"] = _no_probe_edit(b, acts, v0)
        diagnostics["after_probe_best_edit"] = self._after_probe_best_edit(selection)
        diagnostics["outer_variance"] = {}
        for action_id, trace in selection.action_diagnostics.items():
            values = [
                branch.get("branch_value", branch.get("terminal_value"))
                for branch in trace.get("first_observation_branches", {}).values()
            ]
            values = [value for value in values if value is not None]
            diagnostics["outer_variance"][action_id] = (
                float(np.var(values)) if len(values) >= 2 else 0.0
            )
        if selection.selected_action is None:
            diagnostics["reason"] = "all_candidate_scores_non_finite"
        # Checkpoints and reports must not contain live posterior/NumPy objects.
        diagnostics = json.loads(json.dumps(diagnostics, default=_diagnostic_json))
        return selection.selected_action, diagnostics

    @staticmethod
    def _after_probe_best_edit(selection):
        if selection.planner_name != "horizon2":
            return None
        counts = {}
        for branch in selection.second_action_values_by_first_observation.values():
            action_id = branch.get("selected_second_action")
            if action_id is not None:
                counts[action_id] = counts.get(action_id, 0) + 1
        return min(counts, key=lambda action_id: (-counts[action_id], action_id)) if counts else None


def _diagnostic_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "state_probabilities"):
        return {
            "state_probabilities": dict(value.state_probabilities),
            "history": getattr(value, "history", ()),
        }
    if hasattr(value, "mean") and hasattr(value, "names"):
        return {"names": list(value.names), "mean": np.asarray(value.mean).tolist()}
    if hasattr(value, "means"):
        return {
            "means": dict(value.means),
            "information": dict(getattr(value, "information", {})),
        }
    if isinstance(value, SimulatedObservation):
        return {
            "outcomes": value.outcomes.tolist(),
            "prompt_hashes": value.prompt_hashes,
            "difficulties": value.difficulties.tolist(),
        }
    return str(value)


class Horizon2Planner(_CanonicalPlanner):
    """Canonical two-action acquisition: E_o max_a' E_o' max_h V."""

    planner_name = "horizon2"
    objective_version = HORIZON2_OBJECTIVE_VERSION


class EqualBudgetMyopic(_CanonicalPlanner):
    """Canonical myopic acquisition: one observation, then terminal choice."""

    planner_name = "myopic"
    objective_version = MYOPIC_OBJECTIVE_VERSION