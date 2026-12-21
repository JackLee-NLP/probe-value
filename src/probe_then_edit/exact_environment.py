"""Frozen finite environment for exact canonical-objective validation.

All probabilities and utilities are preregistered here, independently of planner
output. The environment is also used by the deterministic artifact exporter.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .core import Action, Role

FIXTURE_VERSION = 1
REMAINING_BUDGET = 2
HIDDEN_STATES = ("A", "B")
PRIOR = MappingProxyType({"A": 0.5, "B": 0.5})
TERMINAL_UTILITIES = MappingProxyType({
    "A": MappingProxyType({"safe": 0.825, "edit_A": 1.0, "edit_B": 0.0}),
    "B": MappingProxyType({"safe": 0.825, "edit_A": 0.0, "edit_B": 1.0}),
})
OBSERVATION_LIKELIHOODS = MappingProxyType({
    "q_pair": MappingProxyType({
        "A": MappingProxyType({"obs_A": 0.70, "obs_B": 0.30}),
        "B": MappingProxyType({"obs_A": 0.30, "obs_B": 0.70}),
    }),
    "edit_safe": MappingProxyType({
        "A": MappingProxyType({"none": 1.0}),
        "B": MappingProxyType({"none": 1.0}),
    }),
    "edit_A": MappingProxyType({
        "A": MappingProxyType({"success": 0.5, "failure": 0.5}),
        "B": MappingProxyType({"success": 0.5, "failure": 0.5}),
    }),
    "edit_B": MappingProxyType({
        "A": MappingProxyType({"success": 0.5, "failure": 0.5}),
        "B": MappingProxyType({"success": 0.5, "failure": 0.5}),
    }),
})
FOLLOWUP_OBSERVATION_LIKELIHOODS = MappingProxyType({
    "edit_A": MappingProxyType({
        "A": MappingProxyType({"success": 0.9, "failure": 0.1}),
        "B": MappingProxyType({"success": 0.1, "failure": 0.9}),
    }),
    "edit_B": MappingProxyType({
        "A": MappingProxyType({"success": 0.1, "failure": 0.9}),
        "B": MappingProxyType({"success": 0.9, "failure": 0.1}),
    }),
})


@dataclass(frozen=True)
class FiniteBelief:
    state_probabilities: Mapping[str, float]
    history: tuple[tuple[str, str], ...] = ()


class FiniteObjectiveEnvironment:
    """Two hidden states, one revealing probe, and three terminal edit actions."""

    def __init__(
        self,
        actions: tuple[Action, ...] | None = None,
        likelihoods: Mapping | None = None,
        terminal_hypotheses: Mapping[str, tuple[str, ...]] | None = None,
        branch_second_actions: Mapping[str, tuple[str, ...]] | None = None,
        followup_likelihoods: Mapping | None = None,
    ):
        self.actions = actions or (
            Action("q_pair", Role.PROBE, 1, 2, ("A", "B")),
            Action("edit_safe", Role.EDIT, 1, prompt_hashes=("safe",)),
            Action("edit_A", Role.EDIT, 1, prompt_hashes=("edit_A",)),
            Action("edit_B", Role.EDIT, 1, prompt_hashes=("edit_B",)),
        )
        self.likelihoods = likelihoods or OBSERVATION_LIKELIHOODS
        self.followup_likelihoods = followup_likelihoods or FOLLOWUP_OBSERVATION_LIKELIHOODS
        self.terminal_hypotheses = terminal_hypotheses or {
            "q_pair": ("edit_A", "edit_B"),
            "edit_safe": ("safe",),
            "edit_A": ("edit_A",),
            "edit_B": ("edit_B",),
        }
        self.branch_second_actions = branch_second_actions or {}

    def available_actions(self, belief: FiniteBelief) -> tuple[Action, ...]:
        # One edit may be executed per episode. A probe leaves every edit feasible;
        # after an edit, only another probe can be acquired.
        if belief.history and belief.history[-1][0] != "q_pair":
            return tuple(action for action in self.actions if action.id == "q_pair")
        if belief.history and belief.history[-1][0] == "q_pair":
            observation = belief.history[-1][1]
            allowed = self.branch_second_actions.get(observation)
            if allowed is not None:
                return tuple(action for action in self.actions if action.id in allowed)
        return tuple(
            action for action in self.actions
            if action.id in {"edit_A", "edit_B"}
        )

    def available_terminal_hypotheses(self, belief: FiniteBelief) -> tuple[str, ...]:
        if not belief.history:
            return ("safe", "edit_A", "edit_B")
        return self.terminal_hypotheses[belief.history[0][0]]

    def _likelihoods(self, belief: FiniteBelief, action: Action):
        if belief.history and action.id in self.followup_likelihoods:
            return self.followup_likelihoods[action.id]
        return self.likelihoods[action.id]

    def observation_distribution(self, belief: FiniteBelief, action: Action):
        likelihoods = self._likelihoods(belief, action)
        observations = sorted({
            observation
            for state in HIDDEN_STATES
            for observation in likelihoods[state]
        })
        for observation in observations:
            probability = sum(
                belief.state_probabilities[state]
                * likelihoods[state][observation]
                for state in HIDDEN_STATES
            )
            yield observation, probability

    def update_belief(
        self, belief: FiniteBelief, action: Action, observation: str,
    ) -> FiniteBelief:
        likelihoods = self._likelihoods(belief, action)
        unnormalized = {
            state: belief.state_probabilities[state]
            * likelihoods[state][observation]
            for state in HIDDEN_STATES
        }
        normalizer = sum(unnormalized.values())
        if normalizer <= 0.0:
            raise ValueError("Cannot normalize a zero-probability observation")
        return FiniteBelief(
            {state: unnormalized[state] / normalizer for state in HIDDEN_STATES},
            belief.history + ((action.id, observation),),
        )

    def terminal_value(self, belief: FiniteBelief, hypothesis: str) -> float:
        return sum(
            belief.state_probabilities[state] * TERMINAL_UTILITIES[state][hypothesis]
            for state in HIDDEN_STATES
        )


def make_exact_environment() -> FiniteObjectiveEnvironment:
    return FiniteObjectiveEnvironment()


def make_mutation_environment(second_observation_quality: float) -> FiniteObjectiveEnvironment:
    """Change only edit_A/edit_B second-observation quality, not their utilities."""
    if not 0.5 <= second_observation_quality <= 1.0:
        raise ValueError("Observation quality must be in [0.5, 1]")
    likelihoods = dict(FOLLOWUP_OBSERVATION_LIKELIHOODS)
    for action_id, matching_state in (("edit_A", "A"), ("edit_B", "B")):
        other_state = "B" if matching_state == "A" else "A"
        likelihoods[action_id] = {
            matching_state: {"success": second_observation_quality, "failure": 1.0 - second_observation_quality},
            other_state: {"success": 1.0 - second_observation_quality, "failure": second_observation_quality},
        }
    return FiniteObjectiveEnvironment(followup_likelihoods=likelihoods)


def make_maximization_environment() -> FiniteObjectiveEnvironment:
    """Two first-observation branches with different optimal second actions."""
    likelihoods = dict(OBSERVATION_LIKELIHOODS)
    likelihoods["q_pair"] = {
        "A": {"obs_A": 0.5, "obs_B": 0.5},
        "B": {"obs_A": 0.5, "obs_B": 0.5},
    }
    # The first observation is uninformative about the hidden state but selects
    # which state-contingent edit is available as the second action.
    return FiniteObjectiveEnvironment(
        likelihoods=likelihoods,
        branch_second_actions={"obs_A": ("edit_A",), "obs_B": ("edit_B",)},
    )


def make_zero_probability_environment() -> FiniteObjectiveEnvironment:
    likelihoods = dict(OBSERVATION_LIKELIHOODS)
    likelihoods["q_pair"] = {
        "A": {"obs_A": 1.0, "obs_B": 0.0},
        "B": {"obs_A": 1.0, "obs_B": 0.0},
    }
    return FiniteObjectiveEnvironment(likelihoods=likelihoods)


def initial_belief() -> FiniteBelief:
    return FiniteBelief(dict(PRIOR))
