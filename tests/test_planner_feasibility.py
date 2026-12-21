import numpy as np

from probe_then_edit import Action, Role
from probe_then_edit.planner import Horizon2Planner, SimulatedObservation


class Belief:
    means = {"A": 0.5, "B": 0.5}


class V0:
    def __call__(self, belief, prompt_hash):
        return belief.means[prompt_hash]

    def best_prompt_hash(self, belief):
        return min(belief.means, key=lambda h: (-belief.means[h], h))


def simulate(belief, action, difficulties, uniforms):
    return SimulatedObservation(
        np.zeros((len(action.prompt_hashes), len(difficulties)), dtype=int),
        action.prompt_hashes, difficulties,
    )


def update(belief, action, observation):
    return belief


def actions():
    return [
        Action("edit_A", Role.EDIT, 20, prompt_hashes=("A",)),
        Action("edit_B", Role.EDIT, 20, prompt_hashes=("B",)),
        Action("q_pair", Role.PROBE, 20, 2, ("A", "B")),
    ]


def choose(remaining):
    return Horizon2Planner(2, 2).choose(
        Belief(), actions(), remaining, simulate, update, V0(), np.zeros(2), 67,
    )


def test_no_affordable_first_action():
    chosen, diagnostics = choose(0)
    assert chosen is None
    assert diagnostics["reason"] == "no_affordable_first_action"


def test_first_edit_is_terminal_when_no_followup_is_affordable():
    chosen, diagnostics = choose(20)
    assert chosen == "edit_A"
    assert diagnostics["q_values"]["edit_A"] == 0.5


def test_probe_without_followup_uses_terminal_fallback():
    chosen, diagnostics = Horizon2Planner(2, 2).choose(
        Belief(), [actions()[2]], 20, simulate, update, V0(), np.zeros(2), 67,
    )
    assert chosen == "q_pair"
    assert diagnostics["q_values"]["q_pair"] == 0.5
    assert all(
        branch["terminal_fallback"]
        for branch in diagnostics["second_action_values_by_first_observation"].values()
    )


def test_equal_feasible_actions_use_deterministic_tie_break():
    outcomes = [choose(40) for _ in range(20)]
    assert {outcome[0] for outcome in outcomes} == {"edit_A"}
