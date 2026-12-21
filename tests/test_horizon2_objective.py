"""Independent exact-enumeration tests for canonical acquisition objectives."""

from __future__ import annotations

from dataclasses import replace
import math

import pytest

from probe_then_edit.exact_environment import (
    HIDDEN_STATES,
    OBSERVATION_LIKELIHOODS,
    PRIOR,
    REMAINING_BUDGET,
    TERMINAL_UTILITIES,
    FiniteBelief,
    initial_belief,
    make_exact_environment,
    make_maximization_environment,
    make_mutation_environment,
    make_zero_probability_environment,
)
from probe_then_edit.objectives import (
    OBJECTIVE_ERROR_TOLERANCE,
    evaluate_horizon2_action,
    evaluate_myopic_action,
)
from probe_then_edit.planner import EqualBudgetMyopic, Horizon2Planner
from probe_then_edit.repro_audit.objective_artifacts import generate_objective_artifacts


def _posterior(prior, action_id, observation, likelihoods=None):
    table = likelihoods or OBSERVATION_LIKELIHOODS[action_id]
    unnormalized = {
        state: prior[state] * table[state][observation]
        for state in HIDDEN_STATES
    }
    normalizer = math.fsum(unnormalized.values())
    assert normalizer > 0.0
    return {state: unnormalized[state] / normalizer for state in HIDDEN_STATES}


def _terminal(posterior, hypotheses):
    values = {
        hypothesis: math.fsum(
            posterior[state] * TERMINAL_UTILITIES[state][hypothesis]
            for state in HIDDEN_STATES
        )
        for hypothesis in hypotheses
    }
    best = max(values.values())
    return best, min(h for h, value in values.items() if value == best)


def analytical_myopic_value(env, prior, first_action):
    """Enumerate hidden states and first observations without production evaluators."""
    total = 0.0
    probability_mass = 0.0
    for state in HIDDEN_STATES:
        for observation, likelihood in OBSERVATION_LIKELIHOODS[first_action.id][state].items():
            branch_probability = prior[state] * likelihood
            probability_mass += branch_probability
            if branch_probability == 0.0:
                continue
            posterior = _posterior(prior, first_action.id, observation)
            hypotheses = env.available_terminal_hypotheses(
                FiniteBelief(posterior, ((first_action.id, observation),)),
            )
            terminal, _ = _terminal(posterior, hypotheses)
            total += branch_probability * terminal
    assert probability_mass == pytest.approx(1.0, abs=1e-12)
    return total


def analytical_horizon2_value(env, prior, first_action):
    """Explicit state/observation/second-action/second-observation oracle."""
    total = 0.0
    first_mass = 0.0
    for state in HIDDEN_STATES:
        for first_observation, first_likelihood in OBSERVATION_LIKELIHOODS[first_action.id][state].items():
            first_probability = prior[state] * first_likelihood
            first_mass += first_probability
            if first_probability == 0.0:
                continue
            first_posterior = _posterior(prior, first_action.id, first_observation)
            first_belief = FiniteBelief(
                first_posterior, ((first_action.id, first_observation),),
            )
            second_values = []
            for second_action in env.available_actions(first_belief):
                if first_action.cost + second_action.cost > REMAINING_BUDGET:
                    continue
                second_total = 0.0
                second_mass = 0.0
                second_table = env._likelihoods(first_belief, second_action)
                for second_state in HIDDEN_STATES:
                    for second_observation, second_likelihood in second_table[second_state].items():
                        second_probability = first_posterior[second_state] * second_likelihood
                        second_mass += second_probability
                        if second_probability == 0.0:
                            continue
                        second_posterior = _posterior(
                            first_posterior, second_action.id, second_observation, second_table,
                        )
                        second_belief = FiniteBelief(
                            second_posterior,
                            ((first_action.id, first_observation), (second_action.id, second_observation)),
                        )
                        terminal, _ = _terminal(
                            second_posterior,
                            env.available_terminal_hypotheses(second_belief),
                        )
                        second_total += second_probability * terminal
                assert second_mass == pytest.approx(1.0, abs=1e-12)
                second_values.append((second_total, second_action.id))
            if second_values:
                best = max(value for value, _ in second_values)
                branch_value = best
            else:
                branch_value, _ = _terminal(
                    first_posterior, env.available_terminal_hypotheses(first_belief),
                )
            total += first_probability * branch_value
    assert first_mass == pytest.approx(1.0, abs=1e-12)
    return total


def _production_results(env=None, budget=REMAINING_BUDGET):
    env = env or make_exact_environment()
    belief = initial_belief()
    return {
        "myopic": EqualBudgetMyopic().select_action(belief, env.actions, budget, env),
        "horizon2": Horizon2Planner().select_action(belief, env.actions, budget, env),
    }


def test_myopic_values_match_exact_enumeration():
    env = make_exact_environment()
    result = _production_results(env)["myopic"]
    for action in env.actions:
        analytical = analytical_myopic_value(env, dict(PRIOR), action)
        assert result.action_values[action.id] == pytest.approx(
            analytical, abs=OBJECTIVE_ERROR_TOLERANCE,
        )


def test_horizon2_values_match_exact_enumeration():
    env = make_exact_environment()
    result = _production_results(env)["horizon2"]
    for action in env.actions:
        analytical = analytical_horizon2_value(env, dict(PRIOR), action)
        assert result.action_values[action.id] == pytest.approx(
            analytical, abs=OBJECTIVE_ERROR_TOLERANCE,
        )


def test_myopic_and_horizon2_have_opposing_argmax():
    results = _production_results()
    assert results["myopic"].selected_action == "edit_safe"
    assert results["horizon2"].selected_action == "q_pair"


def test_separation_margins_are_preregistered_and_nonzero():
    results = _production_results()
    myopic_margin = (
        results["myopic"].action_values["edit_safe"]
        - results["myopic"].action_values["q_pair"]
    )
    horizon2_margin = (
        results["horizon2"].action_values["q_pair"]
        - results["horizon2"].action_values["edit_safe"]
    )
    assert myopic_margin == pytest.approx(0.125, abs=1e-12)
    assert horizon2_margin == pytest.approx(0.075, abs=1e-12)
    assert myopic_margin >= 0.05
    assert horizon2_margin >= 0.05


def test_production_entry_points_expose_exact_diagnostics():
    results = _production_results()
    assert results["myopic"].objective_version == "canonical-myopic-v1"
    assert results["horizon2"].objective_version == "canonical-h2-v1"
    assert results["myopic"].selection_margin >= 0.05
    assert results["horizon2"].selection_margin >= 0.05
    branches = results["horizon2"].action_diagnostics["q_pair"]["first_observation_branches"]
    assert set(branches) == {"obs_A", "obs_B"}
    assert branches["obs_A"]["selected_second_action"] == "edit_A"
    assert branches["obs_B"]["selected_second_action"] == "edit_A"


def test_followup_observation_sensitivity():
    baseline = _production_results()
    mutated = _production_results(make_mutation_environment(0.6))
    assert mutated["horizon2"].action_values != baseline["horizon2"].action_values
    assert mutated["myopic"].action_values == pytest.approx(
        baseline["myopic"].action_values, abs=1e-12,
    )


def test_maximization_is_inside_first_observation_expectation():
    env = make_maximization_environment()
    action = next(action for action in env.actions if action.id == "q_pair")
    value, diagnostics = evaluate_horizon2_action(
        initial_belief(), action, REMAINING_BUDGET, env, return_diagnostics=True,
    )
    branches = diagnostics["first_observation_branches"]
    assert branches["obs_A"]["selected_second_action"] == "edit_A"
    assert branches["obs_B"]["selected_second_action"] == "edit_B"
    assert value == pytest.approx(0.9, abs=1e-12)
    # Maximizing outside E_first would average the two second-action values first.
    outside_max = max(
        math.fsum(
            branch["probability"] * branch["second_action_values"].get(second_action, 0.0)
            for branch in branches.values()
        )
        for second_action in ("edit_A", "edit_B")
    )
    assert value > outside_max


def test_budget_feasibility_exact_excess_and_terminal_fallback():
    env = make_exact_environment()
    q_pair = next(action for action in env.actions if action.id == "q_pair")
    expensive = replace(q_pair, cost=3)
    assert evaluate_horizon2_action(initial_belief(), expensive, 2, env) == -math.inf
    value, diagnostics = evaluate_horizon2_action(
        initial_belief(), q_pair, 1, env, return_diagnostics=True,
    )
    assert value == pytest.approx(0.7, abs=1e-12)
    assert all(
        branch["terminal_fallback"] and not branch["feasible_second_actions"]
        for branch in diagnostics["first_observation_branches"].values()
    )
    for branch in diagnostics["first_observation_branches"].values():
        for second_id in branch["feasible_second_actions"]:
            second = next(action for action in env.actions if action.id == second_id)
            assert q_pair.cost + second.cost <= 1


def test_deterministic_ties_with_reordered_actions():
    env = make_exact_environment()
    for planner in (EqualBudgetMyopic(), Horizon2Planner()):
        forward = planner.select_action(initial_belief(), env.actions, 2, env)
        reverse = planner.select_action(initial_belief(), tuple(reversed(env.actions)), 2, env)
        assert forward.selected_action == reverse.selected_action
        assert forward.action_values == pytest.approx(reverse.action_values, abs=1e-12)


def test_zero_probability_observations_are_skipped_safely():
    env = make_zero_probability_environment()
    q_pair = next(action for action in env.actions if action.id == "q_pair")
    for evaluator in (evaluate_myopic_action, evaluate_horizon2_action):
        value, diagnostics = evaluator(
            initial_belief(), q_pair, 2, env, return_diagnostics=True,
        )
        assert math.isfinite(value)
        assert set(diagnostics["first_observation_branches"]) == {"obs_A"}


def test_exact_csv_export_is_deterministic(tmp_path):
    first = generate_objective_artifacts(tmp_path / "first")
    second = generate_objective_artifacts(tmp_path / "second")
    assert first["accepted"] and second["accepted"]
    assert (tmp_path / "first" / "horizon2_exact_values.csv").read_bytes() == (
        tmp_path / "second" / "horizon2_exact_values.csv"
    ).read_bytes()
    assert len(first["rows"]) == 8
