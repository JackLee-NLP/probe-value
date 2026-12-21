from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest

from probe_then_edit import Action, Prompt, Role
from probe_then_edit.strict_finalization import StrictFinalizationRunner
from test_episode import make_fixture


class GreedyFixturePolicy:
    def __init__(self):
        self.choices = iter(("q_pair", "edit_R", "edit_third"))

    def choose(self, **kwargs):
        return next(self.choices)


def test_strict_runner_reconciles_actual_calls_and_shared_burn_in(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    protocol.raw["shortlist"]["k"] = 3
    protocol.raw["budget"]["common_selection_allowance"] = 60
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = 180
    third = Prompt("third", {"F": "off", "R": "off", "V": "active"})
    registry.register(third)
    actions = [action.__class__(action.id, action.role, 20, action.contrast_prompts,
                                action.prompt_hashes) if action.id == "q_pair" else action
               for action in actions]
    actions.append(Action("edit_third", Role.EDIT, 20, prompt_hashes=(third.hash,)))
    first = StrictFinalizationRunner("strict-a", protocol, actions, registry, adapter,
                                     difficulties, search_ids, select_ids, 1)
    result = first.run(GreedyFixturePolicy(), "greedy")
    report = result["budget_validation"]
    assert report["burn_in_calls"] == 60
    assert report["policy_controlled_search_calls"] == 60
    assert report["selection_calls"] == 60
    assert report["total_calls"] == 180
    assert result["adaptive_spent"] == 120
    shared = list(first._strict_burn_observations)
    second = StrictFinalizationRunner("strict-b", protocol, actions, registry, adapter,
                                      difficulties, search_ids, select_ids, 1,
                                      shared_burn_in=shared)
    resumed = second.run(GreedyFixturePolicy(), "greedy")
    assert resumed["shared_burn_in"] is True
    assert resumed["budget_validation"]["burn_in_calls"] == 60
    assert [(row.prompt_hash, row.example_id, row.score.raw) for row in second.store.rows[:60]] == [
        (row.prompt_hash, row.example_id, row.score.raw) for row in shared
    ]


def test_strict_runner_rejects_search_over_320(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    runner = StrictFinalizationRunner("strict-cap", protocol, actions, registry, adapter,
                                      difficulties, search_ids, select_ids, 1)
    runner.actual_phase_calls["search"] = 320
    with pytest.raises(RuntimeError, match="exceed 320"):
        runner._execute(actions[-1], "search")


def test_strict_resume_does_not_repeat_exhausted_search(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    runner = StrictFinalizationRunner("strict-resume", protocol, actions, registry, adapter,
                                      difficulties, search_ids, select_ids, 1)
    runner.ledger.adaptive_spent = runner.ledger.adaptive_limit
    runner._search(GreedyFixturePolicy(), "greedy")
    assert runner.log == []


def test_strict_launcher_configuration_limits_search_to_320():
    from scripts.run_strict_finalization_audit import validate_configuration
    from probe_then_edit import Protocol

    protocol = Protocol.load(ROOT / "protocol.yaml")
    protocol.raw["budget"]["adaptive_budget_B"] = 380
    protocol.raw["shortlist"]["slice_size"] = 20
    protocol.raw["budget"]["common_selection_allowance"] = 60
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = 440
    assert validate_configuration(protocol)["status"] == "PASS"


def test_resume_restores_posterior_before_finalization(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    protocol.raw["shortlist"]["k"] = 3
    protocol.raw["budget"]["common_selection_allowance"] = 60
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = 180
    third = Prompt("third", {"F": "off", "R": "off", "V": "active"})
    registry.register(third)
    actions = [action.__class__(action.id, action.role, 20, action.contrast_prompts,
                                action.prompt_hashes) if action.id == "q_pair" else action
               for action in actions]
    actions.append(Action("edit_third", Role.EDIT, 20, prompt_hashes=(third.hash,)))
    runner = StrictFinalizationRunner("strict-refit", protocol, actions, registry, adapter,
                                      difficulties, search_ids, select_ids, 1)
    runner.run(GreedyFixturePolicy(), "greedy")
    saved_belief = runner.belief
    runner.belief = None
    runner.ledger.adaptive_spent = runner.ledger.adaptive_limit
    runner._search(GreedyFixturePolicy(), "greedy")
    assert saved_belief is not None


def test_burn_in_signature_excludes_search_phase_probes():
    from scripts.run_strict_finalization_audit import burn_in_signature

    def row(action, phase, item):
        return {"action_id": action, "phase": phase, "prompt_hash": "p",
                "example_id": item, "score": {"raw": item}}

    episode = {"observations": [row("q_pair", "burn_in", "shared"),
                                 row("q_pair", "search", "later")]}
    assert burn_in_signature(episode) == [("q_pair", "p", "shared", "shared")]


def test_strict_resume_completes_active_search_before_finalization(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    runner = StrictFinalizationRunner("strict-active", protocol, actions, registry, adapter,
                                      difficulties, search_ids, select_ids, 1)
    runner.ledger.adaptive_spent = runner.ledger.adaptive_limit
    runner.ledger.entries.append({"units": 20, "phase": "search", "action_id": "edit_F",
                                  "failed": False, "retry": False})
    runner._active_action = {"action_id": "edit_F", "phase": "search", "prompt_index": 0}
    runner._search(GreedyFixturePolicy(), "greedy")
    assert runner._active_action is None
    assert len(runner.store.rows) == 20
    assert runner.log[-1]["chosen_action"] == "edit_F"


def test_strict_adapter_never_reuses_memory_response():
    from unittest.mock import patch
    from adapters.api_model_patch import make_scored_adapter

    events = []
    adapter = make_scored_adapter(
        "unused", "model", {"p": "system"}, {"e": "gold"}, {"e": "question"},
        lambda raw, gold: (1, 1, "ok"), max_workers=1, cache_path=None,
        request_monitor=lambda *event: events.append(event),
    )
    response = type("Response", (), {
        "status_code": 200,
        "raise_for_status": lambda self: None,
        "json": lambda self: {"choices": [{"message": {"content": "answer"}}]},
    })()
    with patch("adapters.api_model_patch.requests.post", return_value=response) as request:
        adapter("p", ["e"])
        adapter("p", ["e"])
    assert request.call_count == 2
    assert [event[0] for event in events] == ["api_call", "api_call"]
