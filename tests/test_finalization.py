from __future__ import annotations

import numpy as np

from adapters.api_model_patch import make_scored_adapter
from probe_then_edit.finalization import InstrumentedEpisodeRunner
from probe_then_edit.selection import DSelectEvaluator
from test_episode import make_fixture


class GreedyFixturePolicy:
    def choose(self, **kwargs):
        return "edit_F"


def test_instrumented_runner_retains_decision_inputs_without_changing_selection(tmp_path):
    fixture = make_fixture(tmp_path)
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = fixture
    runner = InstrumentedEpisodeRunner("audit", protocol, actions, registry, adapter,
                                       difficulties, search_ids, select_ids, 1)
    original_score = runner._score
    result = runner.run(GreedyFixturePolicy(), "greedy")
    assert runner._score == original_score
    evidence = result["finalization"]
    assert set(evidence["candidate_prompt_hashes"]) == {p0.hash, pa.hash}
    assert len(evidence["candidate_ranking"]) == 2
    assert len(evidence["posterior_mean_ranking"]) == 2
    assert set(evidence["posterior_variances"]) == {p0.hash, pa.hash}
    assert set(evidence["selection_scores"]) == set(result["shortlist"])
    assert evidence["terminal_prompt_hash"] == result["final_prompt_hash"]
    assert set(evidence["selection_observations"]) == set(result["shortlist"])
    assert all(len(rows) == 20 for rows in evidence["selection_observations"].values())
    expected = DSelectEvaluator(select_ids, 20).evaluate(
        result["shortlist"], original_score, runner.ledger.__class__(120, 40, 80)
    )
    assert result["final_prompt_hash"] == expected


def test_finalization_records_burn_in_and_action_costs(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    runner = InstrumentedEpisodeRunner("audit", protocol, actions, registry, adapter,
                                       difficulties, search_ids, select_ids, 1)
    result = runner.run(GreedyFixturePolicy(), "greedy")
    assert result["burn_in_spent"] == 80
    assert all(step["chosen_cost"] == 20 for step in result["log"])
    assert all("remaining" in step for step in result["log"])
    assert result["finalization"]["selection_spent"] == 40


def test_finalization_checkpoint_resumes_selection_without_double_charge(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    state = tmp_path / "episode.state.json"
    runner = InstrumentedEpisodeRunner("audit", protocol, actions, registry, adapter,
                                       difficulties, search_ids, select_ids, 1, state)
    original_evaluate = DSelectEvaluator.evaluate
    calls = {"n": 0}

    def interrupt_after_first(self, shortlist, score, ledger):
        calls["n"] += 1
        if calls["n"] == 1:
            original_evaluate(self, shortlist[:1], score, ledger)
            raise KeyboardInterrupt
        return original_evaluate(self, shortlist, score, ledger)

    DSelectEvaluator.evaluate = interrupt_after_first
    try:
        with np.testing.assert_raises(KeyboardInterrupt):
            runner.run(GreedyFixturePolicy(), "greedy")
    finally:
        DSelectEvaluator.evaluate = original_evaluate
    saved_spent = runner.ledger.selection_spent
    assert saved_spent == 20
    resumed = InstrumentedEpisodeRunner("audit", protocol, actions, registry, adapter,
                                        difficulties, search_ids, select_ids, 1, state)
    result = resumed.run(GreedyFixturePolicy(), "greedy")
    assert result["selection_spent"] == 40
    assert set(result["finalization"]["selection_scores"]) == set(result["shortlist"])
    assert len(result["finalization"]["selection_observations"]) == 2


def test_request_monitor_reports_cache_hits_without_network(tmp_path):
    events = []
    adapter = make_scored_adapter(
        "unused", "model", {"p": "system"}, {"e": "gold"}, {"e": "question"},
        lambda raw, gold: (1, 1, "ok"), max_workers=1,
        cache_path=str(tmp_path / "cache.json"), request_monitor=lambda *event: events.append(event),
    )
    from unittest.mock import patch
    from probe_then_edit import Score
    response = type("Response", (), {"status_code": 200, "raise_for_status": lambda self: None,
                                      "json": lambda self: {"choices": [{"message": {"content": "answer"}}]}})()
    with patch("adapters.api_model_patch.requests.post", return_value=response):
        adapter("p", ["e"])
    with patch("adapters.api_model_patch.requests.post", side_effect=AssertionError("cache miss")):
        result = adapter("p", ["e"])
    assert result[0].correctness == 1
    assert [event[0] for event in events] == ["api_call", "cache_hit"]


def test_default_threshold_monitor_prints_every_request(capsys):
    from scripts.run_threshold_check import make_threshold_monitor
    from probe_then_edit import Score
    monitor = make_threshold_monitor("task")
    monitor(completed=1, total=2, example_id="a", prompt_hash="h" * 64, score=Score(1, 1, "", "ok"))
    monitor(completed=2, total=2, example_id="b", prompt_hash="h" * 64, score=Score(0, 1, "", "ok"))
    output = capsys.readouterr().out
    assert output.count("req#") == 2
    assert "item=a" in output and "item=b" in output
    assert "elapsed=-" not in output
    output.encode("cp1252")


def test_threshold_request_monitor_hashes_prompt(capsys):
    from scripts.run_threshold_check import make_request_monitor
    monitor = make_request_monitor("gsm8k")
    monitor("api_call", "model", "system", "question with Unicode minus \u2212")
    monitor("cache_hit", "model", "system", "question")
    output = capsys.readouterr().out
    assert output.count("API_CALL") == 1
    assert output.count("CACHE_HIT") == 1
    assert "prompt=" in output
    assert "\\u2212" in output
    output.encode("cp1252")


def test_resume_restores_terminal_results_without_new_requests(tmp_path):
    from scripts.run_threshold_check import evaluate_prompts_on_test
    prompt = "h" * 64
    previous = {prompt: {"accuracy": 0.5, "n_items": 2, "per_item": []}}
    restored = evaluate_prompts_on_test(
        lambda *_: (_ for _ in ()).throw(AssertionError("unexpected model call")),
        {prompt}, ["a", "b"], previous=previous, results_dir=tmp_path,
    )
    assert restored[prompt]["accuracy"] == 0.5
    assert not (tmp_path / "terminal_evaluations.partial.json").exists()
