from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from probe_then_edit import Score
from probe_then_edit.repro_audit.common import canonical_hash
from probe_then_edit.repro_audit.phase_a import first_trajectory_divergence, observation_differences
from probe_then_edit.repro_audit.phase_b1 import run_phase_b1
from probe_then_edit.repro_audit.phase_b2 import run_phase_b2
from probe_then_edit.repro_audit.phase_c import clopper_pearson, execute_manifest, summarize_isolation
from probe_then_edit.repro_audit.phase_d import prerequisites_met
from probe_then_edit.repro_audit.complete_replay import run_complete_replay
from probe_then_edit.repro_audit.threshold_synthetic import run_threshold_synthetic
from probe_then_edit.repro_audit.fixture_generation import generate_fixture
from probe_then_edit.repro_audit.recording_adapter import RecordingOpenRouterAdapter
from probe_then_edit.repro_audit.replay import (
    FixedObservationAdapter, MissingObservation, OrderedObservationAdapter, replay_episode,
)


def test_frozen_complete_fixture_replays_search_and_selection():
    root = Path(__file__).parents[1]
    fixture_path = root / "results/repro_audit/phase_b1_fixture_generation/replay_fixture.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    result = replay_episode(fixture, root / "protocol.yaml", fixture_path=fixture_path)
    assert result["status"] == "complete", result["reason"]
    assert result["final_prompt"] == fixture["final_prompt"]
    assert result["action_sequence"] == [step["chosen_action"] for step in fixture["log"]]


def test_ordered_adapter_preserves_repeated_request_observations():
    observations = [
        {"observation_index": 0, "prompt_hash": "p", "example_id": "e",
         "score": {"correctness": 0, "format_compliance": 1, "raw": "first", "parse_status": "ok"}},
        {"observation_index": 1, "prompt_hash": "p", "example_id": "e",
         "score": {"correctness": 1, "format_compliance": 1, "raw": "second", "parse_status": "ok"}},
    ]
    adapter = OrderedObservationAdapter(observations)
    assert [score.raw for score in adapter("p", ["e"])] == ["first"]
    assert [score.raw for score in adapter("p", ["e"])] == ["second"]
    with pytest.raises(MissingObservation, match="exhausted"):
        adapter("p", ["e"])


def test_recording_adapter_reports_progress(tmp_path):
    events = []
    class Response:
        def raise_for_status(self):
            return None
        def json(self):
            return {"choices": [{"message": {"content": "Answer: 1"}}]}
    adapter = RecordingOpenRouterAdapter(
        "secret", "model", {"p": "system"}, {"e": "1"}, {"e": "question"},
        lambda raw, gold: (1, 1, "ok"), tmp_path / "requests.json", "openai",
        post_fn=lambda *args, **kwargs: Response(),
        progress_callback=lambda event, payload: events.append(event),
    )
    adapter("p", ["e"])
    assert events == ["started", "completed"]
    resumed_events = []
    resumed = RecordingOpenRouterAdapter(
        "secret", "model", {"p": "system"}, {"e": "1"}, {"e": "question"},
        lambda raw, gold: (1, 1, "ok"), tmp_path / "requests.json", "openai",
        post_fn=lambda *args, **kwargs: pytest.fail("Resumed request must not call API"),
        progress_callback=lambda event, payload: resumed_events.append(event), resume=True,
    )
    assert resumed("p", ["e"])[0].correctness == 1
    assert resumed_events == ["resumed"]


def test_fixture_dry_run_plan_does_not_block_execution(tmp_path, monkeypatch):
    out = tmp_path / "fixture"
    protocol = tmp_path / "protocol.yaml"
    dataset = tmp_path / "data.json"
    protocol.write_text("protocol_version: v3\n", encoding="utf-8")
    dataset.write_text("[]", encoding="utf-8")
    assert generate_fixture(out, protocol, dataset, "openai")["status"] == "dry_run"
    monkeypatch.setattr("adapters.data_loader.load_gsm8k", lambda path: [])
    monkeypatch.setattr("adapters.data_loader.build_splits", lambda records, task, seed: {"D_search": [], "D_select": []})
    monkeypatch.setattr("probe_then_edit.repro_audit.fixture_generation.EpisodeRunner", lambda *args, **kwargs: None)
    # Completed fixtures must not be overwritten.
    (out / "replay_fixture.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Completed fixture"):
        generate_fixture(out, protocol, dataset, "openai", execute=True)


def test_complete_replay_acceptance(tmp_path, monkeypatch):
    fixture = {"episode_id": "ep", "planner": "greedy", "seed": 67,
               "final_prompt": "terminal", "observations": [{"prompt_hash": "p", "example_id": "e"}]}
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    monkeypatch.setattr("probe_then_edit.repro_audit.complete_replay.replay_episode",
                        lambda *args, **kwargs: {"status": "complete", "reason": "",
                                                "final_prompt": "terminal", "action_sequence": ["edit_V"]})
    result = run_complete_replay(fixture_path, tmp_path / "out", tmp_path / "protocol.yaml", repetitions=100)
    assert result["acceptance_passed"]
    assert result["episodes"][0]["n_complete"] == 100


def test_threshold_synthetic_invokes_production_planners(tmp_path):
    result = run_threshold_synthetic(tmp_path)
    assert len(result["tests"]) == 6
    assert all("observed" in test for test in result["tests"])


def test_phase_b1_executes_every_repetition_and_resumes(tmp_path, monkeypatch):
    checkpoint_dir = tmp_path / "input"
    checkpoint_dir.mkdir()
    record = {"episode_id": "ep", "planner": "greedy", "seed": 67,
              "observations": [{"prompt_hash": "p", "example_id": "e"}]}
    (checkpoint_dir / "threshold_ep.json").write_text(json.dumps(record), encoding="utf-8")
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text("protocol_version: v3\nplanner: {outer_samples: 10}\n", encoding="utf-8")
    calls = []
    result = {"status": "search_only", "reason": "missing selection",
              "final_prompt": None, "action_sequence": ["edit_V"]}
    def fake_replay(*args, **kwargs):
        calls.append(1)
        return result
    monkeypatch.setattr("probe_then_edit.repro_audit.phase_b1.replay_episode", fake_replay)
    out = tmp_path / "out"
    first = run_phase_b1(checkpoint_dir, out, protocol, repetitions=100,
                         executor_class=ThreadPoolExecutor)
    assert len(calls) == 100
    assert first["episodes"][0]["n_trials"] == 100
    assert first["episodes"][0]["unique_executions"] == 100
    second = run_phase_b1(checkpoint_dir, out, protocol, repetitions=100,
                          executor_class=ThreadPoolExecutor)
    assert len(calls) == 100
    assert second["episodes"][0]["n_trials"] == 100


def test_canonical_hash_preserves_non_finite_diagnostics():
    values = {"nan": float("nan"), "positive": float("inf"), "negative": float("-inf")}
    assert canonical_hash(values) == canonical_hash(values)
    assert canonical_hash(values) != canonical_hash({"nan": None, "positive": None, "negative": None})


def test_fixed_adapter_is_deterministic_and_fails_closed():
    observation = {"prompt_hash": "p", "example_id": "e", "score": {"correctness": 1, "format_compliance": 1, "raw": "Answer: 1", "parse_status": "ok"}}
    adapter = FixedObservationAdapter([observation])
    assert adapter("p", ["e"]) == adapter("p", ["e"])
    with pytest.raises(MissingObservation):
        adapter("p", ["missing"])


def test_phase_a_distinguishes_raw_and_semantic_changes():
    old = {"observations": [{"prompt_hash": "p", "example_id": "e", "action_id": "a", "score": {"raw": "Answer: 1", "correctness": 1, "format_compliance": 1, "parse_status": "ok"}}]}
    new = {"observations": [{"prompt_hash": "p", "example_id": "e", "action_id": "a", "score": {"raw": "Answer: 2", "correctness": 0, "format_compliance": 1, "parse_status": "ok"}}]}
    differences = observation_differences(old, new)
    assert differences[0]["comparison"] == "raw_response_differs"
    assert differences[0]["same_semantic_score"] is False
    divergence = first_trajectory_divergence({"log": [{"chosen_action": "a", "remaining": 20}]}, {"log": [{"chosen_action": "b", "remaining": 20}]})
    assert divergence["step"] == 0


def test_zero_variation_has_positive_upper_bound():
    lower, upper = clopper_pearson(0, 100)
    assert lower == 0
    assert 0.029 < upper < 0.037


def test_isolation_reports_three_variation_levels():
    rows = [{"request_id": "r", "error": "", "raw_differs_from_baseline": True,
             "semantic_differs_from_baseline": False, "score_relevant_differs_from_baseline": False,
             "raw_sha256": "b", "semantic_value": "same", "actual_provider": "p", "system_fingerprint": "f"},
            {"request_id": "r", "error": "", "raw_differs_from_baseline": False,
             "semantic_differs_from_baseline": False, "score_relevant_differs_from_baseline": False,
             "raw_sha256": "a", "semantic_value": "same", "actual_provider": "p", "system_fingerprint": "f"}]
    summary = summarize_isolation(rows)[0]
    assert summary["raw_variation_count"] == 1
    assert summary["semantic_variation_count"] == 0
    assert summary["score_relevant_variation_count"] == 0
    assert summary["action_ranking_variation"] == "unmeasured"
    assert summary["terminal_relevant_variation"] == "unmeasured"


def test_tvoi_synthetic_preregistration_and_pass(tmp_path):
    result = run_phase_b2(tmp_path)
    assert result["all_passed"]
    observed = {test["test"]: test["observed"] for test in result["tests"]}
    assert observed["high_information_low_cost_probe"][0] == "probe"
    assert observed["myopic_and_tvoi_differ"]["myopic"][0] == "edit"
    saved = json.loads((tmp_path / "tvoi_synthetic_preregistration.json").read_text())
    assert saved["specification_sha256"] == result["specification_sha256"]


def test_phase_c_mocked_execution_and_error_accounting(tmp_path):
    class Response:
        def __init__(self, text):
            self.text = text
        def raise_for_status(self):
            return None
        def json(self):
            return {"id": "id", "model": "m", "provider": "p", "choices": [{"message": {"content": self.text}, "finish_reason": "stop"}]}
    responses = iter([Response("Answer: 1"), Response("Answer: 2"), RuntimeError("network")])
    def post(*args, **kwargs):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value
    request = {"request_id": "r", "request_type": "real_mismatch", "canonical_request_hash": "h",
               "payload": {"model": "m", "messages": []}, "gold": "1", "repetitions": 3, "batch_size": 25}
    rows = execute_manifest([request], tmp_path, "secret", post_fn=post, sleep_fn=lambda _: None)
    summary = summarize_isolation(rows)[0]
    assert summary["n_calls"] == 3 and summary["n_successful"] == 2 and summary["n_errors"] == 1
    assert summary["raw_variation_count"] == 1
    assert summary["semantic_variation_count"] == 1
    assert summary["score_relevant_variation_count"] == 1


def test_phase_d_missing_prerequisites_fail_closed(tmp_path):
    eligible, reasons = prerequisites_met(tmp_path / "missing_b1.json", tmp_path / "missing_c.json")
    assert not eligible
    assert len(reasons) == 2
