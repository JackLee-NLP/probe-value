import copy
import json
import numpy as np
import yaml
import pytest
from probe_then_edit import (
    Action, EpisodeRunner, Prompt, PromptRegistry, Protocol, Role, Score,
)
from probe_then_edit.objectives import ObjectiveVersionMismatch


def make_protocol(tmp_path, *, adaptive=120, search=40, selection=40):
    raw = copy.deepcopy(Protocol.load("protocol.yaml").raw)
    raw["budget"] = {
        "adaptive_budget_B": adaptive,
        "burn_in": 80,
        "search_allowance": search,
        "common_selection_allowance": selection,
        "total_target_evaluation_ceiling_per_policy": adaptive + selection,
    }
    raw["planner"] = {"outer_samples": 2, "inner_samples": 2, "batch_size": 20}
    raw["shortlist"] = {"k": 2, "minimum_evaluations_per_prompt": 20, "slice_size": 20}
    path = tmp_path / "protocol.yml"
    path.write_text(yaml.safe_dump(raw))
    return Protocol.load(path)


def make_fixture(tmp_path):
    protocol = make_protocol(tmp_path)
    registry = PromptRegistry()
    p0 = Prompt("p0", {"F": "active", "R": "off", "V": "off"})
    pa = Prompt("pa", {"F": "off", "R": "active", "V": "off"})
    registry.register(p0); registry.register(pa)
    actions = [
        Action("burn_p0", Role.EDIT, 20, prompt_hashes=(p0.hash,)),
        Action("burn_pa", Role.EDIT, 20, prompt_hashes=(pa.hash,)),
        Action("q_pair", Role.PROBE, 40, 2, (p0.hash, pa.hash)),
        Action("edit_F", Role.EDIT, 20, prompt_hashes=(p0.hash,)),
        Action("edit_R", Role.EDIT, 20, prompt_hashes=(pa.hash,)),
    ]
    def adapter(prompt_hash, ids):
        offset = 1 if prompt_hash == p0.hash else 0
        return [Score((int(i[1:]) + offset) % 2, 1, "", "ok") for i in ids]
    search_ids = [f"s{i}" for i in range(100)]
    select_ids = [f"d{i}" for i in range(20)]
    # Adapter parses either prefix; difficulty is required only for search IDs.
    difficulties = np.linspace(-1, 1, len(search_ids))
    return protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties


def test_episode_end_to_end_greedy(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    class GreedyFixturePolicy:
        def choose(self, **kwargs): return "edit_F"
    result = EpisodeRunner("ep-greedy", protocol, actions, registry, adapter,
                           difficulties, search_ids, select_ids, 1).run(
                               GreedyFixturePolicy(), "greedy")
    assert result["burn_in_spent"] == 80
    assert result["adaptive_spent"] == 120
    assert result["selection_spent"] == 40
    assert result["final_prompt_hash"] in (p0.hash, pa.hash)
    assert len(result["log"]) == 2


def test_episode_end_to_end_lookahead_exercises_update(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    runner = EpisodeRunner("ep-lookahead", protocol, actions, registry, adapter,
                           difficulties, search_ids, select_ids, 2)
    calls = {"n": 0}
    original_update = runner._update
    def counted_update(*args, **kwargs):
        calls["n"] += 1
        return original_update(*args, **kwargs)
    runner._update = counted_update
    result = runner.run(None, "lookahead")
    assert calls["n"] > 0
    assert result["burn_in_spent"] == 80
    assert result["adaptive_spent"] == 120
    assert result["selection_spent"] == 40
    assert result["final_prompt_hash"] in (p0.hash, pa.hash)


def test_episode_rejects_incomplete_burn_in(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    incomplete = [a for a in actions if a.id != "q_pair"]
    runner = EpisodeRunner("ep-bad", protocol, incomplete, registry, adapter,
                           difficulties, search_ids, select_ids, 3)
    with pytest.raises(RuntimeError, match="burn-in actions must total 80"):
        runner.run(None, "lookahead")


def test_planner_checkpoint_contains_and_validates_objective_version(tmp_path):
    protocol, registry, p0, pa, actions, adapter, search_ids, select_ids, difficulties = make_fixture(tmp_path)
    checkpoint = tmp_path / "planner.state.json"
    runner = EpisodeRunner("ep-versioned", protocol, actions, registry, adapter,
                           difficulties, search_ids, select_ids, 4, checkpoint)
    runner.run(None, "lookahead")
    saved = json.loads(checkpoint.read_text())
    assert saved["planner_objective"]["name"] == "horizon2"
    assert saved["planner_objective"]["version"] == "canonical-h2-v1"
    saved["planner_objective"]["version"] = "legacy-unversioned"
    checkpoint.write_text(json.dumps(saved))
    resumed = EpisodeRunner("ep-versioned", protocol, actions, registry, adapter,
                            difficulties, search_ids, select_ids, 4, checkpoint)
    with pytest.raises(ObjectiveVersionMismatch):
        resumed.run(None, "lookahead")
    assert checkpoint.exists()
