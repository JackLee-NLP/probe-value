"""Fail-closed observation fixtures and deterministic EpisodeRunner replay."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from probe_then_edit import EpisodeRunner, GreedyPolicy, NoProbePolicy, Protocol, Score, UncertaintyPolicy
from scripts.run_threshold_check import PROMPTS, REGISTRY, make_action_conditional_ig, make_threshold_actions


@lru_cache(maxsize=1)
def _historical_search_ids_cached(protocol_path: Path) -> tuple[str, ...]:
    """Load immutable dataset/split definitions once per replay worker."""
    from adapters.data_loader import build_splits, load_gsm8k
    dataset_path = protocol_path.parent / "data" / "gsm8k_test.json"
    records = load_gsm8k(dataset_path)
    splits = build_splits(records, task="gsm8k", seed=11)
    return tuple(row["id"] for row in splits["D_search"])


class MissingObservation(RuntimeError):
    """Raised before any network fallback when a fixture lacks a request."""


class OrderedObservationAdapter:
    """Consume a complete fixture in its exact recorded request order."""

    def __init__(self, observations: list[dict[str, Any]]):
        self._observations = sorted(observations, key=lambda row: row["observation_index"])
        self.calls = 0
        self._position = 0

    def __call__(self, prompt_hash: str, example_ids: list[str]) -> list[Score]:
        self.calls += 1
        scores = []
        for example_id in example_ids:
            if self._position >= len(self._observations):
                raise MissingObservation(f"Fixture exhausted at observation {self._position}")
            observation = self._observations[self._position]
            if (observation["prompt_hash"], observation["example_id"]) != (prompt_hash, example_id):
                raise MissingObservation(
                    f"Observation order mismatch at {self._position}: "
                    f"expected {observation['prompt_hash'][:8]}/{observation['example_id']}, "
                    f"got {prompt_hash[:8]}/{example_id}"
                )
            scores.append(Score(**observation["score"]))
            self._position += 1
        return scores


class FixedObservationAdapter:
    """Lookup-only adapter for unversioned historical search observations."""

    def __init__(self, observations: list[dict[str, Any]]):
        self._observations: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls = 0
        for observation in observations:
            key = (observation["prompt_hash"], observation["example_id"])
            previous = self._observations.get(key)
            if previous is not None and previous["score"] != observation["score"]:
                raise ValueError(f"Conflicting fixed observations for {key}")
            self._observations[key] = observation

    def __call__(self, prompt_hash: str, example_ids: list[str]) -> list[Score]:
        self.calls += 1
        scores = []
        for example_id in example_ids:
            key = (prompt_hash, example_id)
            if key not in self._observations:
                raise MissingObservation(f"No fixed observation for prompt={prompt_hash[:8]} example={example_id}")
            scores.append(Score(**self._observations[key]["score"]))
        return scores


def _stable_difficulty(task: str, example_id: str) -> float:
    digest = hashlib.sha256(f"{task}\0{example_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _fixture_ids(observations: list[dict[str, Any]], task: str) -> tuple[list[str], dict[str, float]]:
    ids = sorted({row["example_id"] for row in observations})
    return ids, {example_id: _stable_difficulty(task, example_id) for example_id in ids}


def _historical_search_ids(record: dict[str, Any], protocol_path: Path) -> list[str]:
    """Recover the frozen D_search order from the current dataset/split code.

    This is a reconstruction hypothesis, not launch-time proof. The caller
    records its source and hash; Phase-D fixtures store the IDs explicitly.
    """
    return list(_historical_search_ids_cached(protocol_path))


def make_protocol(protocol_path: Path, d_select_size: int) -> Protocol:
    protocol = Protocol.load(protocol_path)
    protocol.raw["belief_model"]["allowed_interactions"] = ["F:R"]
    protocol.raw["budget"]["adaptive_budget_B"] = 400
    protocol.raw["budget"]["search_allowance"] = 320
    protocol.raw["shortlist"]["slice_size"] = d_select_size
    protocol.raw["budget"]["common_selection_allowance"] = protocol.raw["shortlist"]["k"] * d_select_size
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = 400 + protocol.raw["budget"]["common_selection_allowance"]
    return protocol


def make_policy(name: str):
    if name == "greedy":
        return GreedyPolicy(), "greedy"
    if name == "no_probe":
        return NoProbePolicy(["edit_F", "edit_R", "edit_V"]), "greedy"
    if name == "uncertainty":
        return UncertaintyPolicy(make_action_conditional_ig(REGISTRY), score_both_roles=True, cost_normalize=True), "greedy"
    if name == "myopic":
        return None, "myopic"
    if name == "tvoi":
        return None, "lookahead"
    raise ValueError(f"Unknown planner: {name}")


def replay_episode(record: dict[str, Any], protocol_path: Path, planner: str | None = None,
                   fixture_path: Path | None = None) -> dict[str, Any]:
    """Replay one recorded trajectory, failing closed on uncovered requests.

    Historical threshold checkpoints omit D_select observations. Consequently their
    replay status is normally ``search_only``; a complete terminal claim requires
    a Phase-D fixture containing selection observations.
    """
    observations = record.get("observations")
    if not isinstance(observations, list) or not observations:
        raise MissingObservation("Artifact has no observations; replay is not possible")
    planner = planner or record["planner"]
    task = record.get("task", "gsm8k")
    seed = int(record["seed"])
    d_select_size = int(record["d_select_size"])
    search_ids, difficulties = _fixture_ids(observations, task)
    # Phase-D fixtures store exact IDs. Historical threshold runs used zero
    # difficulties and the frozen D_search order; reconstruct that order from
    # the current loader rather than sorting the observation IDs.
    if "d_search_ids" in record:
        search_ids = list(record["d_search_ids"])
    else:
        search_ids = _historical_search_ids(record, protocol_path)
        difficulties = {example_id: 0.0 for example_id in search_ids}
    difficulties.update(record.get("example_difficulties", {}))
    select_ids = record.get("d_select_slice_ids")
    if select_ids is None:
        select_ids = [f"unavailable_select_{index}" for index in range(d_select_size)]
    adapter = (OrderedObservationAdapter(observations)
               if record.get("fixture_version") == 1
               else FixedObservationAdapter(observations))
    burn_in_order = None
    actions = make_threshold_actions(2.0 if record.get("fixture_version") == 1 else 1.0)
    if record.get("fixture_version") == 1:
        burn_in_order = tuple(dict.fromkeys(
            row["action_id"] for row in observations if row.get("phase") == "burn_in"
        ))
    runner = EpisodeRunner(
        episode_id=f"replay_{record.get('episode_id', 'unknown')}_{planner}",
        protocol=make_protocol(protocol_path, d_select_size),
        actions=actions, registry=REGISTRY, model_adapter=adapter,
        example_difficulties=np.array([difficulties[eid] for eid in search_ids]),
        d_search_ids=search_ids, d_select_slice_ids=select_ids, seed=seed,
        checkpoint_path=None, burn_in_order=burn_in_order,
    )
    policy, kind = make_policy(planner)
    try:
        result = runner.run(policy, kind, verbose=False)
    except MissingObservation as error:
        return {
            "status": "search_only" if select_ids[0].startswith("unavailable_select_") else "incomplete_fixture",
            "reason": str(error), "final_prompt": None,
            "action_sequence": [step["chosen_action"] for step in runner.log],
            "observation_count": len(observations), "adapter_calls": adapter.calls,
            "fixture_path": str(fixture_path) if fixture_path else None,
        }
    return {
        "status": "complete", "reason": "", "final_prompt": result["final_prompt_hash"],
        "action_sequence": [step["chosen_action"] for step in result["log"]],
        "observation_count": len(observations), "adapter_calls": adapter.calls,
        "fixture_path": str(fixture_path) if fixture_path else None,
    }


def summarize_replays(results: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [row for row in results if row["status"] == "complete"]
    return {
        "n_trials": len(results),
        "n_complete": len(complete),
        "n_search_only": sum(row["status"] == "search_only" for row in results),
        "n_incomplete": sum(row["status"] == "incomplete_fixture" for row in results),
        "unique_terminal_prompts": sorted({row["final_prompt"] for row in complete}),
        "unique_action_sequences": sorted({tuple(row["action_sequence"]) for row in results}),
        "local_terminal_determinism": len({row["final_prompt"] for row in complete}) <= 1 if complete else "unverifiable",
        "local_action_determinism": len({tuple(row["action_sequence"]) for row in results}) <= 1,
        "note": "Search-only replay does not establish terminal determinism.",
    }
