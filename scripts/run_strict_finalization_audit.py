"""Run three matched finalization cases under strict 60+320+60 accounting.

Fresh responses only: cache_path=None. No original result is modified.
    python -u scripts/run_strict_finalization_audit.py
Resume uses the same fresh-response cache and completed-episode checkpoints:
    python -u scripts/run_strict_finalization_audit.py --resume-checkpoint
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adapters.api_model import get_openrouter_api_key
from adapters.api_model_patch import make_scored_adapter, make_ifbench_scorer, score_gsm8k
from probe_then_edit import DatasetPartitioner, GreedyPolicy, Protocol
from probe_then_edit.core import Action, Observation, Prompt, PromptRegistry, Role, stable_hash
from probe_then_edit.strict_finalization import StrictFinalizationRunner

PROMPTS = {
    "p0": Prompt(
        "You are a helpful assistant. Answer the following question clearly "
        "and concisely. Prefix your final answer with 'Answer: '.",
        {"F": "active", "R": "active", "V": "active"},
    ),
    "p_F": Prompt(
        "Respond ONLY with valid JSON of the form {\"answer\": \"<your answer>\"}. "
        "Do not add any text outside the JSON.",
        {"F": "replaced", "R": "active", "V": "active"},
    ),
    "p_R": Prompt(
        "Answer the question with a single short phrase. Do not explain your "
        "reasoning. Prefix your final answer with 'Answer: '.",
        {"F": "replaced", "R": "replaced", "V": "active"},
    ),
    "p_V": Prompt("Answer: ", {"F": "active", "R": "active", "V": "removed"}),
}
REGISTRY = PromptRegistry()
for prompt in PROMPTS.values():
    REGISTRY.register(prompt)


def make_threshold_actions(probe_cost_ratio: float = 1.0) -> list[Action]:
    if probe_cost_ratio != 1.0:
        raise ValueError("Strict rerun requires probe_cost_ratio=1.0")
    return [
        Action("burn_p0", Role.EDIT, 20, prompt_hashes=(PROMPTS["p0"].hash,)),
        Action("burn_pa", Role.EDIT, 20, prompt_hashes=(PROMPTS["p_F"].hash,)),
        Action("q_pair", Role.PROBE, 20, contrast_prompts=2,
               prompt_hashes=(PROMPTS["p0"].hash, PROMPTS["p_F"].hash)),
        Action("edit_F", Role.EDIT, 20, prompt_hashes=(PROMPTS["p_F"].hash,)),
        Action("edit_R", Role.EDIT, 20, prompt_hashes=(PROMPTS["p_R"].hash,)),
        Action("edit_V", Role.EDIT, 20, prompt_hashes=(PROMPTS["p_V"].hash,)),
    ]


def make_threshold_monitor(task_name: str, every: int = 1):
    def monitor(**event: Any) -> None:
        score = event["score"]
        print(f"      {task_name} item={event['example_id']} "
              f"prompt={event['prompt_hash'][:8]} status={score.parse_status} "
              f"correct={score.correctness}", flush=True)
    return monitor


def make_request_monitor(task_name: str):
    def monitor(kind: str, model: str, system_prompt: str, user_message: str) -> None:
        print(f"      {task_name} {kind.upper()} model={model} "
              f"question={ascii(user_message[:120])}", flush=True)
    return monitor


def load_local_records(task: str) -> list[dict[str, Any]]:
    if task == "gsm8k":
        path = ROOT / "data/gsm8k_test.json"
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise RuntimeError(f"GSM8K data must be a JSON list: {path}")
        return records
    path = ROOT / "IFBench/data/IFBench_test.jsonl"
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            records.append({"id": str(item["key"]), "question": item["prompt"],
                            "answer": "", "instruction_id_list": item["instruction_id_list"],
                            "kwargs": item["kwargs"],
                            "instruction_family": item["instruction_id_list"][0]})
    return records


def build_splits(records: list[dict[str, Any]], task: str, seed: int = 11):
    sizes = ({"D_source": 30, "D_H1": 30, "D_search": 100, "D_select": 60,
              "D_mechanism": 30, "D_test": 50} if task == "ifbench" else
             {"D_source": 150, "D_H1": 150, "D_search": 300, "D_select": 150,
              "D_mechanism": 150, "D_test": 300})
    group_key = "instruction_family" if task == "ifbench" else "supporting_document_combination"
    return DatasetPartitioner(task=task, group_key=group_key).partition(records, sizes=sizes, seed=seed)


def evaluate_prompts_on_test(adapter, unique_prompts, test_ids, results_dir):
    evaluations = {}
    checkpoint = results_dir / "terminal_evaluations.partial.json"
    for prompt_hash in sorted(unique_prompts):
        scores = adapter(prompt_hash, test_ids)
        evaluations[prompt_hash] = {
            "accuracy": float(np.mean([score.correctness for score in scores])),
            "n_items": len(scores),
            "per_item": [{"example_id": example_id, "correctness": score.correctness,
                          "format_compliance": score.format_compliance,
                          "parse_status": score.parse_status, "raw": score.raw[:200]}
                         for example_id, score in zip(test_ids, scores)],
        }
        write(checkpoint, evaluations)
    return evaluations

CASES = (
    ("A", "gsm8k", "openai/gpt-4o-mini", False),
    ("B", "ifbench", "openai/gpt-4o-mini", False),
    ("C", "ifbench", "deepseek/deepseek-v4.1-flash-1017", True),
)
SOURCE_FILES = (
    "protocol.yaml", "scripts/run_threshold_check.py", "scripts/run_strict_finalization_audit.py",
    "src/probe_then_edit/episode.py", "src/probe_then_edit/finalization.py",
    "src/probe_then_edit/strict_finalization.py", "src/probe_then_edit/policies.py",
    "src/probe_then_edit/planner.py", "src/probe_then_edit/belief.py",
    "src/probe_then_edit/selection.py", "src/probe_then_edit/shortlist.py",
    "adapters/api_model_patch.py", "adapters/data_loader.py",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def observation_record(row: Observation) -> dict[str, Any]:
    return {
        "episode_id": row.episode_id, "action_id": row.action_id,
        "prompt_hash": row.prompt_hash, "example_id": row.example_id,
        "score": {"correctness": row.score.correctness,
                  "format_compliance": row.score.format_compliance,
                  "raw": row.score.raw, "parse_status": row.score.parse_status},
        "target_calls": row.target_calls, "tokens": row.tokens, "stratum": row.stratum,
        "phase": row.stratum.get("strict_phase"),
        "response_provenance": "fresh_api_no_cache",
    }


def restore_observation(row: dict[str, Any]) -> Observation:
    from probe_then_edit import Score
    return Observation(row["episode_id"], row["action_id"], row["prompt_hash"],
                       row["example_id"], Score(**row["score"]), row.get("target_calls", 1),
                       row.get("tokens", 0), row.get("stratum", {}))


def burn_in_signature(episode: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    return [
        (row["action_id"], row["prompt_hash"], row["example_id"], row["score"]["raw"])
        for row in episode["observations"] if row.get("phase") == "burn_in"
    ]


def validate_configuration(protocol: Protocol) -> dict[str, Any]:
    actions = make_threshold_actions(1.0)
    probe = next(action for action in actions if action.id == "q_pair")
    edits = [action for action in actions if action.id.startswith("edit_")]
    checks = {
        "probe_ratio_1": probe.cost == 20,
        "paired_probe_20_calls": probe.cost // len(probe.prompt_hashes) == 10 and len(probe.prompt_hashes) == 2,
        "edit_20_calls": all(action.cost == 20 for action in edits),
        "burn_in_60": sum(action.cost for action in actions if action.id in ("burn_p0", "burn_pa", "q_pair")) == 60,
        "search_limit_320": (protocol.raw["budget"]["search_allowance"] == 320
                             and protocol.raw["budget"]["adaptive_budget_B"] == 380),
        "selection_60": protocol.raw["shortlist"]["k"] * protocol.raw["shortlist"]["slice_size"] == 60,
        "shortlist_top_3": protocol.raw["shortlist"]["k"] == 3,
        "selection_examples_20": protocol.raw["shortlist"]["slice_size"] == 20,
        "prior_sd_2": protocol.raw["belief_model"]["prior_sd"] == 2.0,
        "candidate_registry_4": len(REGISTRY.prompts) == 4,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Strict preflight INVALID: {checks}")
    return {"status": "PASS", "checks": checks,
            "configuration": {"probe_cost_ratio": 1.0, "edit_calls": 20,
                              "paired_probe_calls": 20, "burn_in_calls": 60,
                              "policy_search_max_calls": 320, "selection_calls": 60,
                              "maximum_total_calls": 440, "shortlist_k": 3,
                              "selection_examples": 20, "prior_sd": 2.0,
                              "temperature": 0, "max_tokens": 256}}


def run_case(case: tuple[str, str, str, bool], out_root: Path, resume: bool) -> dict[str, Any]:
    label, task, model, disable_reasoning = case
    case_dir = out_root / f"{label}_{task}_s11"
    case_dir.mkdir(parents=True, exist_ok=True)
    protocol = Protocol.load(ROOT / "protocol.yaml")
    protocol.raw["belief_model"]["allowed_interactions"] = ["F:R"]
    protocol.raw["budget"]["adaptive_budget_B"] = 380
    protocol.raw["budget"]["search_allowance"] = 320
    protocol.raw["shortlist"]["slice_size"] = 20
    protocol.raw["budget"]["common_selection_allowance"] = 60
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = 440
    preflight = validate_configuration(protocol)
    records = load_local_records(task)
    splits = build_splits(records, task=task, seed=11)
    search_ids = [row["id"] for row in splits["D_search"]]
    select_ids = [row["id"] for row in splits["D_select"]]
    test_ids = [row["id"] for row in splits["D_test"]]
    rng = np.random.default_rng(protocol.raw["seeds"]["d_select_slice"] + 11)
    selection_slice = list(rng.choice(select_ids, size=20, replace=False))
    gold = ({row["id"]: {"scorer_per_example": True, **row} for row in records}
            if task == "ifbench" else {row["id"]: row["answer"] for row in records})
    provenance_path = case_dir / "request_response_provenance.jsonl"
    provenance_lock = __import__("threading").Lock()

    request_count = 0

    def trace_request(kind: str, request_model: str, system_prompt: str, user_message: str) -> None:
        nonlocal request_count
        request_count += 1
        if kind != "api_call":
            raise RuntimeError(f"Strict fresh run encountered non-fresh event: {kind}")
        record = {"event": "request", "request_index": request_count, "model": request_model,
                  "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
                  "user_message": user_message, "cache_used": False}
        with provenance_lock:
            with provenance_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        make_request_monitor(f"strict-{label}")(kind, request_model, system_prompt, user_message)

    def trace_response(**event: Any) -> None:
        score = event["score"]
        record = {"event": "response", "example_id": event["example_id"],
                  "prompt_hash": event["prompt_hash"], "raw": score.raw,
                  "correctness": score.correctness, "parse_status": score.parse_status,
                  "cache_used": False}
        with provenance_lock:
            with provenance_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        make_threshold_monitor(f"strict-{label}", every=1)(**event)

    adapter = make_scored_adapter(
        get_openrouter_api_key(model), model,
        {prompt.hash: prompt.text for prompt in PROMPTS.values()}, gold,
        {row["id"]: row["question"] for row in records},
        make_ifbench_scorer if task == "ifbench" else score_gsm8k,
        max_tokens=256, max_workers=1, cache_path=None,
        disable_reasoning=disable_reasoning,
        request_monitor=trace_request,
        progress_callback=trace_response,
    )
    episodes = []
    shared_burn = None
    burn_path = case_dir / "shared_burn_in.json"
    if resume and burn_path.exists():
        shared_burn = [restore_observation(row) for row in json.loads(burn_path.read_text(encoding="utf-8"))]
    for planner in ("greedy", "tvoi"):
        checkpoint = case_dir / "checkpoints" / f"threshold_{task}_{planner}_s11_d20.json"
        state = checkpoint.with_suffix(".state.json")
        if checkpoint.exists() and resume:
            episode = json.loads(checkpoint.read_text(encoding="utf-8"))
            if episode.get("budget_validation", {}).get("status") != "PASS":
                raise RuntimeError(f"Existing episode is INVALID: {checkpoint}")
            episodes.append(episode)
            if shared_burn is None:
                shared_burn = [restore_observation(row) for row in episode["observations"]
                               if row.get("phase") == "burn_in"]
            continue
        if (checkpoint.exists() or state.exists()) and not resume:
            raise FileExistsError(f"Cold strict run refuses existing state: {checkpoint}")
        runner = StrictFinalizationRunner(
            f"strict_{task}_{planner}_s11_d20", protocol, make_threshold_actions(1.0),
            REGISTRY, adapter, np.zeros(len(search_ids)), search_ids, selection_slice,
            11, state, shared_burn_in=shared_burn,
        )
        result = runner.run(GreedyPolicy() if planner == "greedy" else None,
                            "greedy" if planner == "greedy" else "lookahead")
        burn_rows, _ = runner._observations_by_phase()
        current_burn = burn_rows["burn_in"]
        if shared_burn is None:
            shared_burn = list(current_burn)
            write(burn_path, [observation_record(row) for row in shared_burn])
        elif [(row.prompt_hash, row.example_id, row.score.raw) for row in current_burn] != [
                (row.prompt_hash, row.example_id, row.score.raw) for row in shared_burn]:
            raise RuntimeError(f"Shared burn-in mismatch: {case_dir}")
        episode = {
            "episode_id": runner.episode_id, "task": task, "model": model, "seed": 11,
            "planner": planner, "requested_planner_name": planner,
            "resolved_planner_name": "horizon2" if planner == "tvoi" else "greedy",
            "d_select_size": 20, "probe_cost_ratio": 1.0,
            "candidate_prompt_hashes": sorted(REGISTRY.prompts),
            "final_prompt": result["final_prompt_hash"],
            "adaptive_spent": result["adaptive_spent"],
            "burn_in_spent": result["burn_in_spent"],
            "selection_spent": result["selection_spent"],
            "log": result["log"], "finalization": result["finalization"],
            "observations": [observation_record(row) for row in runner.store.rows],
            "budget_validation": result["budget_validation"],
            "shared_burn_in": result["shared_burn_in"],
            "status": "VALID",
        }
        write(checkpoint, episode)
        state.unlink(missing_ok=True)
        episodes.append(episode)
    if len(episodes) != 2:
        raise RuntimeError(f"Matched pair incomplete: {case_dir}")
    burn_sets = [burn_in_signature(episode) for episode in episodes]
    if burn_sets[0] != burn_sets[1]:
        raise RuntimeError(f"Matched burn-in observations differ: {case_dir}")
    terminal = evaluate_prompts_on_test(
        adapter, {episode["final_prompt"] for episode in episodes}, test_ids,
        results_dir=case_dir,
    )
    results = []
    for episode in episodes:
        evaluation = terminal[episode["final_prompt"]]
        reconstructed = sum(row["correctness"] for row in evaluation["per_item"]) / evaluation["n_items"]
        if not np.isclose(reconstructed, evaluation["accuracy"]):
            raise RuntimeError(f"Terminal utility does not reconstruct: {episode['episode_id']}")
        results.append({"task": task, "model": model, "seed": 11,
                        "planner": episode["planner"],
                        "resolved_planner_name": episode["resolved_planner_name"],
                        "final_prompt": episode["final_prompt"],
                        "terminal_utility": evaluation["accuracy"],
                        "n_items": evaluation["n_items"], "status": "VALID"})
    threshold = {"case": label, "task": task, "model": model, "seed": 11,
            "episodes": episodes, "results": results, "terminal_evaluations": terminal,
            "meta": {"target_model": model, "temperature": 0, "max_tokens": 256,
                     "disable_reasoning": disable_reasoning, "cache_path": None,
                     "fresh_api_responses": True, "configuration": preflight["configuration"],
                     "request_response_provenance": provenance_path.as_posix(),
                     "request_response_note": "Append-only log includes requests from interrupted or failed attempts; completed-episode accounting uses checkpoint observations, not this raw log count.",
                     "selection_item_ids": [str(value) for value in selection_slice],
                     "terminal_test_item_ids": test_ids,
                     "source_hashes": {path: sha256(ROOT / path) for path in SOURCE_FILES}}}
    write(case_dir / "threshold_results.json", threshold)
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-checkpoint", action="store_true")
    parser.add_argument("--results-root", type=Path,
                        default=Path("results/finalization_audit_strict"))
    args = parser.parse_args()
    if args.results_root.exists() and any(args.results_root.iterdir()) and not args.resume_checkpoint:
        raise FileExistsError(
            f"Cold strict run refuses existing output root: {args.results_root}. "
            "Use a new --results-root; over-budget states cannot be resumed as valid."
        )
    args.results_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for case in CASES:
        print(f"STRICT_CASE_START {case[0]} {case[1]} {case[2]}", flush=True)
        run_case(case, args.results_root, args.resume_checkpoint)
        print(f"STRICT_CASE_COMPLETE {case[0]}", flush=True)
    print(f"STRICT_ALL_COMPLETE seconds={time.time() - started:.1f}", flush=True)
    print("NEXT python scripts/analyze_strict_finalization.py", flush=True)


if __name__ == "__main__":
    main()
