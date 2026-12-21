"""Run matched GSM8K and IFBench experiments.

Default model: openai/gpt-4o-mini. Use explicit task, seed, planner, and
selection-size arguments; every model run requires an OpenRouter API key.
The command-line planner name ``tvoi`` resolves to canonical Horizon-2.

Phase 0 repair applied to uncertainty:
  - ig_fn is now action-conditional (per-prompt posterior variance xᵀΣx)
  - UncertaintyPolicy scores both PROBE and EDIT actions
  - UncertaintyPolicy normalizes by action cost

Rerun with --expand-gsm8k --force-rerun-uncertainty to regenerate the
10-seed GSM8K uncertainty results after the repair.
"""

import sys
import json
import time
import argparse
import threading
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from probe_then_edit import (
    Protocol, Prompt, PromptRegistry, Action, Role, Score, EpisodeRunner,
    GreedyPolicy, NoProbePolicy, UncertaintyPolicy,
)
from probe_then_edit.finalization import InstrumentedEpisodeRunner
from probe_then_edit.core import stable_hash
from adapters.api_model import get_openrouter_api_key
from adapters.api_model_patch import make_scored_adapter, score_gsm8k, make_ifbench_scorer
from adapters.data_loader import load_gsm8k, load_ifbench, build_splits


TARGET_MODEL = "openai/gpt-4o-mini"
RESULTS_DIR = Path("results/threshold_check")
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
MONITOR_LOCK = threading.Lock()


# --- Prompts -------------------------------------------------------------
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
    "p_V": Prompt(
        "Answer: ",
        {"F": "active", "R": "active", "V": "removed"},
    ),
}

REGISTRY = PromptRegistry()
for p in PROMPTS.values():
    REGISTRY.register(p)


# --- Task-specific setups ------------------------------------------------
TASK_CFG = {
    "gsm8k":   {"loader": load_gsm8k,   "scorer": score_gsm8k},
    "ifbench": {"loader": load_ifbench, "scorer": score_gsm8k},
}


def make_threshold_actions(probe_cost_ratio: float = 1.0):
    if probe_cost_ratio <= 0:
        raise ValueError("probe_cost_ratio must be positive")
    return [
        Action("burn_p0", Role.EDIT,  20, prompt_hashes=(PROMPTS["p0"].hash,)),
        Action("burn_pa", Role.EDIT,  20, prompt_hashes=(PROMPTS["p_F"].hash,)),
        Action("q_pair",  Role.PROBE, round(20 * probe_cost_ratio), contrast_prompts=2,
               prompt_hashes=(PROMPTS["p0"].hash, PROMPTS["p_F"].hash)),
        Action("edit_F",  Role.EDIT,  20, prompt_hashes=(PROMPTS["p_F"].hash,)),
        Action("edit_R",  Role.EDIT,  20, prompt_hashes=(PROMPTS["p_R"].hash,)),
        Action("edit_V",  Role.EDIT,  20, prompt_hashes=(PROMPTS["p_V"].hash,)),
    ]


# --- Phase 0 repair: action-conditional IG ------------------------------
def make_action_conditional_ig(registry):
    """Return an ig_fn that scores an action by the posterior predictive
    variance of the prompts it touches.

    For each prompt h in action.prompt_hashes, compute x_hᵀ Σ x_h where
    x_h is the prompt's feature vector and Σ is the Laplace posterior
    covariance. Sum across prompts (probes touch 2, edits touch 1).
    Higher posterior uncertainty → higher score.

    This is a *variance proxy* for information gain, not the exact
    expected information gain H(b) − E_o[H(b^{q,o})]. It is action-
    conditional (depends on h), which the pre-repair version was not.
    """
    def ig(belief, action):
        if belief is None:
            return 0.0
        names_without_d = tuple(n for n in belief.names if n != "_difficulty")
        total_var = 0.0
        for h in action.prompt_hashes:
            try:
                prompt = registry.get(h)
            except KeyError:
                continue
            x = prompt.feature_vector(names_without_d)
            if "_difficulty" in belief.names:
                x = np.concatenate([x, [0.0]])
            total_var += float(x @ belief.covariance @ x)
        return total_var
    return ig


def make_threshold_monitor(task_name, every=1, started_at=None):
    """Print every completed request; never suppress progress by default."""
    counter = {"n": 0}
    lock = threading.Lock()
    started_at = time.monotonic() if started_at is None else started_at

    def monitor(**event):
        with lock:
            counter["n"] += 1
            n = counter["n"]
        if n % every != 0:
            return
        score = event["score"]
        line = (
            f"      [{time.strftime('%H:%M:%S')}] {task_name} "
            f"elapsed={time.monotonic() - started_at:.1f}s "
            f"req#{n} batch=({event['completed']}/{event['total']}) "
            f"item={event['example_id']} prompt={event['prompt_hash'][:8]} "
            f"status={score.parse_status} correct={score.correctness}"
        )
        with MONITOR_LOCK:
            print(line, flush=True)
    return monitor


def make_request_monitor(task_name):
    """Distinguish fresh network work from responses recovered from cache."""
    def monitor(kind, model, system_prompt, user_message):
        prompt_hash = stable_hash(system_prompt)
        # Console previews must not fail on Unicode benchmark questions. The
        # original user_message is passed unchanged to the model adapter.
        preview = ascii(user_message[:120])
        with MONITOR_LOCK:
            print(f"      [{time.strftime('%H:%M:%S')}] {task_name} {kind.upper()} "
                  f"model={model} prompt={prompt_hash[:8]} "
                  f"question={preview}", flush=True)
    return monitor


def baseline_classify(adapter, d_dev_ids, n_samples=150):
    ids = d_dev_ids[:n_samples]
    scores = adapter(PROMPTS["p0"].hash, ids)
    acc = float(np.mean([s.correctness for s in scores]))
    fmt = float(np.mean([s.format_compliance for s in scores]))
    if acc < 0.20:
        status = "floor"
    elif acc < 0.80:
        status = "headroom"
    else:
        status = "ceiling"
    return {"P0_acc": acc, "format_compliance": fmt, "status": status}


def run_one_episode(task_name, task_cfg, seed, planner_name, d_select_size,
                    protocol, adapter, d_search_ids, d_select_ids, ig_fn,
                    probe_cost_ratio=1.0, allow_cached_episode=True,
                    finalization_audit=False, resume_checkpoint=False):
    ck_name = f"threshold_{task_name}_{planner_name}_s{seed}_d{d_select_size}.json"
    ck_path = CHECKPOINT_DIR / ck_name
    state_path = ck_path.with_suffix(".state.json")

    if ck_path.exists():
        if resume_checkpoint:
            cached = json.loads(ck_path.read_text())
            if cached.get("finalization") is None:
                raise RuntimeError(f"Completed episode lacks finalization evidence: {ck_path}")
        elif not allow_cached_episode:
            raise FileExistsError(f"Cold start forbids completed-result reuse: {ck_path}")
        print(f"    [{ck_name}] cached, skipping", flush=True)
        return cached if resume_checkpoint else json.loads(ck_path.read_text())
    if state_path.exists() and not resume_checkpoint:
        raise FileExistsError(f"Cold start forbids checkpoint restoration: {state_path}")
    if state_path.exists():
        print(f"    [{ck_name}] RESTORE checkpoint: {state_path}", flush=True)

    rng = np.random.default_rng(protocol.raw["seeds"]["d_select_slice"] + seed)
    d_select_slice = list(rng.choice(d_select_ids, size=d_select_size,
                                     replace=False))

    original_slice = protocol.raw["shortlist"]["slice_size"]
    original_selection = protocol.raw["budget"]["common_selection_allowance"]
    original_total = protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"]

    k = protocol.raw["shortlist"]["k"]
    new_selection = k * d_select_size
    protocol.raw["shortlist"]["slice_size"] = d_select_size
    protocol.raw["budget"]["common_selection_allowance"] = new_selection
    protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = (
        protocol.raw["budget"]["adaptive_budget_B"] + new_selection
    )

    try:
        print(f"    [{ck_name}] starting...", flush=True)
        if planner_name == "static":
            # Static means no adaptation, no selection, and terminal exactly P0.
            result = {
                "final_prompt_hash": PROMPTS["p0"].hash,
                "adaptive_spent": 0, "selection_spent": 0,
                "burn_in_spent": 0, "log": [], "refit_diagnostics": [],
            }
            runner = None
        else:
            runner_class = InstrumentedEpisodeRunner if finalization_audit else EpisodeRunner
            runner = runner_class(
                episode_id=ck_name.replace(".json", ""),
                protocol=protocol,
                actions=make_threshold_actions(probe_cost_ratio),
                registry=REGISTRY,
                model_adapter=adapter,
                example_difficulties=np.zeros(len(d_search_ids)),
                d_search_ids=d_search_ids,
                d_select_slice_ids=d_select_slice,
                seed=seed,
                checkpoint_path=state_path,
            )

        if planner_name == "static":
            pass
        elif planner_name == "greedy":
            result = runner.run(GreedyPolicy(), "greedy")
        elif planner_name == "no_probe":
            result = runner.run(
                NoProbePolicy(["edit_F", "edit_R", "edit_V"]), "greedy")
        elif planner_name == "myopic":
            result = runner.run(None, "myopic")
        elif planner_name == "uncertainty":
            # Repaired: scores both probes and edits, cost-normalized
            result = runner.run(
                UncertaintyPolicy(ig_fn,
                                  score_both_roles=True,
                                  cost_normalize=True),
                "greedy",
            )
        elif planner_name == "tvoi":
            result = runner.run(None, "lookahead")
        else:
            raise ValueError(planner_name)

        record = {
            "episode_id": ck_name.replace(".json", ""),
            "task": task_name,
            "seed": seed,
            "planner": planner_name,
            "requested_planner_name": planner_name,
            "resolved_planner_name": "horizon2" if planner_name == "tvoi" else planner_name,
            "objective_version": (
                "canonical-h2-v1" if planner_name == "tvoi"
                else "canonical-myopic-v1" if planner_name == "myopic"
                else "not-applicable"
            ),
            "d_select_size": d_select_size,
            "probe_cost_ratio": probe_cost_ratio,
            "cold_start": not allow_cached_episode and not resume_checkpoint,
            "resumed_from_checkpoint": resume_checkpoint and state_path.exists(),
            "declared_p0_hash": PROMPTS["p0"].hash,
            "initial_active_prompt": PROMPTS["p0"].hash,
            "burn_in_prompt_hashes": [] if planner_name == "static" else [PROMPTS["p0"].hash, PROMPTS["p_F"].hash],
            "candidate_prompt_hashes": sorted(REGISTRY.prompts),
            "static_semantics": "forced_p0" if planner_name == "static" else None,
            "final_prompt": result["final_prompt_hash"],
            "adaptive_spent": result["adaptive_spent"],
            "selection_spent": result["selection_spent"],
            "burn_in_spent": result["burn_in_spent"],
            "n_steps": len(result["log"]),
            "log": result["log"],
            "finalization": result.get("finalization"),
            "observations": [
                {
                    "episode_id": o.episode_id,
                    "action_id": o.action_id,
                    "prompt_hash": o.prompt_hash,
                    "example_id": o.example_id,
                    "score": {
                        "correctness": o.score.correctness,
                        "format_compliance": o.score.format_compliance,
                        "raw": o.score.raw[:200],
                        "parse_status": o.score.parse_status,
                    },
                    "stratum": o.stratum,
                }
                for o in (runner.store.rows if runner is not None else [])
            ],
        }
        if planner_name == "static":
            if record["final_prompt"] != PROMPTS["p0"].hash or record["n_steps"] != 0:
                raise RuntimeError("Static baseline violation: terminal must be P0 with no adaptive actions")
        ck_path.write_text(json.dumps(record, indent=2))
        state_path.unlink(missing_ok=True)
        print(
            f"    [{ck_name}] done: final={result['final_prompt_hash'][:8]}, "
            f"steps={len(result['log'])}, "
            f"adaptive={result['adaptive_spent']}, "
            f"selection={result['selection_spent']}",
            flush=True,
        )
        return record
    finally:
        protocol.raw["shortlist"]["slice_size"] = original_slice
        protocol.raw["budget"]["common_selection_allowance"] = original_selection
        protocol.raw["budget"]["total_target_evaluation_ceiling_per_policy"] = original_total


def evaluate_prompts_on_test(adapter, unique_prompts, d_test_ids,
                             previous=None, results_dir=None):
    """Evaluate terminal prompts, atomically resuming prior per-prompt results."""
    prompt_eval = dict(previous or {})
    checkpoint = results_dir / "terminal_evaluations.partial.json" if results_dir else None
    for i, h in enumerate(sorted(unique_prompts)):
        if h in prompt_eval:
            print(f"      [{i+1}/{len(unique_prompts)}] terminal cached {h[:8]}...", flush=True)
            continue
        print(f"      [{i+1}/{len(unique_prompts)}] eval prompt {h[:8]}...",
              flush=True)
        scores = adapter(h, d_test_ids)
        per_item = [
            {
                "example_id": eid,
                "correctness": s.correctness,
                "format_compliance": s.format_compliance,
                "parse_status": s.parse_status,
                "raw": s.raw[:200],
            }
            for eid, s in zip(d_test_ids, scores)
        ]
        prompt_eval[h] = {
            "accuracy": float(np.mean([s.correctness for s in scores])),
            "n_items": len(scores),
            "per_item": per_item,
        }
        if checkpoint:
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps(prompt_eval, indent=2), encoding="utf-8")
            tmp.replace(checkpoint)
    return prompt_eval


def compute_tuc_rows(task_name, episodes, prompt_acc):
    from collections import defaultdict
    grouped = defaultdict(dict)
    for e in episodes:
        key = (e["seed"], e["d_select_size"])
        grouped[key][e["planner"]] = e["final_prompt"]

    rows = []
    for (seed, dsz), planner_prompts in grouped.items():
        if "greedy" not in planner_prompts:
            continue
        base = planner_prompts["greedy"]
        base_acc = prompt_acc[base]

        for planner, h in planner_prompts.items():
            acc = prompt_acc[h]
            changed = (h != base)
            improved = acc > base_acc + 1e-9
            worsened = acc < base_acc - 1e-9
            rows.append({
                "task": task_name,
                "seed": seed,
                "d_select_size": dsz,
                "planner": planner,
                "final_prompt": h,
                "accuracy": acc,
                "baseline_acc": base_acc,
                "changed": changed,
                "improved": improved,
                "worsened": worsened,
                "tuc_positive": 1.0 if (changed and improved) else 0.0,
                "tuc_signed": (1.0 if (changed and improved)
                               else -1.0 if (changed and worsened)
                               else 0.0),
            })
    return rows


def purge_uncertainty_checkpoints():
    """Delete all stale uncertainty checkpoints (post-repair rerun)."""
    n = 0
    for pat in ("threshold_*_uncertainty_*.json",
                "threshold_*_uncertainty_*.state.json"):
        for path in CHECKPOINT_DIR.glob(pat):
            path.unlink()
            n += 1
    print(f"  Purged {n} uncertainty checkpoint/state files.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="1 task × 1 seed × 1 size × 2 planners (2 episodes)")
    parser.add_argument("--expand-gsm8k", action="store_true",
                        help="GSM8K-only, 10 seeds (50 episodes)")
    parser.add_argument("--force-rerun-uncertainty", action="store_true",
                        help="Delete all stale uncertainty checkpoints "
                             "before running (required after Phase 0 repair)")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_CFG))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--planners", nargs="+",
                        choices=["static", "greedy", "no_probe", "myopic", "uncertainty", "tvoi", "horizon2"])
    parser.add_argument("--d-select-size", type=int)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--model", default=TARGET_MODEL)
    parser.add_argument("--probe-cost-ratio", type=float, default=1.0)
    parser.add_argument("--cold-start", action="store_true")
    parser.add_argument("--resume-failed", action="store_true",
                        help="Resume only incomplete/failed cells; never reuse completed episodes")
    parser.add_argument("--resume-checkpoint", action="store_true",
                        help="Resume completed and in-progress audit episodes, selection, and terminal evaluations")
    parser.add_argument("--cache-path", type=Path,
                        help="Response cache; defaults to <results-dir>/api_cache.json")
    parser.add_argument("--progress-every", type=int, default=1,
                        help="Print a progress line every N completed requests (default: every request)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--disable-reasoning", action="store_true")
    parser.add_argument("--finalization-audit", action="store_true",
                        help="Retain posterior rankings, shortlist and selection scores")
    args = parser.parse_args()
    if args.resume_checkpoint and args.cold_start:
        parser.error("--resume-checkpoint and --cold-start are mutually exclusive")
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    global RESULTS_DIR, CHECKPOINT_DIR
    if args.results_dir is not None:
        RESULTS_DIR = args.results_dir
        CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # --- mode selection ---------------------------------------------------
    if args.tasks or args.seeds or args.planners or args.d_select_size:
        task_names = args.tasks or ["gsm8k"]
        seeds = args.seeds or [11]
        planners = args.planners or ["horizon2"]
        planners = ["tvoi" if name == "horizon2" else name for name in planners]
        d_sizes = [args.d_select_size or 20]
        print(f"CUSTOM MODE: tasks={task_names}, seeds={seeds}, planners={planners}, d_sizes={d_sizes}")
    elif args.smoke:
        seeds = [11]
        task_names = ["gsm8k"]
        planners = ["greedy", "tvoi", "uncertainty"]
        d_sizes = [20]
        print("SMOKE MODE: 1 task × 1 seed × 1 size × 3 planners = 3 episodes")
    elif args.expand_gsm8k:
        seeds = [11, 23, 37, 41, 53, 67, 79, 97, 113, 131]
        task_names = ["gsm8k"]
        planners = ["greedy", "no_probe", "myopic", "uncertainty", "tvoi"]
        d_sizes = [20]
        print(f"EXPAND MODE: GSM8K only, {len(seeds)} seeds × "
              f"{len(planners)} planners = {len(seeds) * len(planners)} episodes")
    else:
        parser.error(
            "Specify --tasks, --seeds, --planners, and --d-select-size; "
            "the release has no implicit multi-task run."
        )

    # --- optional purge before Phase 0 repair rerun -----------------------
    if args.force_rerun_uncertainty:
        print("\n[Phase 0 repair] Purging stale uncertainty checkpoints...")
        purge_uncertainty_checkpoints()

    # --- shared initialization --------------------------------------------
    t0 = time.time()
    monotonic_start = time.monotonic()
    protocol = Protocol.load("protocol.yaml")
    protocol.raw["belief_model"]["allowed_interactions"] = ["F:R"]
    protocol.raw["budget"]["adaptive_budget_B"] = 400
    protocol.raw["budget"]["search_allowance"] = 320

    # Repaired action-conditional IG, shared across episodes
    ig_fn = make_action_conditional_ig(REGISTRY)

    api_key = get_openrouter_api_key(args.model)
    result_rows = []
    tuc_rows = []
    terminal_evaluations = {}
    episode_records = []
    failed_episodes = []
    baseline_check = {}
    if args.resume_failed or args.resume_checkpoint:
        previous_path = RESULTS_DIR / "threshold_results.json"
        if previous_path.exists():
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
            episode_records = [
                row for row in previous.get("episodes", [])
                if row.get("status") == "completed"
            ]
        partial_path = RESULTS_DIR / "episode_records.partial.json"
        if args.resume_checkpoint and partial_path.exists():
            partial = json.loads(partial_path.read_text(encoding="utf-8"))
            completed = {(row["task"], row["seed"], row["d_select_size"], row["requested_planner_name"]): row
                         for row in episode_records}
            completed.update({(row["task"], row["seed"], row["d_select_size"], row["requested_planner_name"]): row
                              for row in partial if row.get("status") == "completed"})
            episode_records = list(completed.values())
        if previous_path.exists():
            terminal_evaluations.update(previous.get("terminal_evaluations", {}))
    if args.resume_checkpoint:
        terminal_path = RESULTS_DIR / "terminal_evaluations.partial.json"
        if terminal_path.exists():
            terminal_evaluations.update(json.loads(terminal_path.read_text(encoding="utf-8")))
    planned_cells = [
        (task, seed, d_size, requested, "horizon2" if requested == "tvoi" else requested)
        for task in task_names for seed in seeds for d_size in d_sizes
        for requested in planners
    ]

    for task_name in task_names:
        print(f"\n{'='*60}\nTASK: {task_name.upper()}\n{'='*60}", flush=True)
        task_cfg = TASK_CFG[task_name]
        records = task_cfg["loader"]()
        splits = build_splits(records, task=task_name, seed=11)

        question_lookup = {r["id"]: r["question"] for r in records}
        gold_lookup = (
            {r["id"]: {"scorer_per_example": True, **r} for r in records}
            if task_name == "ifbench" else {r["id"]: r["answer"] for r in records}
        )
        active_scorer = make_ifbench_scorer if task_name == "ifbench" else task_cfg["scorer"]

        d_dev_ids = [r["id"] for r in splits["D_select"]]
        d_search_ids = [r["id"] for r in splits["D_search"]]
        d_select_ids = [r["id"] for r in splits["D_select"]]
        d_test_ids = [r["id"] for r in splits["D_test"]]

        adapter = make_scored_adapter(
            api_key=api_key, model=args.model,
            prompt_registry={p.hash: p.text for p in PROMPTS.values()},
            gold_lookup=gold_lookup, question_lookup=question_lookup,
            scorer_fn=active_scorer,
            max_tokens=256, max_workers=args.workers,
            disable_reasoning=args.disable_reasoning,
            cache_path=str(args.cache_path or (RESULTS_DIR / "api_cache.json")),
            request_monitor=make_request_monitor(task_name),
            progress_callback=make_threshold_monitor(task_name, every=args.progress_every, started_at=monotonic_start),
        )

        print(f"  [{task_name}] Model compatibility preflight...", flush=True)
        preflight = adapter(PROMPTS["p0"].hash, d_dev_ids[:1])
        if len(preflight) != 1 or preflight[0].parse_status != "ok":
            raise RuntimeError(f"Model compatibility preflight failed for {args.model}")
        print(f"  [{task_name}] Baseline check on D_dev...", flush=True)
        baseline = baseline_classify(adapter, d_dev_ids)
        baseline_check[task_name] = baseline
        print(f"  [{task_name}] P0={baseline['P0_acc']:.3f}, "
              f"fmt={baseline['format_compliance']:.3f}, "
              f"status={baseline['status']}", flush=True)

        task_episodes = [
            row for row in episode_records
            if row.get("task") == task_name and row.get("status") == "completed"
        ]
        n_total = len(seeds) * len(d_sizes) * len(planners)
        n_done = 0
        for seed in seeds:
            for dsz in d_sizes:
                for planner_name in planners:
                    n_done += 1
                    resolved = "horizon2" if planner_name == "tvoi" else planner_name
                    cell = {
                        "task": task_name, "seed": seed, "d_select_size": dsz,
                        "requested_planner": planner_name,
                        "resolved_planner": resolved,
                    }
                    print("CELL_PLANNED", cell, flush=True)
                    if (args.resume_failed or args.resume_checkpoint) and any(
                        row.get("task") == task_name and row.get("seed") == seed
                        and row.get("d_select_size") == dsz
                        and row.get("requested_planner_name") == planner_name
                        for row in episode_records
                    ):
                        print("CELL_ALREADY_COMPLETED", cell, flush=True)
                        continue
                    print("CELL_STARTED", cell, flush=True)
                    print("PLANNER_RESOLVED", resolved, flush=True)
                    try:
                        ep = run_one_episode(
                            task_name, task_cfg, seed, planner_name, dsz,
                            protocol, adapter, d_search_ids, d_select_ids,
                            ig_fn, probe_cost_ratio=args.probe_cost_ratio,
                            allow_cached_episode=not args.cold_start or args.resume_failed or args.resume_checkpoint,
                            finalization_audit=args.finalization_audit,
                            resume_checkpoint=args.resume_checkpoint,
                        )
                        ep["status"] = "completed"
                        print("EPISODE_RETURNED", {
                            "status": ep["status"], "n_steps": ep.get("n_steps"),
                            "final_prompt": ep.get("final_prompt"),
                        }, flush=True)
                    except Exception as e:
                        ep = {
                            **cell, "status": "failed",
                            "failure_type": type(e).__name__,
                            "failure_reason": str(e),
                            "objective_version": "canonical-h2-v1" if resolved == "horizon2" else "not-applicable",
                        }
                        failed_episodes.append(ep)
                        traceback.print_exc()
                    episode_records.append(ep)
                    print("RESULT_APPENDED", {"recorded": len(episode_records)}, flush=True)
                    (RESULTS_DIR / "episode_records.partial.json").write_text(
                        json.dumps(episode_records), encoding="utf-8",
                    )
                    if ep["status"] == "completed":
                        task_episodes.append(ep)
                        print("CELL_COMPLETED", cell, flush=True)

        unique_prompts = set(e["final_prompt"] for e in task_episodes)
        missing_evaluations = sorted(unique_prompts - set(terminal_evaluations))
        if args.resume_checkpoint and not missing_evaluations:
            print(f"\n  [{task_name}] Restored {len(unique_prompts)} terminal evaluations; "
                  "no additional evaluation required", flush=True)
        print(f"\n  [{task_name}] Evaluating {len(unique_prompts)} unique "
              f"final prompts on D_test...", flush=True)
        prompt_eval = evaluate_prompts_on_test(
            adapter, unique_prompts, d_test_ids,
            previous=terminal_evaluations if args.resume_checkpoint else None,
            results_dir=RESULTS_DIR,
        )
        terminal_evaluations.update(prompt_eval)
        prompt_acc = {h: v["accuracy"] for h, v in prompt_eval.items()}
        for episode in task_episodes:
            prompt_hash = episode["final_prompt"]
            if prompt_hash not in prompt_acc:
                raise RuntimeError(f"Missing terminal evaluation for {episode['episode_id']}")
            result_rows.append({
                "task": task_name, "seed": episode["seed"],
                "planner": episode["planner"],
                "requested_planner_name": episode.get("requested_planner_name", episode["planner"]),
                "resolved_planner_name": episode.get("resolved_planner_name", episode["planner"]),
                "objective_version": episode.get("objective_version"),
                "d_select_size": episode["d_select_size"],
                "final_prompt": prompt_hash,
                "Acc": prompt_acc[prompt_hash],
                "terminal_utility": prompt_acc[prompt_hash],
                "n_steps": episode.get("n_steps", len(episode.get("log", []))),
                "adaptive_spent": episode.get("adaptive_spent"),
                "selection_spent": episode.get("selection_spent"),
                "status": episode.get("status", "completed"),
            })
        tuc_rows.extend(compute_tuc_rows(task_name, task_episodes, prompt_acc))

    out = {
        "baseline_check": baseline_check,
        "results": result_rows,
        "tuc_rows": tuc_rows,
        "episodes": episode_records,
        "terminal_evaluations": terminal_evaluations,
        "execution": {
            "planned_cells": len(planned_cells),
            "recorded_cells": len(episode_records),
            "completed_cells": len(episode_records) - len(failed_episodes),
            "failed_cells": len(failed_episodes),
        },
        "meta": {
            "target_model": args.model,
            "probe_cost_ratio": args.probe_cost_ratio,
            "cold_start": args.cold_start,
            "workers": args.workers,
            "smoke": args.smoke,
            "finalization_audit": args.finalization_audit,
            "seeds": seeds,
            "d_select_sizes": d_sizes,
            "planners": planners,
            "requested_planner_names": args.planners or planners,
            "resolved_planner_names": ["horizon2" if name == "tvoi" else name for name in planners],
            "objective_versions": {
                "myopic": "canonical-myopic-v1", "tvoi": "canonical-h2-v1",
                "horizon2": "canonical-h2-v1",
            },
            "uncertainty_repaired": True,
            "total_runtime_sec": time.time() - t0,
            "note": ("Phase 0 repair applied: ig_fn action-conditional, "
                     "UncertaintyPolicy scores both roles and cost-normalizes."),
        },
    }
    completed_count = len(episode_records) - len(failed_episodes)
    if len(result_rows) != completed_count:
        raise RuntimeError(
            f"Terminal-evaluation aggregation failure before write: completed={completed_count}, results={len(result_rows)}"
        )
    if any(row.get("terminal_utility") is None for row in result_rows):
        raise RuntimeError("Terminal utility missing before write")
    if args.smoke:
        out_path = RESULTS_DIR / "threshold_smoke.json"
    elif args.expand_gsm8k:
        out_path = RESULTS_DIR / "threshold_expanded_gsm8k.json"
    else:
        out_path = RESULTS_DIR / "threshold_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWROTE {out_path}")
    print(f"   Total runtime: {time.time() - t0:.1f}s")
    if failed_episodes or len(episode_records) != len(planned_cells):
        raise RuntimeError(
            f"Incomplete execution: planned={len(planned_cells)}, "
            f"recorded={len(episode_records)}, failed={failed_episodes}"
        )
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    if len(saved.get("results", [])) != completed_count:
        raise RuntimeError("Terminal result persistence failed")


if __name__ == "__main__":
    main()