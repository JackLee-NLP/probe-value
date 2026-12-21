"""Phase C: stratified, real-payload API isolation with explicit paid opt-in."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Callable

from .common import (
    UNVERIFIABLE, canonical_hash, canonical_json, load_json, utc_now, write_csv, write_json,
)
from .replay import FixedObservationAdapter

DEFAULT_MODEL = "openai/gpt-4o-mini"
METADATA_FIELDS = (
    "requested_model", "returned_model", "requested_provider", "actual_provider",
    "response_id", "created_at", "system_fingerprint", "finish_reason", "usage",
    "retry_count", "fallback_used", "cache_status", "latency_seconds",
)


def _cache_key(model: str, system_prompt: str, user_message: str) -> str:
    import hashlib
    return hashlib.sha256(f"{model}||{system_prompt}||{user_message}".encode()).hexdigest()


def _first_divergent_observation(old_dir: Path, new_dir: Path) -> dict[str, Any] | None:
    from .common import load_cells
    old, _ = load_cells(old_dir)
    new, _ = load_cells(new_dir)
    candidates = []
    for key in sorted(set(old) & set(new)):
        old_record, new_record = old[key]["data"], new[key]["data"]
        if old_record.get("final_prompt") == new_record.get("final_prompt"):
            continue
        old_obs, new_obs = old_record.get("observations", []), new_record.get("observations", [])
        for index, (left, right) in enumerate(zip(old_obs, new_obs)):
            if left.get("prompt_hash") != right.get("prompt_hash") or left.get("example_id") != right.get("example_id"):
                continue
            if left.get("score", {}).get("raw") != right.get("score", {}).get("raw"):
                candidates.append((0 if key[3] == "greedy" and key[1] == 67 else 1, key, index, left))
    if not candidates:
        return None
    _, key, index, observation = sorted(candidates, key=lambda row: (row[0], row[1], row[2]))[0]
    return {"cell": key, "observation_index": index, **observation}


def build_request_manifest(old_dir: Path, new_dir: Path, cache_path: Path,
                           dataset_path: Path, model: str = DEFAULT_MODEL,
                           seed: int = 67, max_tokens: int = 256,
                           provider: str | None = None, allow_fallbacks: bool = False,
                           profile: str = "full", boundary_path: Path | None = None) -> list[dict[str, Any]]:
    """Reconstruct frozen requests; historical payload identity remains unverified."""
    from adapters.data_loader import load_gsm8k
    from scripts.run_threshold_check import PROMPTS

    records = load_gsm8k(dataset_path)
    questions = {record["id"]: record["question"] for record in records}
    answers = {record["id"]: record["answer"] for record in records}
    prompts = {prompt.hash: prompt.text for prompt in PROMPTS.values()}
    cache = load_json(cache_path) if cache_path.exists() else {}
    repetitions = {"sanity": 20, "real_mismatch": 30, "boundary": 50} if profile == "full" else {"sanity": 10, "real_mismatch": 30, "boundary": 30}
    specs: list[tuple[str, str, str, str, str]] = []
    divergent = _first_divergent_observation(old_dir, new_dir)
    if divergent:
        specs.append(("real_mismatch", divergent["prompt_hash"], divergent["example_id"], "first raw divergence in a terminal-mismatch cell"))
    # Add two distinct greedy evaluation requests, including the competing prompts.
    greedy_path = new_dir / "threshold_gsm8k_greedy_s67_d20.json"
    if greedy_path.exists():
        greedy = load_json(greedy_path)
        for observation in greedy.get("observations", []):
            if observation.get("action_id") == "edit_V" and len([s for s in specs if s[0] == "real_mismatch"]) < 2:
                candidate = ("real_mismatch", observation["prompt_hash"], observation["example_id"], "seed-67 greedy edit evaluation")
                if not any(s[1] == candidate[1] and s[2] == candidate[2] for s in specs):
                    specs.append(candidate)
    # A boundary/tie case must be supplied explicitly after Phase A identifies
    # a near-tied action. Do not mislabel an arbitrary cached request as one.
    if boundary_path is not None and boundary_path.exists():
        boundary = load_json(boundary_path)
        specs.append(("boundary", boundary["prompt_hash"], boundary["example_id"], "explicitly reviewed near-tie/boundary request"))
    specs.append(("sanity", next(iter(prompts)), "2+3*4", "simple arithmetic sanity check only"))

    manifest = []
    for index, (kind, prompt_hash, example_id, rationale) in enumerate(specs):
        system_prompt = prompts.get(prompt_hash)
        user_message = questions.get(example_id, example_id)
        if system_prompt is None:
            continue
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
            "max_tokens": max_tokens, "temperature": 0.0, "seed": seed,
        }
        if provider:
            payload["provider"] = {"order": [provider], "allow_fallbacks": allow_fallbacks}
        request_id = f"request_{index:02d}_{kind}"
        cache_key = _cache_key(model, system_prompt, user_message)
        manifest.append({
            "request_id": request_id, "request_type": kind, "rationale": rationale,
            "prompt_hash": prompt_hash, "example_id": example_id, "gold": answers.get(example_id),
            "repetitions": repetitions[kind], "batch_size": 25,
            "canonical_request_hash": canonical_hash(payload), "payload": payload,
            "historical_payload_identity": UNVERIFIABLE,
            "historical_cache_key": cache_key, "historical_cached_response": cache.get(cache_key),
            "provider_controlled": bool(provider), "fallback_allowed": allow_fallbacks,
        })
    return manifest


def manifest_csv_rows(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**{key: value for key, value in request.items() if key not in {"payload", "historical_cached_response"}},
             "payload_json": canonical_json(request["payload"])} for request in manifest]


def clopper_pearson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval; descriptive repeated calls are not independent cells."""
    from scipy.stats import beta
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return lower, upper


def _semantic_value(raw: str, gold: str | None) -> str:
    from adapters.api_model_patch import score_gsm8k
    if gold is None:
        return raw.strip()
    correctness, format_ok, status = score_gsm8k(raw, gold)
    return canonical_json({"correctness": correctness, "format_compliance": format_ok, "parse_status": status})


def _score_relevant(request: dict[str, Any], raw: str, baseline_raw: str) -> bool:
    """Normalized task-score change; not an observed planner decision change."""
    return _semantic_value(raw, request.get("gold")) != _semantic_value(baseline_raw, request.get("gold"))


def execute_manifest(manifest: list[dict[str, Any]], out_dir: Path, api_key: str,
                     batch_interval_seconds: float = 180.0, timeout: float = 60.0,
                     max_retries: int = 0, sleep_fn: Callable[[float], None] = time.sleep,
                     post_fn: Callable[..., Any] | None = None) -> list[dict[str, Any]]:
    """Execute frozen requests sequentially; no application response cache."""
    import requests
    post = post_fn or requests.post
    rows: list[dict[str, Any]] = []
    for request in manifest:
        # Compare repetitions with the first newly observed response. Historical
        # cache text may be truncated and is not a canonical baseline payload.
        baseline_raw = None
        for repetition in range(request["repetitions"]):
            batch, within_batch = divmod(repetition, request["batch_size"])
            if within_batch == 0 and repetition > 0:
                sleep_fn(batch_interval_seconds)
            started = time.monotonic()
            error = ""
            response_json: dict[str, Any] = {}
            retry_count = 0
            for attempt in range(max_retries + 1):
                retry_count = attempt
                try:
                    response = post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json=request["payload"], timeout=timeout,
                    )
                    response.raise_for_status()
                    response_json = response.json()
                    if "error" in response_json:
                        raise RuntimeError(str(response_json["error"]))
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt < max_retries:
                        sleep_fn(2**attempt)
            latency = time.monotonic() - started
            choice = (response_json.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            raw = message.get("content") or message.get("reasoning_content") or message.get("reasoning") or ""
            if error:
                # Transport/API failures are not model outputs and must not be
                # counted as raw or semantic variation. Retain a complete error
                # record so n_calls and n_errors remain auditable.
                rows.append({
                    "request_id": request["request_id"], "request_type": request["request_type"],
                    "canonical_request_hash": request["canonical_request_hash"],
                    "repetition": repetition, "batch": batch, "timestamp_utc": utc_now(),
                    "requested_model": request["payload"]["model"], "returned_model": response_json.get("model", UNVERIFIABLE),
                    "requested_provider": (request["payload"].get("provider") or {}).get("order", UNVERIFIABLE),
                    "actual_provider": UNVERIFIABLE, "response_id": response_json.get("id", UNVERIFIABLE),
                    "created_at": response_json.get("created", UNVERIFIABLE), "system_fingerprint": UNVERIFIABLE,
                    "finish_reason": UNVERIFIABLE, "usage": canonical_json(response_json.get("usage", UNVERIFIABLE)),
                    "retry_count": retry_count, "fallback_used": UNVERIFIABLE,
                    "cache_status": "application_cache_disabled; server_cache_unverifiable", "latency_seconds": latency,
                    "raw_response": "", "raw_sha256": None, "semantic_value": None,
                    "raw_differs_from_baseline": False, "semantic_differs_from_baseline": False,
                    "score_relevant_differs_from_baseline": False,
                    "action_ranking_differs_from_baseline": None,
                    "terminal_relevant_differs_from_baseline": None, "error": error,
                })
                write_json(out_dir / "api_isolation_responses.json", rows)
                continue
            provider = response_json.get("provider") or response_json.get("provider_name")
            if baseline_raw is None:
                baseline_raw = raw
            semantic = _semantic_value(raw, request.get("gold"))
            baseline_semantic = _semantic_value(baseline_raw, request.get("gold"))
            rows.append({
                "request_id": request["request_id"], "request_type": request["request_type"],
                "canonical_request_hash": request["canonical_request_hash"],
                "repetition": repetition, "batch": batch, "timestamp_utc": utc_now(),
                "requested_model": request["payload"]["model"], "returned_model": response_json.get("model", UNVERIFIABLE),
                "requested_provider": (request["payload"].get("provider") or {}).get("order", UNVERIFIABLE),
                "actual_provider": provider or UNVERIFIABLE,
                "response_id": response_json.get("id", UNVERIFIABLE), "created_at": response_json.get("created", UNVERIFIABLE),
                "system_fingerprint": response_json.get("system_fingerprint", choice.get("system_fingerprint", UNVERIFIABLE)),
                "finish_reason": choice.get("finish_reason", UNVERIFIABLE), "usage": canonical_json(response_json.get("usage", UNVERIFIABLE)),
                "retry_count": retry_count, "fallback_used": UNVERIFIABLE,
                "cache_status": "application_cache_disabled; server_cache_unverifiable", "latency_seconds": latency,
                "raw_response": raw, "raw_sha256": canonical_hash(raw), "semantic_value": semantic,
                "raw_differs_from_baseline": raw != baseline_raw,
                "semantic_differs_from_baseline": semantic != baseline_semantic,
                "score_relevant_differs_from_baseline": _score_relevant(request, raw, baseline_raw),
                "action_ranking_differs_from_baseline": None,
                "terminal_relevant_differs_from_baseline": None,
                "error": error,
            })
            write_json(out_dir / "api_isolation_responses.json", rows)
    return rows


def summarize_isolation(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for request_id in sorted({row["request_id"] for row in rows}):
        group = [row for row in rows if row["request_id"] == request_id]
        valid = [row for row in group if not row["error"]]
        summary: dict[str, Any] = {"request_id": request_id, "n_calls": len(group), "n_successful": len(valid), "n_errors": len(group) - len(valid)}
        for level, field in (("raw", "raw_differs_from_baseline"), ("semantic", "semantic_differs_from_baseline"), ("score_relevant", "score_relevant_differs_from_baseline")):
            count = sum(bool(row.get(field, False)) for row in valid)
            lower, upper = clopper_pearson(count, len(valid)) if valid else (math.nan, math.nan)
            summary[f"{level}_variation_count"] = count
            summary[f"{level}_variation_rate"] = count / len(valid) if valid else math.nan
            summary[f"{level}_ci95_lower"] = lower
            summary[f"{level}_ci95_upper"] = upper
        summary["action_ranking_variation"] = "unmeasured"
        summary["terminal_relevant_variation"] = "unmeasured"
        summary["unique_raw_outputs"] = len({row["raw_sha256"] for row in valid})
        summary["unique_semantic_outputs"] = len({row["semantic_value"] for row in valid})
        summary["actual_providers"] = sorted({str(row["actual_provider"]) for row in valid})
        summary["system_fingerprints"] = sorted({str(row["system_fingerprint"]) for row in valid})
        summaries.append(summary)
    return summaries


def write_isolation_report(out_dir: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = summarize_isolation(rows)
    write_csv(out_dir / "api_isolation_trials.csv", rows)
    write_json(out_dir / "api_isolation_summary.json", summaries)
    lines = [
        "# Phase C API Isolation", "",
        "Repeated calls are descriptive and may be dependent. Zero observed variation gives an upper bound, not proof of determinism.", "",
        "| Request | Successful | Raw variation | Semantic variation | Score-relevant variation | 95% exact interval (score) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['request_id']} | {summary['n_successful']} | {summary['raw_variation_count']} | "
            f"{summary['semantic_variation_count']} | {summary['score_relevant_variation_count']} | "
            f"[{summary['score_relevant_ci95_lower']:.4g}, {summary['score_relevant_ci95_upper']:.4g}] |"
        )
    lines.extend(["", "Score-relevant variation means a changed normalized task score. Action-ranking and terminal-relevant variation are unmeasured in Phase C."])
    (out_dir / "api_isolation_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("results/threshold_check_archive_20261116_165842/checkpoints"))
    parser.add_argument("--new", type=Path, default=Path("results/threshold_check/checkpoints"))
    parser.add_argument("--cache", type=Path, default=Path("results/threshold_check/api_cache.json"))
    parser.add_argument("--dataset", type=Path, default=Path("data/gsm8k_test.json"))
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_c"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", help="Pin one OpenRouter provider; omit only if route control is impossible")
    parser.add_argument("--allow-fallbacks", action="store_true")
    parser.add_argument("--profile", choices=("full", "budget"), default="full")
    parser.add_argument("--boundary-request", type=Path, help="JSON with prompt_hash/example_id for a reviewed near-tie request")
    parser.add_argument("--execute", action="store_true", help="Authorize paid API calls; without this flag only the manifest is written")
    parser.add_argument("--batch-interval-seconds", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=0)
    args = parser.parse_args()
    manifest = build_request_manifest(args.old, args.new, args.cache, args.dataset, args.model,
                                      provider=args.provider, allow_fallbacks=args.allow_fallbacks, profile=args.profile,
                                      boundary_path=args.boundary_request)
    write_csv(args.out / "request_payload_manifest.csv", manifest_csv_rows(manifest))
    write_json(args.out / "request_payload_manifest.json", manifest)
    print(f"Frozen {len(manifest)} requests / {sum(r['repetitions'] for r in manifest)} calls; output={args.out}")
    if not args.execute:
        print("Dry run only. Re-run with --execute to authorize API spend.")
        return
    if not args.provider:
        raise SystemExit("Refusing paid execution without --provider; an unpinned route cannot support model-level attribution.")
    from adapters.api_model import get_openrouter_api_key
    rows = execute_manifest(manifest, args.out, get_openrouter_api_key(args.model),
                            batch_interval_seconds=args.batch_interval_seconds, max_retries=args.max_retries)
    write_isolation_report(args.out, rows)


if __name__ == "__main__":
    main()
