"""Sequential, cache-free OpenRouter adapter with complete audit records."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from probe_then_edit import Score

from .common import canonical_hash, canonical_json, load_json, utc_now, write_json


class RecordingOpenRouterAdapter:
    """One request at a time, no response cache, no hidden fallback retries."""

    def __init__(self, api_key: str, model: str, prompt_registry: dict[str, str],
                 gold_lookup: dict[str, str], question_lookup: dict[str, str],
                 scorer_fn: Callable[[str, str], tuple[int, int, str]],
                 output_path: Path, provider: str, max_tokens: int = 256,
                 seed: int = 67, timeout: float = 60.0,
                 post_fn: Callable[..., Any] | None = None,
                 progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
                 resume: bool = False):
        import requests
        self.api_key = api_key
        self.model = model
        self.prompt_registry = prompt_registry
        self.gold_lookup = gold_lookup
        self.question_lookup = question_lookup
        self.scorer_fn = scorer_fn
        self.output_path = output_path
        self.provider = provider
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout = timeout
        self.post = post_fn or requests.post
        self.progress_callback = progress_callback
        self.records: list[dict[str, Any]] = (
            load_json(output_path) if resume and output_path.exists() else []
        )
        self._resume_by_key = {
            (record["prompt_hash"], record["example_id"]): record
            for record in self.records if not record.get("error")
        }

    def __call__(self, prompt_hash: str, example_ids: list[str]) -> list[Score]:
        # Deliberately sequential: concurrent completion order cannot perturb
        # request order or tie-breaking inputs in this reproducibility audit.
        return [self._one(prompt_hash, example_id) for example_id in example_ids]

    def _one(self, prompt_hash: str, example_id: str) -> Score:
        system_prompt = self.prompt_registry[prompt_hash]
        question = self.question_lookup[example_id]
        gold = self.gold_lookup[example_id]
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
            "max_tokens": self.max_tokens, "temperature": 0.0, "seed": self.seed,
            "provider": {"order": [self.provider], "allow_fallbacks": False},
        }
        request_hash = canonical_hash(payload)
        resumed = self._resume_by_key.get((prompt_hash, example_id))
        if resumed is not None:
            if resumed["canonical_request_hash"] != request_hash:
                raise RuntimeError("Resume request hash mismatch; use a new output directory.")
            if self.progress_callback:
                self.progress_callback("resumed", resumed)
            return Score(**resumed["score"])
        if self.progress_callback:
            self.progress_callback("started", {
                "request_index": len(self.records), "prompt_hash": prompt_hash,
                "example_id": example_id, "canonical_request_hash": canonical_hash(payload),
            })
        started = time.monotonic()
        response_json: dict[str, Any] = {}
        error = ""
        try:
            response = self.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload, timeout=self.timeout,
            )
            response.raise_for_status()
            response_json = response.json()
            if "error" in response_json:
                raise RuntimeError(str(response_json["error"]))
            choice = response_json["choices"][0]
            message = choice.get("message") or {}
            raw = message.get("content") or message.get("reasoning_content") or message.get("reasoning") or ""
            correctness, format_ok, status = self.scorer_fn(raw, gold)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            choice, raw = {}, ""
            correctness, format_ok, status = 0, 0, "unparseable"
        record = {
            "request_index": len(self.records), "timestamp_utc": utc_now(),
            "prompt_hash": prompt_hash, "example_id": example_id,
            "canonical_request_hash": canonical_hash(payload), "payload": payload,
            "requested_model": self.model, "returned_model": response_json.get("model"),
            "requested_provider": self.provider,
            "actual_provider": response_json.get("provider") or response_json.get("provider_name"),
            "response_id": response_json.get("id"), "created_at": response_json.get("created"),
            "system_fingerprint": response_json.get("system_fingerprint", choice.get("system_fingerprint")),
            "finish_reason": choice.get("finish_reason"), "usage": response_json.get("usage"),
            "retry_count": 0, "fallback_used": False,
            "cache_status": "application_cache_disabled; server_cache_unverifiable",
            "latency_seconds": time.monotonic() - started,
            "raw_response": raw, "raw_sha256": canonical_hash(raw),
            "score": {"correctness": correctness, "format_compliance": format_ok,
                      "raw": raw, "parse_status": status},
            "error": error,
        }
        self.records.append(record)
        write_json(self.output_path, self.records)
        if self.progress_callback:
            self.progress_callback("completed", record)
        if error:
            raise RuntimeError(f"Audit request failed without retry: {error}")
        return Score(correctness, format_ok, raw, status)
