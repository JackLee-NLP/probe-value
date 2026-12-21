"""Per-task scorer wrapper for OpenRouter adapter with response cache.

The cache guarantees that the same `(model, system_prompt, user_message)`
tuple returns the same string across planner runs, retries, and process
restarts. This is required to make `no_probe` a valid matched counterfactual
of `greedy` (both planners share the same edit observations, so any
difference in their final prompt must come from the planner's decision
policy, not from API nondeterminism).
"""

from __future__ import annotations
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from probe_then_edit import Score


# -----------------------------------------------------------------------
# Text helpers
# -----------------------------------------------------------------------

def _strip_reasoning(raw: str) -> str:
    raw = re.sub(r"<thought>.*?</thought>", "", raw, flags=re.DOTALL)
    raw = re.sub(r"<\|.*?\|>", "", raw)
    return raw.strip()


def _parse_answer(raw: str) -> tuple[str, str]:
    """Extract answer text. Returns (parsed, status)."""
    cleaned = _strip_reasoning(raw)
    if not cleaned:
        return "", "unparseable"
    m = re.search(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", cleaned,
                  re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().split("\n")[0].strip()
        if candidate:
            return candidate, "ok"
    try:
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if json_match:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"]).strip(), "ok"
    except json.JSONDecodeError:
        pass
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        return lines[-1], "ok"
    return "", "unparseable"


def _normalize(s: str) -> str:
    return s.lower().strip().rstrip(".!?,;:\"'")


def _score_numeric(s: str) -> str:
    """Normalize numeric string for comparison."""
    s = (s.replace(",", "")
           .replace("$", "")
           .replace("%", "")
           .strip()
           .rstrip("."))
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return s.lower()


# -----------------------------------------------------------------------
# Scorers
# -----------------------------------------------------------------------

def hotpotqa_scorer(raw: str, gold: str) -> tuple[int, int, str]:
    """HotpotQA: exact string match after normalization."""
    parsed, status = _parse_answer(raw)
    if status != "ok":
        return 0, 0, status
    return int(_normalize(parsed) == _normalize(gold)), 1, "ok"


def score_gsm8k(raw: str, gold: str) -> tuple[int, int, str]:
    """GSM8K: numeric match. Returns (correctness, format_ok, status)."""
    if not raw or not raw.strip():
        return 0, 0, "unparseable"
    cleaned = _strip_reasoning(raw)
    # Try explicit "Answer: X" first
    m = re.search(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", cleaned,
                  re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().split("\n")[0].strip()
        return (int(_score_numeric(candidate) == _score_numeric(gold)),
                1, "ok")
    # Fallback: last number in output
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", cleaned)
    if nums:
        return (int(_score_numeric(nums[-1]) == _score_numeric(gold)),
                1, "ok")
    return 0, 0, "unparseable"


def make_ifbench_scorer(example: dict):
    """Return a strict IFBench scorer bound to one example's constraints."""
    if str(ROOT_IFBENCH := Path(__file__).resolve().parent.parent / "IFBench") not in sys.path:
        sys.path.insert(0, str(ROOT_IFBENCH))
    from evaluation_lib import InputExample, test_instruction_following_strict

    def scorer(raw: str, gold: str) -> tuple[int, int, str]:
        inp = InputExample(
            key=example["id"], instruction_id_list=example["instruction_id_list"],
            prompt=example["question"], kwargs=[dict(item) for item in example["kwargs"]],
        )
        output = test_instruction_following_strict(inp, {inp.prompt: raw})
        return int(output.follow_all_instructions), int(output.follow_all_instructions), "ok"

    return scorer


# -----------------------------------------------------------------------
# Response cache (thread-safe + disk-backed)
# -----------------------------------------------------------------------

class _ResponseCache:
    """Disk-backed response cache with a threading.Lock.

    Writes use an atomic temp-file-then-rename to avoid corruption if the
    process is interrupted mid-write. The entire dict is rewritten on each
    put(); for Threshold-scale workloads (~10K entries) this is ~1 MB per write
    and is dominated by API round-trip time, not disk I/O.
    """

    def __init__(self, path: str | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}
        if self.path and self.path.exists():
            try:
                self._data = json.loads(
                    self.path.read_text(encoding='utf-8')
                )
            except Exception as e:
                print(f"  [cache] WARNING: could not load {self.path}: {e}",
                      flush=True)
                self._data = {}

    @staticmethod
    def key(model: str, system_prompt: str, user_message: str) -> str:
        payload = f"{model}||{system_prompt}||{user_message}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> str | None:
        if self.path is None:
            return None
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, value: str) -> None:
        if self.path is None:
            return
        with self._lock:
            self._data[key] = value
            self._flush_locked()

    def _flush_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self._data, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


# -----------------------------------------------------------------------
# Adapter factory
# -----------------------------------------------------------------------

def make_scored_adapter(
    api_key,
    model,
    prompt_registry,
    gold_lookup,
    question_lookup,
    scorer_fn,
    max_tokens: int = 256,
    max_workers: int = 10,
    max_retries: int = 3,
    progress_callback=None,
    cache_path: str | None = "results/threshold_check/api_cache.json",
    endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
    disable_reasoning: bool = False,
    request_monitor=None,
):
    """Build an adapter with a disk-backed response cache.

    Parameters
    ----------
    cache_path : str | None
        Path to the persistent JSON cache. Use None to disable caching
        (useful for one-off debugging).
    endpoint : str
        OpenRouter-compatible chat-completions endpoint.
    """
    payload_monitor = request_monitor
    cache = _ResponseCache(cache_path)
    if cache_path:
        print(f"  [cache] loaded {len(cache)} entries from {cache_path}",
              flush=True)
    else:
        print("  [cache] disabled (cache_path=None)", flush=True)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _call_api(system_prompt: str, user_message: str) -> str:
        key = _ResponseCache.key(model, system_prompt, user_message)
        cached = cache.get(key)
        if cached is not None:
            request_monitor = payload_monitor
            if request_monitor is not None:
                request_monitor("cache_hit", model, system_prompt, user_message)
            return cached
        request_monitor = payload_monitor
        if request_monitor is not None:
            request_monitor("api_call", model, system_prompt, user_message)

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if disable_reasoning:
            payload["reasoning"] = {"enabled": False}
        last_exc = None
        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    endpoint, headers=headers, json=payload, timeout=60,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                message = resp.json()["choices"][0]["message"]
                result = message.get("content")
                if not result:
                    reasoning = message.get("reasoning") or message.get("reasoning_content")
                    if isinstance(reasoning, str):
                        result = reasoning
                    elif isinstance(reasoning, list):
                        result = "".join(
                            part.get("text", "") for part in reasoning
                            if isinstance(part, dict)
                        )
                if not result:
                    raise RuntimeError(
                        f"Model {model} returned empty content and reasoning; "
                        "check model compatibility"
                    )
                cache.put(key, result)
                return result
            except requests.exceptions.RequestException as e:
                last_exc = e
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"API failed after {max_retries} attempts: {e}"
                    )
                time.sleep(2 ** attempt)
        raise RuntimeError(f"API exhausted retries: {last_exc}")

    def _process_one(idx: int, eid: str, prompt_hash: str):
        system_prompt = prompt_registry[prompt_hash]
        question = question_lookup[eid]
        gold = gold_lookup[eid]
        try:
            raw = _call_api(system_prompt, question)
            active_scorer = scorer_fn(gold) if isinstance(gold, dict) and gold.get("scorer_per_example") else scorer_fn
            correctness, format_ok, status = active_scorer(raw, "" if isinstance(gold, dict) else gold)
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            print(f"      [API ERROR] {err_msg}", flush=True)
            raise RuntimeError(
                f"Scored request failed for model={model}, prompt={prompt_hash[:8]}, example={eid}: {err_msg}"
            ) from e

        score = Score(correctness, format_ok, raw[:500], status)
        if progress_callback:
            progress_callback(
                completed=idx + 1,
                total=len(question_lookup),
                example_id=eid,
                prompt_hash=prompt_hash,
                score=score,
            )
        return idx, score

    def adapter(prompt_hash: str, example_ids: list[str]) -> list[Score]:
        results = [None] * len(example_ids)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_one, i, eid, prompt_hash): i
                for i, eid in enumerate(example_ids)
            }
            for future in as_completed(futures):
                idx, score = future.result()
                results[idx] = score
        return results

    return adapter