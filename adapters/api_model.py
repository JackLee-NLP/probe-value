"""OpenRouter API adapter with dual-key support."""

from __future__ import annotations
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

from probe_then_edit import Score

def get_openrouter_api_key(model: str) -> str:
    """Dynamically select the API key based on the model name."""
    if model.startswith("openai/") or model.startswith("anthropic/"):
        key = os.getenv("OPENROUTER_API_KEY_GPT_CLAUDE")
        if not key:
            raise EnvironmentError("Missing OPENROUTER_API_KEY_GPT_CLAUDE for model: " + model)
        return key
    else:
        key = os.getenv("OPENROUTER_API_KEY_OTHER")
        if not key:
            raise EnvironmentError("Missing OPENROUTER_API_KEY_OTHER for model: " + model)
        return key

def _strip_reasoning(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    raw = re.sub(r"<thought>.*?</thought>", "", raw, flags=re.DOTALL)
    raw = re.sub(r"<\|.*?\|>", "", raw)
    return raw.strip()

def _parse_answer(raw: str) -> tuple[str, str]:
    cleaned = _strip_reasoning(raw)
    if not cleaned:
        return "", "unparseable"

    m = re.search(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", cleaned, re.IGNORECASE)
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

def _score_answer(parsed: str, gold: str) -> int:
    if not parsed:
        return 0
    return int(_normalize(parsed) == _normalize(gold))

def make_openrouter_adapter(
    api_key: str,
    model: str,
    prompt_registry: dict[str, str] = None,
    gold_lookup: dict[str, str] = None,
    question_lookup: dict[str, str] = None,
    max_tokens: int = 128,
    max_workers: int = 10,
    max_retries: int = 3,
    progress_callback=None,
    site_url: str = "",
    site_name: str = "ProbeThenEdit",
    temperature: float = 0.0,
):
    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if site_url:
        headers["HTTP-Referer"] = site_url
    if site_name:
        headers["X-OpenRouter-Title"] = site_name

    def _call_api(system_prompt: str, user_message: str) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        for attempt in range(max_retries):
            try:
                resp = requests.post(endpoint, headers=headers, json=payload, timeout=60)
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                
                data = resp.json()
                if "error" in data:
                    raise RuntimeError(f"OpenRouter API error: {data['error']}")
                
                msg = data["choices"][0]["message"]
                content = msg.get("content")
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                
                if content:
                    return str(content)
                elif reasoning:
                    return str(reasoning)
                else:
                    return ""
            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"OpenRouter request failed: {e}")
                time.sleep(2 ** attempt)

    def _process_one(idx: int, eid: str, prompt_hash: str, total: int) -> tuple[int, Score]:
        system_prompt = prompt_registry[prompt_hash]
        question = question_lookup[eid]
        gold = gold_lookup[eid]
        try:
            raw = _call_api(system_prompt, question)
            parsed, status = _parse_answer(raw)
            correctness = _score_answer(parsed, gold) if status == "ok" else 0
            format_ok = int(status == "ok")
        except Exception as e:
            raw = f"<error: {type(e).__name__}: {e}>"
            status = "unparseable"
            correctness = format_ok = 0
            # --- 新增：打印详细错误信息 ---
            import traceback
            print(f"[API ERROR] {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

        score = Score(correctness, format_ok, raw[:4096], status)
        if progress_callback:
            progress_callback(
                completed=idx + 1, total=total,
                example_id=eid, prompt_hash=prompt_hash, score=score,
            )
        return idx, score

    def adapter(prompt_hash: str, example_ids: list[str]) -> list[Score]:
        results = [None] * len(example_ids)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_one, i, eid, prompt_hash, len(example_ids)): i
                for i, eid in enumerate(example_ids)
            }
            for future in as_completed(futures):
                idx, score = future.result()
                results[idx] = score
        return results

    return adapter