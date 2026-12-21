"""Shared, deterministic serialization and artifact helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

UNVERIFIABLE = "unverifiable from historical artifacts"


def _json_safe(value: Any) -> Any:
    """Encode non-finite diagnostics without silently turning them into null."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"__non_finite_float__": repr(value)}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        _json_safe(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        default=str, allow_nan=False,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), indent=2, ensure_ascii=False, default=str,
                   allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, stderr=subprocess.DEVNULL, timeout=10,
        ).decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def audit_provenance(root: Path) -> dict[str, Any]:
    """Describe this audit process, never the historical runs."""
    commit = _git(root, "rev-parse", "HEAD")
    diff = _git(root, "diff", "--binary", "HEAD")
    return {
        "captured_at": utc_now(),
        "git_commit": commit or UNVERIFIABLE,
        "git_diff_hash": hashlib.sha256(diff.encode()).hexdigest() if diff else UNVERIFIABLE,
        "python": os.sys.version,
        "note": "Audit-environment identity only; not imputed into historical artifacts.",
    }


def nested_value(record: dict[str, Any], paths: Iterable[tuple[str, ...]]) -> Any:
    for path in paths:
        value: Any = record
        for part in path:
            if not isinstance(value, dict) or part not in value:
                break
            value = value[part]
        else:
            if value is not None:
                return value
    return UNVERIFIABLE


def cell_key(record: dict[str, Any]) -> tuple[str, int, int, str]:
    return (
        str(record.get("task") or "gsm8k").lower(),
        int(record["seed"]),
        int(record.get("d_select_size", record.get("d_size"))),
        str(record.get("planner") or record.get("policy")).lower(),
    )


def final_prompt(record: dict[str, Any]) -> str:
    for field in ("final_prompt", "terminal_prompt", "final_prompt_hash", "terminal_prompt_hash"):
        if record.get(field) is not None:
            return str(record[field])
    return ""


def load_cells(root: Path) -> tuple[dict[tuple[str, int, int, str], dict[str, Any]], list[dict[str, Any]]]:
    cells: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    for path in sorted(root.glob("threshold_*.json")):
        if path.name.endswith(".state.json"):
            continue
        record = load_json(path)
        key = cell_key(record)
        if key in cells:
            duplicates.append({"cell": key, "kept": str(cells[key]["path"]), "duplicate": str(path)})
            continue
        cells[key] = {"path": path, "data": record, "sha256": file_hash(path)}
    return cells, duplicates


def score_semantic(record: dict[str, Any]) -> str:
    """Semantic comparison uses the saved score, not a new task-specific parser."""
    score = record.get("score", record)
    return canonical_json({
        "correctness": score.get("correctness"),
        "format_compliance": score.get("format_compliance"),
        "parse_status": score.get("parse_status"),
    })
