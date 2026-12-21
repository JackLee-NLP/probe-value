"""Phase A: read-only artifact, provenance, and first-divergence audit."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .common import (
    UNVERIFIABLE, audit_provenance, canonical_hash, canonical_json, cell_key,
    file_hash, final_prompt, load_cells, load_json, nested_value, score_semantic,
    write_csv, write_json,
)

PROVENANCE_PATHS = {
    "git_commit": (("git_commit",), ("provenance", "git_commit")),
    "git_diff_hash": (("git_diff_hash",), ("provenance", "git_diff_hash")),
    "config_hash": (("config_hash",), ("provenance", "config_hash")),
    "prompt_template_hash": (("prompt_template_hash",), ("provenance", "prompt_template_hash")),
    "dataset_hash": (("dataset_hash",), ("provenance", "dataset_hash")),
    "split_hash": (("split_hash",), ("provenance", "split_hash")),
    "model_identifier": (("model",), ("model_identifier",), ("provenance", "model")),
    "provider_identifier": (("provider",), ("actual_provider",), ("provenance", "provider")),
    "checkpoint_provenance": (("checkpoint_provenance",), ("resumed_from_checkpoint",), ("provenance", "checkpoint")),
    "request_payload_hash": (("request_payload_hash",), ("provenance", "request_payload_hash")),
    "cache_hit_state": (("cache_hit",), ("cache_status",), ("provenance", "cache_status")),
}
TRAJECTORY_FIELDS = (
    "chosen_action", "active_prompt", "active_prompt_hash", "candidate_hashes",
    "candidate_ordering", "observation_values", "action_scores", "planner",
    "remaining", "remaining_budget", "tie_breaking_input_order",
)


def _trajectory(record: dict[str, Any]) -> list[Any]:
    for field in ("log", "steps", "trajectory", "history"):
        if isinstance(record.get(field), list):
            return record[field]
    return []


def _compact_step(step: Any) -> Any:
    if not isinstance(step, dict):
        return step
    return {field: step[field] for field in TRAJECTORY_FIELDS if field in step}


def first_trajectory_divergence(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    old_log, new_log = _trajectory(old), _trajectory(new)
    if not old_log and not new_log:
        return {"step": UNVERIFIABLE, "fields": "logs unavailable"}
    for index, (old_step, new_step) in enumerate(zip(old_log, new_log)):
        left, right = _compact_step(old_step), _compact_step(new_step)
        if canonical_hash(left) == canonical_hash(right):
            continue
        fields = sorted(set(left) | set(right)) if isinstance(left, dict) and isinstance(right, dict) else ["step"]
        return {
            "step": index, "fields": ",".join(fields),
            "old_step_json": canonical_json(left), "new_step_json": canonical_json(right),
        }
    if len(old_log) != len(new_log):
        return {"step": min(len(old_log), len(new_log)), "fields": "log_length"}
    return {"step": "none observed", "fields": "no logged trajectory divergence"}


def observation_differences(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    old_obs, new_obs = old.get("observations"), new.get("observations")
    if not isinstance(old_obs, list) or not isinstance(new_obs, list):
        return [{
            "observation_index": UNVERIFIABLE,
            "comparison": "one or both artifacts have no observations array",
        }]
    rows: list[dict[str, Any]] = []
    for index in range(max(len(old_obs), len(new_obs))):
        if index >= len(old_obs) or index >= len(new_obs):
            rows.append({"observation_index": index, "comparison": "observation count differs"})
            continue
        left, right = old_obs[index], new_obs[index]
        identity_fields = ("action_id", "prompt_hash", "example_id")
        identity_same = all(left.get(field) == right.get(field) for field in identity_fields)
        old_raw = left.get("score", {}).get("raw", UNVERIFIABLE)
        new_raw = right.get("score", {}).get("raw", UNVERIFIABLE)
        raw_same = old_raw == new_raw
        semantic_same = score_semantic(left) == score_semantic(right)
        if identity_same and raw_same and semantic_same:
            continue
        rows.append({
            "observation_index": index,
            "comparison": "raw_response_differs" if not raw_same else "semantic_or_identity_differs",
            "same_request_identity": identity_same,
            "same_raw_response": raw_same,
            "same_semantic_score": semantic_same,
            "old_action_id": left.get("action_id"), "new_action_id": right.get("action_id"),
            "old_prompt_hash": left.get("prompt_hash"), "new_prompt_hash": right.get("prompt_hash"),
            "old_example_id": left.get("example_id"), "new_example_id": right.get("example_id"),
            "old_raw_sha256": canonical_hash(old_raw), "new_raw_sha256": canonical_hash(new_raw),
            "old_raw_response": old_raw, "new_raw_response": new_raw,
            "old_semantic_score": score_semantic(left), "new_semantic_score": score_semantic(right),
            "old_token_usage": left.get("tokens", UNVERIFIABLE),
            "new_token_usage": right.get("tokens", UNVERIFIABLE),
            "request_payload_hash": UNVERIFIABLE,
        })
    return rows


def _prompt_texts(record: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in ("prompts", "prompt_registry", "prompt_texts", "candidates"):
        values = record.get(field)
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if isinstance(value, str):
                result[str(key)] = value
            elif isinstance(value, dict) and isinstance(value.get("text"), str):
                result[str(key)] = value["text"]
    return result


def _registered_prompts() -> dict[str, dict[str, Any]]:
    """Current registry is a hypothesis about text, not historical proof."""
    from scripts.run_threshold_check import PROMPTS

    return {
        prompt.hash: {"text": prompt.text, "components": prompt.components,
                      "parent_hash": prompt.parent_hash, "edit_id": prompt.edit_id}
        for prompt in PROMPTS.values()
    }


def _accuracy_lookup(path: Path) -> dict[tuple[str, int, int, str], dict[str, Any]]:
    if not path.exists():
        return {}
    payload = load_json(path)
    return {cell_key(row): row for row in payload.get("results", [])}


def _denominator_rows(key: tuple[str, int, int, str], old: dict[str, Any], new: dict[str, Any],
                      old_accuracy: dict[str, Any], new_accuracy: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for label, record, summary in (("old", old, old_accuracy), ("new", new, new_accuracy)):
        accuracy = summary.get("accuracy")
        rows.append({
            "artifact": label, "task": key[0], "seed": key[1], "d_select_size": key[2], "planner": key[3],
            "reported_accuracy": accuracy if accuracy is not None else UNVERIFIABLE,
            "n_test_scored": UNVERIFIABLE, "n_correct": UNVERIFIABLE,
            "recomputed_accuracy": UNVERIFIABLE,
            "note": "Per-item D_test observations were not saved in the threshold summary/checkpoint.",
        })
    return rows


def run_phase_a(old_dir: Path, new_dir: Path, out_dir: Path, protocol_path: Path,
                old_summary: Path | None = None, new_summary: Path | None = None) -> dict[str, Any]:
    old_cells, old_duplicates = load_cells(old_dir)
    new_cells, new_duplicates = load_cells(new_dir)
    common = sorted(set(old_cells) & set(new_cells))
    old_accs = _accuracy_lookup(old_summary) if old_summary else {}
    new_accs = _accuracy_lookup(new_summary) if new_summary else {}
    registry = _registered_prompts()
    artifact_rows: list[dict[str, Any]] = []
    divergence_rows: list[dict[str, Any]] = []
    observation_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    denominator_rows: list[dict[str, Any]] = []
    mismatches: list[tuple[str, int, int, str]] = []

    for key in common:
        old, new = old_cells[key], new_cells[key]
        old_record, new_record = old["data"], new["data"]
        old_final, new_final = final_prompt(old_record), final_prompt(new_record)
        mismatch = old_final != new_final
        if mismatch:
            mismatches.append(key)
        row: dict[str, Any] = {
            "task": key[0], "seed": key[1], "d_select_size": key[2], "planner": key[3],
            "mismatch": int(mismatch), "old_final_prompt": old_final, "new_final_prompt": new_final,
            "old_file": str(old["path"]), "new_file": str(new["path"]),
            "old_file_sha256": old["sha256"], "new_file_sha256": new["sha256"],
            "old_observation_count": len(old_record.get("observations", [])) if isinstance(old_record.get("observations"), list) else UNVERIFIABLE,
            "new_observation_count": len(new_record.get("observations", [])) if isinstance(new_record.get("observations"), list) else UNVERIFIABLE,
        }
        for name, paths in PROVENANCE_PATHS.items():
            old_value = nested_value(old_record, paths)
            new_value = nested_value(new_record, paths)
            row[f"old_{name}"] = canonical_json(old_value) if isinstance(old_value, (dict, list)) else old_value
            row[f"new_{name}"] = canonical_json(new_value) if isinstance(new_value, (dict, list)) else new_value
            row[f"same_{name}"] = "unverifiable" if UNVERIFIABLE in (old_value, new_value) else int(canonical_hash(old_value) == canonical_hash(new_value))
        artifact_rows.append(row)
        denominator_rows.extend(_denominator_rows(key, old_record, new_record, old_accs.get(key, {}), new_accs.get(key, {})))
        if not mismatch:
            continue
        divergence_rows.append({
            "task": key[0], "seed": key[1], "d_select_size": key[2], "planner": key[3],
            "old_final_prompt": old_final, "new_final_prompt": new_final,
            **first_trajectory_divergence(old_record, new_record),
        })
        for difference in observation_differences(old_record, new_record):
            observation_rows.append({"task": key[0], "seed": key[1], "d_select_size": key[2], "planner": key[3], **difference})
        for prompt_hash in sorted({old_final, new_final}):
            old_texts, new_texts = _prompt_texts(old_record), _prompt_texts(new_record)
            current = registry.get(prompt_hash)
            prompt_rows.append({
                "task": key[0], "seed": key[1], "planner": key[3], "prompt_hash": prompt_hash,
                "old_text": old_texts.get(prompt_hash, UNVERIFIABLE),
                "new_text": new_texts.get(prompt_hash, UNVERIFIABLE),
                "current_registry_text": current["text"] if current else UNVERIFIABLE,
                "current_registry_components": canonical_json(current["components"]) if current else UNVERIFIABLE,
                "hash_recomputed_from_current_definition": canonical_hash(current) == prompt_hash if current else UNVERIFIABLE,
                "historical_text_identity": "unverifiable" if prompt_hash not in old_texts or prompt_hash not in new_texts else int(old_texts[prompt_hash] == new_texts[prompt_hash]),
            })

    write_csv(out_dir / "artifact_diff.csv", artifact_rows)
    write_csv(out_dir / "trajectory_divergence.csv", divergence_rows)
    write_csv(out_dir / "observation_diff.csv", observation_rows)
    write_csv(out_dir / "prompt_text_audit.csv", prompt_rows)
    write_csv(out_dir / "evaluation_denominator_audit.csv", denominator_rows)
    # Historical request payloads were not logged. Phase C owns the new frozen manifest.
    write_csv(out_dir / "request_payload_manifest.csv", [{
        "status": UNVERIFIABLE,
        "reason": "No canonical historical request payload was found in the compared checkpoints.",
        "mismatch_cells": len(mismatches),
    }])
    manifest = {
        "old_dir": str(old_dir), "new_dir": str(new_dir),
        "old_cells": len(old_cells), "new_cells": len(new_cells), "comparable": len(common),
        "mismatches": [list(key) for key in mismatches],
        "old_only": [list(key) for key in sorted(set(old_cells) - set(new_cells))],
        "new_only": [list(key) for key in sorted(set(new_cells) - set(old_cells))],
        "old_duplicates": old_duplicates, "new_duplicates": new_duplicates,
        "audit_environment": audit_provenance(Path.cwd()),
        "protocol_file_sha256": file_hash(protocol_path) if protocol_path.exists() else UNVERIFIABLE,
        "limitations": [
            "Historical request payloads, provider routes, and launch-time checkpoint provenance were not recorded.",
            "Current registry text is not treated as proof of historical prompt text.",
            "D_test per-item observations are unavailable; accuracy denominators cannot be recomputed.",
        ],
    }
    write_json(out_dir / "audit_manifest.json", manifest)
    lines = [
        "# Phase A Reproducibility Audit", "",
        f"- Comparable cells: **{len(common)}**",
        f"- Terminal mismatches: **{len(mismatches)}**",
        f"- Old-only cells: **{len(manifest['old_only'])}**",
        f"- New-only cells: **{len(manifest['new_only'])}**", "",
        "This establishes cross-artifact terminal differences only. It does not identify API non-determinism.", "",
        "## Mismatch cells", "",
    ]
    lines.extend(f"- `{key}`" for key in mismatches)
    lines.extend(["", "## Limitations", ""] + [f"- {item}" for item in manifest["limitations"]])
    (out_dir / "reproducibility_audit_phase_a.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("results/threshold_check_archive_20261116_165842/checkpoints"))
    parser.add_argument("--new", type=Path, default=Path("results/threshold_check/checkpoints"))
    parser.add_argument("--old-summary", type=Path, default=Path("results/threshold_check_archive_20261116_165842/threshold_expanded_gsm8k.json"))
    parser.add_argument("--new-summary", type=Path, default=Path("results/threshold_check/threshold_expanded_gsm8k.json"))
    parser.add_argument("--out", type=Path, default=Path("results/repro_audit/phase_a"))
    parser.add_argument("--protocol", type=Path, default=Path("protocol.yaml"))
    args = parser.parse_args()
    manifest = run_phase_a(args.old, args.new, args.out, args.protocol, args.old_summary, args.new_summary)
    print(f"Comparable={manifest['comparable']} mismatches={len(manifest['mismatches'])} output={args.out}")


if __name__ == "__main__":
    main()
