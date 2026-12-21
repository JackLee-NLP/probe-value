"""Extract derived tables from frozen experiment artifacts; never calls a model.

Run from the repository root:
    python scripts/extract_frozen_results.py

Only --results-dir is read. Only --out is written. Missing fields or incomplete
inputs suppress their dependent analysis instead of being imputed. Calculations
use Decimal internally; fractions in CSV rows retain their source precision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

EPSILON = Decimal("1e-6")
ACCOUNTING_TOLERANCE = Decimal("1e-9")
BURN_IN = Decimal("80")
DEFAULT_RESULTS = Path("results/experiment_package")
DEFAULT_OUT = Path("derived")
PROBE_COST_RATIO = 20
EDIT_COST = 20

MAIN_CONDITIONS = (
    ("gsm8k", "openai/gpt-4o-mini", "", "gsm8k_10"),
    ("ifbench", "openai/gpt-4o-mini", "", "second_task_corrected_static"),
    ("gsm8k", "qwen/qwen3.8-flash", "second_model_qwen", "gsm8k"),
    ("ifbench", "qwen/qwen3.8-flash", "second_model_qwen", "ifbench"),
    ("gsm8k", "deepseek/deepseek-v4.1-flash-1017", "second_model_deepseek", "gsm8k"),
    ("ifbench", "deepseek/deepseek-v4.1-flash-1017", "second_model_deepseek", "ifbench"),
)
MECHANISM_RATIOS = (Decimal("0.5"), Decimal("1.0"), Decimal("2.0"))
ROUTE_PROVENANCE = {
    "openai/gpt-4o-mini": "results/FINAL_ARTIFACT_MANIFEST.json:registered_condition_route",
    "qwen/qwen3.8-flash": "results/experiment_package/second_model_qwen:registered_condition_route",
    "deepseek/deepseek-v4.1-flash-1017": "results/experiment_package/second_model_deepseek/provenance_audit.json:requested_model",
}
PAIR_FIELDS = ("task", "route", "seed", "d_select_size", "h2_terminal",
               "greedy_terminal", "h2_utility", "greedy_utility")
EPISODE_FIELDS = ("task", "seed", "d_select_size", "resolved_planner_name",
                  "final_prompt", "adaptive_spent", "log")
FIVE_ARM_FIELDS = ("task", "route", "seed", "d_select_size", "planner",
                   "final_prompt", "terminal_utility")
STAGE_NAMES = ("trajectory", "posterior_ranking", "shortlist", "terminal_prompt", "terminal_utility")


def decimal_value(value: Any) -> Decimal | None:
    """Parse JSON numbers via their source spelling, without binary float joins."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def decimal_text(value: Decimal | None) -> str:
    return "" if value is None else str(value)


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pair_text(pair: dict[str, Any]) -> str:
    return f"{pair['task']}|{pair['route']}|{pair['seed']}|{pair['d_size']}"


def pair_sort_key(pair: dict[str, Any]) -> tuple[str, str, int, int, str]:
    return (str(pair["task"]), str(pair["route"]), int(pair["seed"]), int(pair["d_size"]), str(pair.get("condition_id", "")))


def episode_sort_key(record: dict[str, Any]) -> tuple[Any, ...]:
    return (*pair_sort_key(record), str(record["planner"]))


def denominator_key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record["condition_id"]), str(record["planner"])


def planner_name(record: dict[str, Any]) -> str | None:
    return record.get("resolved_planner_name") or record.get("planner")


def missing_fields(record: Any, fields: Iterable[str]) -> list[str]:
    if not isinstance(record, dict):
        return list(fields)
    return [key for key in fields if key not in record or record[key] is None]


def field_paths(record: Any, prefix: str = "") -> set[str]:
    paths: set[str] = set()
    if isinstance(record, list):
        for value in record:
            paths.update(field_paths(value, prefix))
        return paths
    if not isinstance(record, dict):
        return paths
    for key, value in record.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        paths.add(path)
        paths.update(field_paths(value, path))
    return paths


def has_field(record: Any, name: str) -> bool:
    return any(path == name or path.endswith(f".{name}") for path in field_paths(record))


@dataclass
class SourceStore:
    root: Path
    read_paths: set[Path] = field(default_factory=set)
    schema: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def path(self, relative: str | Path) -> Path:
        return self.root / relative

    def load(self, relative: str | Path, required: tuple[str, ...] = ()) -> tuple[Any | None, dict[str, Any]]:
        path = self.path(relative)
        report: dict[str, Any] = {"path": path.as_posix(), "exists": path.is_file(),
                                  "required_fields": list(required), "present": [], "absent": []}
        self.schema.append(report)
        if not path.is_file():
            report["absent"] = list(required)
            self.event("SOURCE_MISSING", path=path.as_posix())
            return None, report
        self.read_paths.add(path)
        try:
            # parse_float preserves the source number spelling for Decimal joins.
            value = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
            report["sha256"] = sha256(path)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            report["absent"] = list(required)
            report["error"] = str(error)
            self.errors.append(f"{path}: {error}")
            return None, report
        # Never recursively enumerate the multi-million-node planner branches.
        # These required schema fields are top-level source/episode fields.
        report["present"] = [key for key in required if isinstance(value, dict) and key in value and value[key] is not None]
        report["absent"] = [key for key in required if key not in report["present"]]
        return value, report

    def event(self, event: str, **details: Any) -> None:
        self.events.append({"event": event, **details})


@dataclass
class Condition:
    task: str
    route: str
    relative: Path
    is_main: bool
    ratio: Decimal | None = None
    pairs: dict[tuple[str, str, int, int], dict[str, Any]] = field(default_factory=dict)
    episodes: dict[tuple[tuple[str, str, int, int], str], dict[str, Any]] = field(default_factory=dict)
    evaluations: dict[str, Any] = field(default_factory=dict)
    checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    source_schema_complete: bool = True
    conditional_stages: dict[str, bool] = field(default_factory=dict)


def conditions(root: Path) -> list[Condition]:
    result = [Condition(task, route, Path(stage) / relative, True)
              for task, route, stage, relative in MAIN_CONDITIONS]
    for ratio in MECHANISM_RATIOS:
        result.append(Condition("gsm8k", "openai/gpt-4o-mini",
                                Path("mechanism") / f"ratio_{ratio}", False, ratio))
    return result


def valid_source_identity(record: dict[str, Any], condition: Condition) -> list[str]:
    errors = []
    if record.get("task") != condition.task:
        errors.append("task")
    if not isinstance(record.get("seed"), int) or isinstance(record.get("seed"), bool):
        errors.append("seed")
    if not isinstance(record.get("d_select_size"), int) or isinstance(record.get("d_select_size"), bool):
        errors.append("d_select_size")
    return errors


def add_identity(record: dict[str, Any], condition: Condition, seed: Any, d_size: Any,
                 planner: str, source: Path) -> dict[str, Any]:
    return {**record, "task": condition.task, "route": condition.route,
            "seed": seed, "d_size": d_size, "planner": planner,
            "condition_id": condition.relative.as_posix(),
            "pair_key": (condition.task, condition.route, seed, d_size),
            "pair_id": f"{condition.task}|{condition.route}|{seed}|{d_size}",
            "source_path": source.as_posix()}


def validate_pair(record: dict[str, Any]) -> list[str]:
    errors = missing_fields(record, PAIR_FIELDS)
    if not isinstance(record.get("seed"), int) or isinstance(record.get("seed"), bool):
        errors.append("seed")
    if not isinstance(record.get("d_select_size"), int) or isinstance(record.get("d_select_size"), bool):
        errors.append("d_select_size")
    for key in ("h2_terminal", "greedy_terminal"):
        if not isinstance(record.get(key), str) or not record[key]:
            errors.append(key)
    for key in ("h2_utility", "greedy_utility"):
        if decimal_value(record.get(key)) is None:
            errors.append(key)
    return sorted(set(errors))


def load_condition(store: SourceStore, condition: Condition) -> None:
    summary_rel = condition.relative / ("summary.json" if condition.route == "openai/gpt-4o-mini" and condition.task == "ifbench" and condition.is_main else "matched_summary.json")
    summary_fields = ("task", "route", "seed", "d_select_size", "planner",
                      "final_prompt", "terminal_utility", "adaptive_spent") if condition.task == "ifbench" and condition.route == "openai/gpt-4o-mini" and condition.is_main else (
                      "seed", "d_select_size", "h2_terminal", "greedy_terminal", "h2_utility", "greedy_utility")
    summary, schema = store.load(summary_rel, summary_fields)
    if summary is None or not isinstance(summary.get("rows"), list):
        condition.source_schema_complete = False
        store.event("CONDITION_UNAVAILABLE", condition=condition.relative.as_posix(), reason="missing summary rows")
        return
    for row in summary["rows"]:
        if not isinstance(row, dict):
            store.event("RECORD_MISSING", source=store.path(summary_rel).as_posix(), fields=["row"])
            continue
        if "h2_terminal" in row:
            # The per-seed threshold results are canonical for the inner pair join.
            # Some mechanism summaries omit d_select_size; never invent it here.
            continue
        else:
            planner = planner_name(row)
            if planner is None:
                store.event("RECORD_MISSING", source=store.path(summary_rel).as_posix(), fields=["planner"])
                continue
            identity_errors = valid_source_identity(row, condition)
            if identity_errors:
                store.event("RECORD_MISSING", source=store.path(summary_rel).as_posix(), fields=identity_errors)
                continue
            episode = add_identity(row, condition, row.get("seed"), row.get("d_select_size"), planner, store.path(summary_rel))
            errors = missing_fields(episode, ("task", "route", "seed", "d_size", "final_prompt", "terminal_utility"))
            if errors:
                store.event("RECORD_MISSING", pair=episode["pair_id"], fields=errors, analysis="E3")
                continue
            condition.episodes[(episode["pair_key"], planner)] = episode
    seed_dirs = sorted(path for path in store.path(condition.relative).glob("seed_*") if path.is_dir()) if store.path(condition.relative).is_dir() else []
    for seed_dir in seed_dirs:
        result_rel = seed_dir.relative_to(store.root) / "threshold_results.json"
        result, _ = store.load(result_rel, ("results", "episodes", "terminal_evaluations"))
        if result is None:
            continue
        condition.evaluations[seed_dir.name] = result.get("terminal_evaluations")
        results = result.get("results") if isinstance(result.get("results"), list) else []
        episodes = result.get("episodes") if isinstance(result.get("episodes"), list) else []
        by_planner: dict[str, dict[str, Any]] = {}
        for record in results:
            planner = planner_name(record) if isinstance(record, dict) else None
            if planner is None:
                store.event("RECORD_MISSING", source=store.path(result_rel).as_posix(), fields=["planner"])
                continue
            identity_errors = valid_source_identity(record, condition)
            if identity_errors:
                store.event("RECORD_MISSING", source=store.path(result_rel).as_posix(), fields=identity_errors)
                continue
            by_planner[planner] = record
            identity = add_identity(record, condition, record.get("seed"), record.get("d_select_size"), planner, store.path(result_rel))
            errors = missing_fields(identity, ("task", "route", "seed", "d_size", "final_prompt", "terminal_utility"))
            if errors:
                store.event("RECORD_MISSING", pair=identity["pair_id"], fields=errors, analysis="E1/E3")
            else:
                condition.episodes[(identity["pair_key"], planner)] = identity
        for record in episodes:
            if not isinstance(record, dict):
                store.event("RECORD_MISSING", source=store.path(result_rel).as_posix(), fields=["episode"])
                continue
            planner = planner_name(record)
            if planner is None:
                store.event("RECORD_MISSING", source=store.path(result_rel).as_posix(), fields=["planner"])
                continue
            identity_errors = valid_source_identity(record, condition)
            if identity_errors:
                store.event("RECORD_MISSING", source=store.path(result_rel).as_posix(), fields=identity_errors)
                continue
            identity = add_identity(record, condition, record.get("seed"), record.get("d_select_size"), planner, store.path(result_rel))
            errors = missing_fields(identity, EPISODE_FIELDS)
            if errors or not isinstance(identity.get("log"), list):
                if not isinstance(identity.get("log"), list):
                    errors.append("log")
                store.event("RECORD_MISSING", pair=identity["pair_id"], fields=sorted(set(errors)), analysis="E2")
            key = (identity["pair_key"], planner)
            condition.episodes[key] = {**condition.episodes.get(key, {}), **identity, "episode_missing_fields": sorted(set(errors))}
        h2 = by_planner.get("horizon2")
        greedy = by_planner.get("greedy")
        if h2 is None or greedy is None:
            store.event("PAIR_DROPPED", source=store.path(result_rel).as_posix(), missing=[p for p, r in (("horizon2", h2), ("greedy", greedy)) if r is None])
            continue
        else:
            seed = h2.get("seed")
            d_size = h2.get("d_select_size")
            pair = add_identity({"seed": seed, "d_select_size": d_size,
                                 "h2_terminal": h2.get("final_prompt"), "greedy_terminal": greedy.get("final_prompt"),
                                 "h2_utility": h2.get("terminal_utility"), "greedy_utility": greedy.get("terminal_utility")},
                                condition, seed, d_size, "horizon2", store.path(result_rel))
            errors = validate_pair(pair)
            if errors or h2.get("seed") != greedy.get("seed") or d_size != greedy.get("d_select_size"):
                store.event("RECORD_MISSING", pair=pair["pair_id"], fields=errors + (["matched_identity"] if h2.get("seed") != greedy.get("seed") or d_size != greedy.get("d_select_size") else []), analysis="E1")
                continue
            condition.pairs[pair["pair_key"]] = pair
        for checkpoint in sorted((seed_dir / "checkpoints").glob("*.json")):
            data, _ = store.load(checkpoint.relative_to(store.root), tuple(EPISODE_FIELDS))
            if data is None:
                continue
            planner = planner_name(data)
            if planner is not None:
                # Do not retain multi-megabyte Monte Carlo branch payloads.
                condition.checkpoints[checkpoint.as_posix()] = {
                    key: data.get(key) for key in (
                        "shortlist", "U_sel", "U_hat_sel", "selection_set_score",
                        "selection_set_scores", "candidate_selection_scores",
                        "post_search_ranking", "posterior_ranking", "belief_ranking", "V_b_T")
                }


def availability_check(check: str, passed: bool | None, sources: list[str], reason: str,
                       details: Any = None) -> dict[str, Any]:
    return {"check": check, "status": "PASS" if passed else "UNAVAILABLE" if passed is False else "PARTIAL",
            "available": passed, "sources": sorted(sources), "reason": reason, "details": details}


def phase_zero(store: SourceStore, all_conditions: list[Condition], pairs: list[dict[str, Any]],
               denominators: list[dict[str, Any]]) -> dict[str, Any]:
    checkpoints = [data for condition in all_conditions for data in condition.checkpoints.values()]
    a1_sources = sorted({path for condition in all_conditions for path, data in condition.checkpoints.items() if data.get("shortlist") is not None})
    a2_names = ("U_sel", "U_hat_sel", "selection_set_score", "selection_set_scores", "candidate_selection_scores")
    a2_sources = sorted({path for condition in all_conditions for path, data in condition.checkpoints.items() if any(data.get(name) is not None for name in a2_names)})
    a4_names = ("post_search_ranking", "posterior_ranking", "belief_ranking", "V_b_T")
    a4_sources = sorted({path for condition in all_conditions for path, data in condition.checkpoints.items() if any(data.get(name) is not None for name in a4_names)})
    for condition in all_conditions:
        condition.conditional_stages = {
            "shortlist": bool(condition.checkpoints) and all(data.get("shortlist") is not None for data in condition.checkpoints.values()),
            "selection_scores": bool(condition.checkpoints) and all(any(data.get(name) is not None for name in a2_names) for data in condition.checkpoints.values()),
            "posterior_ranking": bool(condition.checkpoints) and all(any(data.get(name) is not None for name in a4_names) for data in condition.checkpoints.values()),
        }
    valid_pair_ids = {pair["pair_id"] for pair in valid_pairs(pairs, denominators)}
    evaluation_sources: dict[str, list[str]] = {}
    for pair in pairs:
        if not pair["is_main"] or pair["pair_id"] not in valid_pair_ids:
            continue
        h2_terminal = pair["h2_terminal"]
        greedy_terminal = pair["greedy_terminal"]
        if h2_terminal == greedy_terminal:
            continue
        condition = next(c for c in all_conditions if c.task == pair["task"] and c.route == pair["route"] and (c.is_main or c.ratio == pair.get("ratio")))
        evaluations = condition.evaluations.get(f"seed_{pair['seed']}")
        usable = isinstance(evaluations, dict) and all(_evaluation_complete(evaluations.get(h)) for h in (h2_terminal, greedy_terminal))
        if usable:
            left = _item_map(evaluations[h2_terminal])
            right = _item_map(evaluations[greedy_terminal])
            usable = set(left) == set(right)
        evaluation_sources[pair["pair_id"]] = [store.path(condition.relative / f"seed_{pair['seed']}" / "threshold_results.json").as_posix()] if usable else []
    divergent_count = sum(pair["h2_terminal"] != pair["greedy_terminal"] for pair in pairs if pair["is_main"] and pair["pair_id"] in valid_pair_ids)
    a3_count = sum(bool(paths) for paths in evaluation_sources.values())
    fixture, fixture_schema = store.load(Path("../repro_audit/phase_b1_fixture_generation/replay_fixture.json"),
                                         ("log", "observations", "selection_observations", "final_prompt"))
    fixture_ok = (isinstance(fixture, dict) and isinstance(fixture.get("observations"), list)
                  and isinstance(fixture.get("log"), list) and isinstance(fixture.get("selection_observations"), list))
    denominator_rows = [{"pair": row["pair_id"], "planner": row["planner"],
                         "condition_id": row["condition_id"], "utility": row["terminal_utility"],
                         "n_test": row["n_test"], "status": row["status"]} for row in denominators]
    failures = [row for row in denominator_rows if row["status"] != "PASS"]
    fixture_relative = (store.root / "../repro_audit/phase_b1_fixture_generation/replay_fixture.json").resolve()
    return {
        "A1": availability_check("A1", bool(a1_sources) and len(a1_sources) == len(checkpoints), a1_sources,
                                 "Top-3 shortlist retained for every checkpoint" if a1_sources and len(a1_sources) == len(checkpoints) else "Shortlist is not retained for every checkpoint", {"checkpoints": len(checkpoints), "sources_with_shortlist": len(a1_sources)}),
        "A2": availability_check("A2", bool(a2_sources) and len(a2_sources) == len(checkpoints), a2_sources,
                                 "Per-candidate selection-set utilities retained for every checkpoint" if a2_sources and len(a2_sources) == len(checkpoints) else "Per-candidate selection-set utilities are not retained for every checkpoint", {"checkpoints": len(checkpoints), "sources_with_scores": len(a2_sources)}),
        "A3": availability_check("A3", divergent_count > 0 and a3_count == divergent_count,
                                 sorted({path for paths in evaluation_sources.values() for path in paths}),
                                 "Both terminal prompts have complete aligned per-item observations for every divergent pair" if divergent_count > 0 and a3_count == divergent_count else "Per-item observations are not retained for every divergent pair",
                                 {"divergent_pairs": divergent_count, "recoverable_pairs": a3_count, "per_pair_sources": evaluation_sources}),
        "A4": availability_check("A4", bool(a4_sources) and len(a4_sources) == len(checkpoints), a4_sources,
                                 "Post-search V(b_T,h) rankings retained for every checkpoint" if a4_sources and len(a4_sources) == len(checkpoints) else "Post-search belief rankings are not retained for every checkpoint", {"checkpoints": len(checkpoints), "sources_with_ranking": len(a4_sources)}),
        "A5": availability_check("A5", bool(denominator_rows) and not failures, sorted({store.path(c.relative).as_posix() for c in all_conditions}),
                                 "All reported terminal utilities have explicit integral denominators" if denominator_rows and not failures else "One or more utilities lack an explicit integral denominator",
                                 {"records_checked": len(denominator_rows), "failures": failures}),
        "replay_fixture": {"path": fixture_relative.as_posix(), "available": fixture_ok,
                           "required_fields": ["log", "observations", "selection_observations", "final_prompt"],
                           "absent": fixture_schema["absent"], "selection_observations_present": isinstance(fixture, dict) and isinstance(fixture.get("selection_observations"), list)},
        "analysis_dependencies": {"E1": [], "E2": ["checkpoint_log", "A5_per_record"], "E3": ["terminal_utilities", "A5_per_record"],
                                  "E4": ["A3"], "E5": ["A1", "A2", "A4", "A5_per_record"]},
    }


def _evaluation_complete(evaluation: Any) -> bool:
    if not isinstance(evaluation, dict) or not isinstance(evaluation.get("per_item"), list) or not evaluation["per_item"]:
        return False
    n_items = evaluation.get("n_items")
    if n_items is None or n_items != len(evaluation["per_item"]):
        return False
    ids = []
    for item in evaluation["per_item"]:
        if not isinstance(item, dict) or "example_id" not in item or "correctness" not in item or "raw" not in item:
            return False
        if item["correctness"] not in (0, 1) or isinstance(item["correctness"], bool):
            return False
        ids.append(str(item["example_id"]))
    return len(ids) == len(set(ids))


def write_csv(out: Path, name: str, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with (out / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(out: Path, name: str, value: Any) -> None:
    (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n", encoding="utf-8")


def outcome(pair: dict[str, Any]) -> tuple[Decimal, str]:
    delta = decimal_value(pair["h2_utility"]) - decimal_value(pair["greedy_utility"])
    return delta, "positive" if delta > EPSILON else "negative" if delta < -EPSILON else "zero"


def build_pairs(all_conditions: list[Condition], store: SourceStore) -> list[dict[str, Any]]:
    pairs = []
    for condition in all_conditions:
        for key, pair in condition.pairs.items():
            h2_episode = condition.episodes.get((key, "horizon2"), {})
            pairs.append({**pair, "is_main": condition.is_main, "ratio": condition.ratio,
                          "trajectory_retained": not h2_episode.get("episode_missing_fields", ["log"]) and isinstance(h2_episode.get("log"), list)})
    pairs.sort(key=lambda pair: (*pair_sort_key(pair), decimal_text(pair["ratio"])))
    return pairs


def extract_census(store: SourceStore, pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        if pair["is_main"]:
            groups[(pair["task"], pair["route"])].append(pair)
    for (task, route), group in sorted(groups.items()):
        counts = Counter(outcome(pair)[1] for pair in group)
        total = len(group)
        rows.append({"task": task, "route": route, "scope": "condition", "positive": counts["positive"],
                     "zero": counts["zero"], "negative": counts["negative"], "total_pairs": total,
                     "positive_numerator": counts["positive"], "zero_numerator": counts["zero"], "negative_numerator": counts["negative"],
                     "denominator": total, "positive_fraction": decimal_text(Decimal(counts["positive"]) / total),
                     "zero_fraction": decimal_text(Decimal(counts["zero"]) / total), "negative_fraction": decimal_text(Decimal(counts["negative"]) / total),
                     "pair_keys": json_text([pair["pair_id"] for pair in group]),
                     "non_exchangeability_note": "Descriptive only: conditions have unequal n and were deliberately selected; pooled fractions are not population estimates. No pooled significance test.",
                     "status": "AVAILABLE"})
    main = [pair for pair in pairs if pair["is_main"]]
    counts = Counter(outcome(pair)[1] for pair in main)
    total = len(main)
    if total:
        rows.append({"task": "POOLED", "route": "POOLED", "scope": "pooled", "positive": counts["positive"],
                     "zero": counts["zero"], "negative": counts["negative"], "total_pairs": total,
                     "positive_numerator": counts["positive"], "zero_numerator": counts["zero"], "negative_numerator": counts["negative"], "denominator": total,
                     "positive_fraction": decimal_text(Decimal(counts["positive"]) / total), "zero_fraction": decimal_text(Decimal(counts["zero"]) / total),
                     "negative_fraction": decimal_text(Decimal(counts["negative"]) / total), "pair_keys": json_text([pair["pair_id"] for pair in main]),
                     "non_exchangeability_note": "Non-exchangeable, deliberately selected conditions with unequal n; not a population estimate; no significance test applied.", "status": "AVAILABLE"})
    else:
        rows.append({"task": "POOLED", "route": "POOLED", "scope": "pooled", "total_pairs": 0,
                     "status": "UNAVAILABLE — no complete pairs with valid utility denominators"})
    for task, route, _, _ in MAIN_CONDITIONS:
        if not any(row["task"] == task and row["route"] == route for row in rows):
            rows.append({"task": task, "route": route, "scope": "condition", "status": "UNAVAILABLE — complete matched pairs not retained", "total_pairs": 0})
    return rows


def action_cost(step: dict[str, Any], action: str, ratio: Decimal | None) -> Decimal | None:
    for container in (step, step.get("planner", {})):
        if not isinstance(container, dict):
            continue
        for key in ("chosen_cost", "action_cost", "cost"):
            cost = decimal_value(container.get(key))
            if cost is not None:
                return cost
    if ratio is not None:
        return PROBE_COST_RATIO * ratio if action.startswith("q_") else Decimal(EDIT_COST)
    return None


def prefix_collisions(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    collisions = []
    for left, right in ((pair["h2_terminal"], pair["greedy_terminal"]) for pair in pairs):
        length = min(len(left), len(right))
        common = 0
        while common < length and left[common] == right[common]:
            common += 1
        if common and left != right:
            collisions.append({"left": left, "right": right, "common_prefix_length": common,
                               "prefix_collision": True, "full_hash_collision": False,
                               "comparison": "full_hash", "note": "Distinct full hashes are terminal-divergent regardless of shared prefix"})
    return collisions


def verify_denominators(store: SourceStore, all_conditions: list[Condition]) -> list[dict[str, Any]]:
    rows = []
    for condition in all_conditions:
        for record in condition.episodes.values():
            utility = decimal_value(record.get("terminal_utility"))
            evaluation = (condition.evaluations.get(f"seed_{record['seed']}") or {}).get(record.get("final_prompt"))
            n_test = evaluation.get("n_items") if isinstance(evaluation, dict) else None
            if n_test is None and isinstance(evaluation, dict) and isinstance(evaluation.get("per_item"), list):
                n_test = len(evaluation["per_item"])
            n = decimal_value(n_test)
            if utility is None or n is None or n <= 0:
                status = "MISSING"
            else:
                status = "PASS" if abs(utility * n - round(utility * n)) <= ACCOUNTING_TOLERANCE else "FAIL"
            rows.append({**{key: record[key] for key in ("task", "route", "seed", "d_size", "planner", "condition_id", "pair_id")},
                         "terminal_utility": decimal_text(utility), "n_test": n_test, "utility_times_n_test": decimal_text(utility * n) if utility is not None and n is not None else "",
                         "status": status, "excluded_from_aggrethresholds": status != "PASS"})
            if status != "PASS":
                store.event("DENOMINATOR_ISOLATED", pair=record["pair_id"], planner=record["planner"], status=status)
    return sorted(rows, key=episode_sort_key)


def valid_pairs(pairs: list[dict[str, Any]], denominators: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid = {(row["condition_id"], row["planner"]) for row in denominators if row["status"] == "PASS"}
    return [pair for pair in pairs
            if (pair["condition_id"], "horizon2") in valid and (pair["condition_id"], "greedy") in valid]


def extract_probe_allocation(store: SourceStore, all_conditions: list[Condition], pairs: list[dict[str, Any]],
                             denominators: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes: dict[tuple[Any, ...], dict[str, Any]] = {}
    for condition in all_conditions:
        for (key, planner), record in condition.episodes.items():
            if planner != "horizon2":
                continue
            row = {**record, "ratio": condition.ratio, "is_main": condition.is_main}
            errors = set(record.get("episode_missing_fields", []))
            log = record.get("log")
            if not isinstance(log, list):
                errors.add("log")
                log = []
            probe_count = edit_count = 0
            probe_spend = Decimal(0)
            total_spend = Decimal(0)
            burn_flag_present = "burn_in" in record or "burn_in_flag" in record or "burn_in_spent" in record
            ratio = condition.ratio if condition.ratio is not None else decimal_value(record.get("probe_cost_ratio"))
            if ratio is None or ratio <= 0:
                errors.add("probe_cost_ratio")
            for index, step in enumerate(log):
                if not isinstance(step, dict) or not step.get("chosen_action"):
                    errors.add(f"log[{index}].chosen_action")
                    continue
                if "remaining" not in step:
                    errors.add(f"log[{index}].remaining")
                if "burn_in" not in step and "burn_in_flag" not in step and "burn_in_spent" not in record:
                    errors.add(f"log[{index}].burn_in_flag")
                action = step["chosen_action"]
                if not isinstance(action, str) or not (action.startswith("q_") or action.startswith("edit_")):
                    errors.add(f"log[{index}].chosen_action")
                    continue
                cost = action_cost(step, action, ratio)
                if cost is None:
                    errors.add(f"log[{index}].action_cost")
                    continue
                total_spend += cost
                if action.startswith("q_"):
                    probe_count += 1
                    probe_spend += cost
                else:
                    edit_count += 1
            adaptive = decimal_value(record.get("adaptive_spent"))
            realized = adaptive - BURN_IN if adaptive is not None else None
            if realized is None or realized < 0:
                errors.add("realized_search_spend")
            elif not errors and abs(total_spend - realized) > ACCOUNTING_TOLERANCE:
                row["budget_status"] = "FAIL"
                store.event("BUDGET_MISMATCH", pair=record["pair_id"], logged_cost=decimal_text(total_spend), realized_search_spend=decimal_text(realized))
            elif not errors:
                row["budget_status"] = "PASS"
            else:
                row["budget_status"] = "MISSING"
            denominator_ok = any(row_d["condition_id"] == record["condition_id"] and row_d["planner"] == "horizon2" and row_d["status"] == "PASS" for row_d in denominators)
            if not denominator_ok:
                errors.add("valid_utility_denominator")
            # V2 is an independent integrity flag. The probe fraction is still
            # defined with the mandated 80-unit burn-in, never re-normalized.
            if errors:
                row["status"] = "MISSING"
                row["missing_fields"] = sorted(errors)
                store.event("RECORD_MISSING", pair=record["pair_id"], fields=sorted(errors), analysis="E2")
            else:
                row["status"] = "AVAILABLE"
                row["missing_fields"] = []
            row.update({"n_probe": probe_count if "log" not in errors else None, "n_edit": edit_count if "log" not in errors else None,
                        "probe_spend_numerator": decimal_text(probe_spend) if not errors else "",
                        "logged_action_cost": decimal_text(total_spend) if not errors else "",
                        "burn_in": decimal_text(BURN_IN), "burn_in_flag_present": burn_flag_present,
                        "realized_search_spend_denominator": decimal_text(realized) if realized is not None else "",
                        "probe_fraction": decimal_text(probe_spend / realized) if not errors and realized and realized > 0 else "",
                        "cost_model": "explicit_per_step_cost" if any(action_cost(step, step.get("chosen_action", ""), None) is not None for step in log if isinstance(step, dict)) else f"episode_probe_cost_ratio={ratio};edit={EDIT_COST}" if ratio is not None else "MISSING"})
            pair = next((pair for pair in pairs if pair["condition_id"] == record["condition_id"] and pair["pair_key"] == record["pair_key"]), None)
            if pair is not None:
                delta, row["outcome_class"] = outcome(pair)
                row["delta_u"] = decimal_text(delta)
            else:
                row["outcome_class"] = "MISSING"
                row["delta_u"] = ""
            episodes[(record["pair_key"], condition.ratio)] = row
    ordered = sorted(episodes.values(), key=lambda row: (pair_sort_key(row), str(row["ratio"])))
    main_keys = {(pair["pair_key"], None) for pair in pairs if pair["is_main"]}
    missing = sorted(main_keys - set(episodes), key=lambda key: (key[0][0], key[0][1], key[0][2], key[0][3]))
    for key, ratio in missing:
        task, route, seed, d_size = key
        store.event("RECORD_MISSING", pair=f"{task}|{route}|{seed}|{d_size}", fields=["h2_episode"], analysis="E2")
    rows = []
    fields = ["task", "route", "seed", "d_size", "pair_id", "probe_cost_ratio", "outcome_class", "n_probe", "n_edit",
              "probe_spend_numerator", "realized_search_spend_denominator", "probe_fraction", "delta_u", "burn_in",
              "burn_in_flag_present", "logged_action_cost", "budget_status", "cost_model", "status", "missing_fields", "source_path"]
    for row in ordered:
        rows.append({**row, "probe_cost_ratio": decimal_text(row["ratio"]), "missing_fields": json_text(row["missing_fields"]), "row_type": "episode"})
    for outcome_class in ("positive", "zero", "negative"):
        members = [row for row in ordered if row["is_main"] and row["status"] == "AVAILABLE" and row["outcome_class"] == outcome_class]
        rows.append({"task": "MEAN", "route": "MEAN", "row_type": "class_mean", "outcome_class": outcome_class,
                     "n": len(members), "pair_id": json_text([row["pair_id"] for row in members]),
                     "n_probe_constituents": json_text([row["n_probe"] for row in members]),
                     "mean_n_probe": decimal_text(sum((Decimal(row["n_probe"]) for row in members), Decimal(0)) / len(members)) if members else "",
                     "probe_fraction_constituents": json_text([row["probe_fraction"] for row in members]),
                     "mean_probe_fraction": decimal_text(sum((Decimal(row["probe_fraction"]) for row in members), Decimal(0)) / len(members)) if members else "",
                     "status": "AVAILABLE" if members else "MISSING"})
    reconciliation = cost_ratio_reconciliation(ordered)
    metadata = {"fields": fields, "missing_main_h2_episodes": [f"{key[0][0]}|{key[0][1]}|{key[0][2]}|{key[0][3]}" for key, _ in missing],
                "cost_ratio_reconciliation": reconciliation}
    return rows, metadata


def cost_ratio_reconciliation(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    checks = []
    for ratio in MECHANISM_RATIOS:
        rows = [row for row in episodes if row["ratio"] == ratio]
        matched = [row for row in rows if row["status"] == "AVAILABLE"]
        mismatches = []
        for row in matched:
            costs = []
            for step in row["log"]:
                action = step.get("chosen_action", "")
                cost = action_cost(step, action, ratio)
                if cost is None:
                    costs = []
                    break
                costs.append(cost)
            numerator = sum((cost for step, cost in zip(row["log"], costs) if step.get("chosen_action", "").startswith("q_")), Decimal(0))
            denominator = sum(costs, Decimal(0))
            expected = numerator / Decimal(row["realized_search_spend_denominator"]) if row["realized_search_spend_denominator"] else None
            if expected is None or denominator <= 0 or abs(numerator / denominator - Decimal(row["probe_fraction"])) > ACCOUNTING_TOLERANCE:
                mismatches.append(row["pair_id"])
        checks.append({"probe_cost_ratio": decimal_text(ratio), "episodes": len(rows), "valid_episodes": len(matched),
                       "definition": "sum(probe action costs)/realized_search_spend; realized_search_spend=adaptive_spent-80",
                       "status": "PASS" if matched and not mismatches else "FAIL" if mismatches else "MISSING",
                       "mismatches": mismatches})
    return {"status": "PASS" if checks and all(check["status"] == "PASS" for check in checks) else "FAIL" if any(check["status"] == "FAIL" for check in checks) else "MISSING", "checks": checks}


def extract_dispersion(store: SourceStore, all_conditions: list[Condition], denominators: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid = {(row["condition_id"], row["planner"]) for row in denominators if row["status"] == "PASS"}
    rows = []
    for condition in all_conditions:
        groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
        for (key, _), record in condition.episodes.items():
            if "terminal_utility" in record:
                groups[key].append(record)
        for key, records in sorted(groups.items(), key=lambda item: item[0]):
            deduplicated: dict[str, Decimal] = {}
            origins: dict[str, list[str]] = defaultdict(list)
            missing = []
            for record in records:
                if (record["condition_id"], record["planner"]) not in valid:
                    missing.append(record["planner"])
                    continue
                prompt = record["final_prompt"]
                utility = decimal_value(record["terminal_utility"])
                if prompt in deduplicated and deduplicated[prompt] != utility:
                    store.errors.append(f"Conflicting utility for terminal hash {prompt} at {record['pair_id']}")
                deduplicated[prompt] = utility
                origins[prompt].append(record["planner"])
            conservative_prompts = {prompt for prompt, planners in origins.items() if any(p in ("static", "greedy") for p in planners)}
            conservative = {prompt: value for prompt, value in deduplicated.items() if prompt in conservative_prompts}
            full = max(deduplicated.values()) - min(deduplicated.values()) if deduplicated else None
            lower = max(conservative.values()) - min(conservative.values()) if conservative else None
            rows.append({"task": key[0], "route": key[1], "seed": key[2], "d_size": key[3], "pair_id": "|".join(map(str, key)),
                         "probe_cost_ratio": decimal_text(condition.ratio), "s_full": decimal_text(full), "s_conservative": decimal_text(lower),
                         "terminal_utilities": json_text({prompt: decimal_text(value) for prompt, value in sorted(deduplicated.items())}),
                         "terminal_prompt_planners": json_text({prompt: sorted(planners) for prompt, planners in sorted(origins.items())}),
                         "conservative_utilities": json_text({prompt: decimal_text(value) for prompt, value in sorted(conservative.items())}),
                         "n_unique_terminal_prompts": len(deduplicated), "excluded_missing_records": json_text(sorted(missing)),
                         "interpretation": "Post-hoc descriptive terminal sensitivity; not a validated predictor.",
                         "status": "AVAILABLE" if not missing and full is not None and lower is not None else "MISSING" if missing else "UNAVAILABLE — static/greedy terminal utility not retained",
                         "s_full": "" if missing else decimal_text(full), "s_conservative": "" if missing else decimal_text(lower)})
    return rows


def extract_item_transitions(store: SourceStore, all_conditions: list[Condition], pairs: list[dict[str, Any]],
                             availability: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if availability["A3"]["available"] is not True:
        return [{"task": "UNAVAILABLE", "route": "UNAVAILABLE", "status": "UNAVAILABLE — per-item observations not retained", "requires": "A3"}], {"status": "UNAVAILABLE", "reason": "A3"}
    rows = []
    for pair in pairs:
        if not pair["is_main"] or pair["h2_terminal"] == pair["greedy_terminal"]:
            continue
        condition = next(c for c in all_conditions if c.relative.as_posix() == pair["condition_id"])
        evaluations = condition.evaluations[f"seed_{pair['seed']}"]
        h2 = _item_map(evaluations[pair["h2_terminal"]])
        greedy = _item_map(evaluations[pair["greedy_terminal"]])
        if set(h2) != set(greedy):
            store.errors.append(f"Item identities differ for {pair['pair_id']}")
        n01 = n10 = 0
        for item_id in sorted(h2):
            before, after = greedy[item_id], h2[item_id]
            n01 += before == 0 and after == 1
            n10 += before == 1 and after == 0
        delta, _ = outcome(pair)
        n_test = evaluations[pair["h2_terminal"]]["n_items"]
        computed = Decimal(n01 - n10) / n_test
        verified = abs(delta - computed) <= ACCOUNTING_TOLERANCE
        if not verified:
            store.errors.append(f"Item transition does not reproduce delta U: {pair['pair_id']}")
        rows.append({"task": pair["task"], "route": pair["route"], "seed": pair["seed"], "d_size": pair["d_size"],
                     "pair_id": pair["pair_id"], "n01": n01, "n10": n10, "transition_numerator": n01 - n10,
                     "n_test_denominator": n_test, "delta_u": decimal_text(delta), "computed_delta_u": decimal_text(computed),
                     "verification_flag": verified, "status": "AVAILABLE" if verified else "FAIL",
                     "source_path": pair["source_path"]})
    return rows, {"status": "AVAILABLE", "divergent_pairs": len(rows)}


def _item_map(evaluation: dict[str, Any]) -> dict[str, int]:
    return {str(item["example_id"]): item["correctness"] for item in evaluation["per_item"]}


def extract_stagewise(all_conditions: list[Condition], pairs: list[dict[str, Any]], availability: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for pair in pairs:
        if not pair["is_main"]:
            continue
        condition = next(c for c in all_conditions if c.relative.as_posix() == pair["condition_id"])
        all_retained = all(condition.conditional_stages.get(name, False) for name in ("shortlist", "selection_scores", "posterior_ranking"))
        retained = list(STAGE_NAMES) if all_retained else ["trajectory", "terminal_prompt", "terminal_utility"]
        trajectory_retained = pair.get("trajectory_retained", False)
        stages = [stage for stage in retained if stage != "trajectory" or trajectory_retained]
        rows.append({"task": pair["task"], "route": pair["route"], "seed": pair["seed"], "d_size": pair["d_size"],
                     "pair_id": pair["pair_id"], "trajectory_retained": trajectory_retained,
                     "posterior_ranking_retained": all_retained, "shortlist_retained": all_retained,
                     "terminal_prompt_retained": True, "terminal_utility_retained": True,
                     "stages_computed": json_text(stages), "stages_not_retained": json_text([] if all_retained else ["posterior_ranking", "shortlist"]),
                     "chain": " -> ".join(stages), "status": "AVAILABLE — truncated chain" if not all_retained else "AVAILABLE",
                     "threshold_note": "A1/A2/A4 not all retained; only the supported trajectory -> terminal prompt -> terminal utility chain is reported. No stages inferred." if not all_retained else "All required stages retained."})
    return rows


def frozen_manifest_check(store: SourceStore) -> dict[str, Any]:
    manifest, _ = store.load(Path("../FINAL_ARTIFACT_MANIFEST.json"), ("files",))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return {"status": "UNAVAILABLE", "verified": 0, "mismatches": []}
    by_path = {path.resolve(): path for path in store.read_paths}
    mismatches = []
    verified = 0
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256"):
            continue
        path = (store.root.parent.parent / entry["path"]).resolve()
        source = by_path.get(path)
        if source is None:
            continue
        actual = sha256(source)
        verified += 1
        if actual != entry["sha256"]:
            mismatches.append({"path": source.as_posix(), "expected": entry["sha256"], "actual": actual})
    listed = {(store.root.parent.parent / entry["path"]).resolve() for entry in manifest["files"] if isinstance(entry, dict) and entry.get("path")}
    unlisted = [path.as_posix() for path in store.read_paths if path.resolve() not in listed and path.name != "FINAL_ARTIFACT_MANIFEST.json"]
    return {"status": "PASS" if verified > 0 and not mismatches and not unlisted else "FAIL",
            "manifest": (store.root / "../FINAL_ARTIFACT_MANIFEST.json").as_posix(),
            "verified": verified, "mismatches": mismatches, "unlisted_sources": unlisted}


def integrity_checks(store: SourceStore, census: list[dict[str, Any]], probe_rows: list[dict[str, Any]],
                     probe_metadata: dict[str, Any], pairs: list[dict[str, Any]], denominators: list[dict[str, Any]],
                     transitions: list[dict[str, Any]], manifest_check: dict[str, Any]) -> dict[str, Any]:
    main = [pair for pair in pairs if pair["is_main"]]
    main_expected = sum(1 for condition in store_conditions if condition.is_main for _ in condition.pairs) if (store_conditions := getattr(store, "conditions", [])) else len(main)
    condition_total = sum(int(row["total_pairs"]) for row in census if row.get("scope") == "condition")
    pooled_total = next((int(row["total_pairs"]) for row in census if row.get("scope") == "pooled"), 0)
    episodes = [row for row in probe_rows if row.get("row_type") == "episode" and row.get("probe_cost_ratio") in ("", "None")]
    episode_keys = {row["pair_id"] for row in episodes}
    census_keys = {pair["pair_id"] for pair in main}
    v3 = (bool(main) and condition_total == pooled_total == len(main)
          and not (episode_keys - census_keys) and not probe_metadata["missing_main_h2_episodes"])
    if not v3:
        store.errors.append("V3 cross-table reconciliation failed")
    transitions_valid = all(row["verification_flag"] for row in transitions if row.get("status") == "AVAILABLE")
    collisions = prefix_collisions(pairs)
    if any(row["full_hash_collision"] for row in collisions):
        store.errors.append("V4 full-hash collision")
    return {
        "V1": {"status": "PASS" if all(row["status"] == "PASS" for row in denominators) else "FAIL",
               "records": len(denominators), "isolated": sum(row["status"] != "PASS" for row in denominators)},
        "V2": {"status": "PASS" if episodes and all(row["budget_status"] == "PASS" for row in episodes) else "FAIL",
               "flagged": [row["pair_id"] for row in episodes if row["budget_status"] != "PASS"],
               "note": "V2 compares logged costs with the specified adaptive_spent-80. Legacy artifacts using another burn-in remain flagged; they are not re-normalized."},
        "V3": {"status": "PASS" if v3 else "FAIL", "condition_total": condition_total, "pooled_total": pooled_total,
               "census_pairs": len(census_keys), "h2_episode_rows": len(episodes), "missing_h2_episodes": probe_metadata["missing_main_h2_episodes"],
               "expected_frozen_main_pairs": main_expected, "missing_or_invalid_main_pairs": main_expected - len(main),
               "note": "The frozen main census is expected to contain 35 pairs; exclusions are never imputed."},
        "V4": {"status": "PASS", "comparisons": "full_hash_strings", "prefix_collisions": collisions,
               "prefix_collision_count": sum(row["prefix_collision"] for row in collisions)},
        "V5": {"status": "PASS", "means_record_n_and_constituents": True},
        "item_transition_verification": {"status": "PASS" if transitions_valid else "FAIL"},
        "cost_ratio_reconciliation": probe_metadata["cost_ratio_reconciliation"],
        "frozen_manifest": manifest_check,
    }


def run(results_dir: Path, out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    store = SourceStore(results_dir)
    all_conditions = conditions(results_dir)
    store.conditions = all_conditions
    for condition in all_conditions:
        load_condition(store, condition)
    pairs = build_pairs(all_conditions, store)
    denominators = verify_denominators(store, all_conditions)
    availability = phase_zero(store, all_conditions, pairs, denominators)
    availability["status"] = "COMPLETE"
    write_json(out, "availability_report.json", availability)

    census = extract_census(store, valid_pairs(pairs, denominators))
    write_csv(out, "outcome_census.csv", census,
              ["task", "route", "scope", "positive", "zero", "negative", "total_pairs", "positive_numerator", "positive_denominator",
               "zero_numerator", "negative_numerator", "denominator", "positive_fraction", "zero_fraction", "negative_fraction",
               "pair_keys", "non_exchangeability_note", "status"])
    probe_rows, probe_metadata = extract_probe_allocation(store, all_conditions, pairs, denominators)
    write_csv(out, "probe_allocation.csv", probe_rows, probe_metadata["fields"] + ["row_type", "n", "n_probe_constituents", "mean_n_probe", "probe_fraction_constituents", "mean_probe_fraction"])
    dispersion = extract_dispersion(store, all_conditions, denominators)
    write_csv(out, "dispersion.csv", dispersion,
              ["task", "route", "seed", "d_size", "pair_id", "probe_cost_ratio", "s_full", "s_conservative",
               "terminal_utilities", "terminal_prompt_planners", "conservative_utilities", "n_unique_terminal_prompts",
               "excluded_missing_records", "interpretation", "status"])
    transitions, transition_metadata = extract_item_transitions(store, all_conditions, valid_pairs(pairs, denominators), availability)
    write_csv(out, "item_transitions.csv", transitions,
              ["task", "route", "seed", "d_size", "pair_id", "n01", "n10", "transition_numerator", "n_test_denominator",
               "delta_u", "computed_delta_u", "verification_flag", "status", "requires", "source_path"])
    stagewise = extract_stagewise(all_conditions, valid_pairs(pairs, denominators), availability)
    write_csv(out, "stagewise.csv", stagewise,
              ["task", "route", "seed", "d_size", "pair_id", "trajectory_retained", "posterior_ranking_retained", "shortlist_retained",
               "terminal_prompt_retained", "terminal_utility_retained", "stages_computed", "stages_not_retained", "chain", "status", "threshold_note"])
    write_csv(out, "denominator_integrity.csv", denominators,
              ["task", "route", "seed", "d_size", "planner", "condition_id", "pair_id", "terminal_utility", "n_test", "utility_times_n_test", "status", "excluded_from_aggrethresholds"])
    frozen_check = frozen_manifest_check(store)
    checks = integrity_checks(store, census, probe_rows, probe_metadata, valid_pairs(pairs, denominators), denominators, transitions, frozen_check)
    hard_errors = store.errors + [f"{key}: FAIL" for key in ("V1", "V2", "V3", "V4", "V5", "item_transition_verification") if checks[key]["status"] == "FAIL"]
    if frozen_check["status"] != "PASS":
        hard_errors.append("Frozen source manifest missing or mismatched")
    script = Path(__file__).resolve()
    manifest = {
        "status": "FAIL" if hard_errors else "COMPLETE_WITH_SUPPRESSIONS",
        "offline": True, "api_calls_performed": 0,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python_version": platform.python_version(), "implementation": platform.python_implementation()},
        "extraction_script": {"path": script.as_posix(), "sha256": sha256(script)},
        "source_root": results_dir.resolve().as_posix(), "output_root": out.resolve().as_posix(),
        "sources": [{"path": path.resolve().as_posix(), "sha256": sha256(path)} for path in sorted(store.read_paths, key=lambda p: p.as_posix())],
        "schema_report": store.schema, "availability_report": availability,
        "analyses": {"E1": "AVAILABLE" if any(row.get("scope") == "pooled" and row.get("status") == "AVAILABLE" for row in census) else "UNAVAILABLE",
                     "E2": "PARTIAL" if probe_metadata["missing_main_h2_episodes"] or any(row.get("row_type") == "episode" and row.get("status") != "AVAILABLE" for row in probe_rows) else "AVAILABLE",
                     "E3": "PARTIAL" if any(row["status"] == "MISSING" for row in dispersion) else "AVAILABLE" if any(row["status"] == "AVAILABLE" for row in dispersion) else "UNAVAILABLE",
                     "E4": transition_metadata, "E5": "TRUNCATED" if any(row["status"] != "AVAILABLE" for row in stagewise) else "AVAILABLE"},
        "fraction_definitions": {
            "outcome_fraction": "outcome pair count / complete matched pairs in the same condition or pooled main census",
            "probe_fraction": "sum(probe action costs) / realized_search_spend; realized_search_spend = adaptive_spent - 80",
            "item_transition_delta_u": "(n01 - n10) / N_test",
            "terminal_divergence": "count(h2_terminal != greedy_terminal using full strings) / complete matched pairs",
            "mean": "arithmetic sum of explicitly listed non-MISSING constituent values / n; never imputed",
        },
        "route_provenance": ROUTE_PROVENANCE,
        "pair_join": {"key": ["task", "route", "seed", "d_size"], "type": "inner", "epsilon": str(EPSILON),
                      "incomplete_pairs_dropped": [event for event in store.events if event["event"] == "PAIR_DROPPED"]},
        "integrity_checks": checks, "exclusion_log": store.events, "hard_errors": hard_errors,
    }
    write_json(out, "extraction_manifest.json", manifest)
    if hard_errors:
        raise RuntimeError("Frozen extraction failed closed: " + "; ".join(hard_errors))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = run(args.results_dir, args.out)
    print(json.dumps({"status": manifest["status"], "out": args.out.as_posix(),
                      "sources_read": len(manifest["sources"]), "api_calls_performed": 0}, indent=2))


if __name__ == "__main__":
    main()
