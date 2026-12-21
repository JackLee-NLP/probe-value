from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "analyze_finalization_mechanism",
    Path(__file__).parents[1] / "scripts" / "analyze_finalization_mechanism.py",
)
analysis = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analysis
assert SPEC.loader is not None
SPEC.loader.exec_module(analysis)


def arm(actions, ranking, shortlist, terminal, utility, calls):
    return {
        "actions": actions,
        "posterior_ranking": ranking,
        "v0_policy_ranking": ranking,
        "shortlist": shortlist,
        "selection_scores": {h: 0.5 for h in shortlist},
        "terminal_prompt": terminal,
        "terminal_utility": utility,
        "search_calls": calls,
    }


def test_stage_comparison_preserves_all_four_stages():
    greedy = arm(["edit_V"], ["a", "b"], ["a", "b"], "a", 0.5, 20)
    h2 = arm(["q_pair"], ["b", "a"], ["b", "a"], "b", 0.75, 40)
    result = analysis.compare(greedy, h2)
    assert result["trajectory_divergence"]
    assert result["posterior_ranking_divergence"]
    assert result["shortlist_divergence"]
    assert result["terminal_prompt_divergence"]
    assert result["terminal_utility_delta"] == "0.25"
    assert result["search_call_difference_h2_minus_greedy"] == 20


def test_selection_ids_are_deterministic():
    ids = [str(index) for index in range(60)]
    assert analysis.selection_ids(11, ids, 20) == analysis.selection_ids(11, ids, 20)
    assert len(set(analysis.selection_ids(11, ids, 20))) == 20


def test_local_ifbench_reader_does_not_require_huggingface(tmp_path):
    path = tmp_path / "ifbench.jsonl"
    path.write_text('{"key": 1, "prompt": "p", "instruction_id_list": ["family"], "kwargs": {}}\n', encoding="utf-8")
    records = analysis.local_records("ifbench", path)
    assert records[0]["id"] == "1"
    assert records[0]["instruction_family"] == "family"
