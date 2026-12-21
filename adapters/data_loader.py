"""Local GSM8K and IFBench dataset loaders."""

import json
import re
from pathlib import Path

from probe_then_edit import DatasetPartitioner


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GSM8K_PATH = DATA_DIR / "gsm8k_test.json"
GSM8K_GROUP_SIZE = 5  # group 5 problems per synthetic group


def _extract_gsm8k_answer(answer_str: str) -> str:
    """GSM8K answers have format '... #### 42'. Extract the numeric."""
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer_str)
    if m:
        return m.group(1).replace(",", "").strip()
    # Fallback: last number in string
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", answer_str)
    return nums[-1].replace(",", "").strip() if nums else ""


def load_gsm8k(path: Path = GSM8K_PATH) -> list[dict]:
    """Load GSM8K train split (7473 problems).

    Note: the Threshold uses the train split because the test split (1319 problems)
    cannot support the 1200-record partition sizes used by build_splits.
    For Threshold purposes this is acceptable: we measure *relative* difference
    between planners, not absolute performance on the held-out test set.
    A main-track experiment would use the proper train/test split with
    smaller partition sizes (e.g., 100/100/200/100/100/200).
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen GSM8K data is required at {path}; automatic downloads are disabled."
        )
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    return records


# --- IFBench -------------------------------------------------------------
IFBENCH_PATH = DATA_DIR.parent / "IFBench" / "data" / "IFBench_test.jsonl"


def load_ifbench(path: Path = IFBENCH_PATH) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            records.append({
                "id": str(item["key"]), "question": item["prompt"],
                "answer": "", "instruction_id_list": item["instruction_id_list"],
                "kwargs": item["kwargs"],
                "instruction_family": item["instruction_id_list"][0],
            })
    return records


# --- Shared partitioner --------------------------------------------------
def build_splits(records: list[dict], task: str = "gsm8k",
                 seed: int = 11) -> dict[str, list[dict]]:
    if task not in {"gsm8k", "ifbench"}:
        raise ValueError(f"Unsupported task: {task}")
    group_key = "instruction_family" if task == "ifbench" else "supporting_document_combination"
    p = DatasetPartitioner(task=task, group_key=group_key)
    sizes = (
        {"D_source": 30, "D_H1": 30, "D_search": 100,
         "D_select": 60, "D_mechanism": 30, "D_test": 50}
        if task == "ifbench" else
        {"D_source": 150, "D_H1": 150, "D_search": 300,
         "D_select": 150, "D_mechanism": 150, "D_test": 300}
    )
    return p.partition(records, sizes=sizes, seed=seed)


# --- GSM8K-specific scoring ---------------------------------------------
def _normalize_numeric(s: str) -> str:
    """Normalize numeric strings for comparison."""
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    s = s.rstrip(".")
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return str(f)
    except (ValueError, OverflowError):
        return s.lower()


def score_gsm8k(raw_output: str, gold: str) -> tuple[int, int, str]:
    """Return (correctness, format_ok, parse_status)."""
    if not raw_output or not raw_output.strip():
        return 0, 0, "unparseable"

    # Strip reasoning tags if present
    cleaned = re.sub(r"<thought>.*?</thought>", "", raw_output, flags=re.DOTALL)

    # Try "Answer: X" pattern first
    m = re.search(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", cleaned,
                 re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().split("\n")[0].strip()
        if _normalize_numeric(candidate) == _normalize_numeric(gold):
            return 1, 1, "ok"
        return 0, 1, "ok"

    # Fallback: last number in the output
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", cleaned)
    if nums:
        if _normalize_numeric(nums[-1]) == _normalize_numeric(gold):
            return 1, 1, "ok"
        return 0, 1, "ok"

    return 0, 0, "unparseable"