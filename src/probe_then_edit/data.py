"""Group-disjoint dataset partitioner."""

from dataclasses import dataclass
import hashlib
import random


@dataclass
class SplitManifest:
    source_dataset_id: str
    group_id: str
    split_hash: str
    partition: str


class DatasetPartitioner:
    """Group-disjoint partitioner with task-specific group key validation."""

    EXPECTED_GROUP_KEYS = {
        "hotpotqa": "supporting_document_combination",
        "ifbench": "instruction_family",
        "gsm8k": "supporting_document_combination",   # ← GSM8K added
    }

    def __init__(self, task, group_key):
        expected = self.EXPECTED_GROUP_KEYS.get(task)
        if expected is None:
            raise ValueError(
                f"unknown task {task!r}. "
                f"Valid tasks: {list(self.EXPECTED_GROUP_KEYS.keys())}"
            )
        if expected != group_key:
            raise ValueError(
                f"invalid group key for task={task!r}: "
                f"got {group_key!r}, expected {expected!r}"
            )
        self.task = task
        self.group_key = group_key

    def partition(self, records, sizes, seed):
        """Group-disjoint partition into sizes dict.

        Groups are shuffled and consumed whole. A split may slightly
        overshoot its target size (by at most max group size - 1).
        This is acceptable for Threshold purposes; a confirmatory run should
        verify exact sizes.
        """
        groups = {}
        for r in records:
            groups.setdefault(r[self.group_key], []).append(r)

        ids = sorted(groups)
        random.Random(seed).shuffle(ids)

        out = {k: [] for k in sizes}
        for split, n in sizes.items():
            while len(out[split]) < n and ids:
                out[split].extend(groups[ids.pop()])
        return out

    @staticmethod
    def manifest_for(records, partition):
        """Generate split manifests. Uses record['id'] as group_id."""
        return [
            SplitManifest(
                source_dataset_id=r.get("source_dataset_id", ""),
                group_id=r.get("id", r.get("group_id", "")),
                split_hash=hashlib.sha256(
                    f"{r.get('source_dataset_id', '')}:{r.get('id', '')}".encode()
                ).hexdigest(),
                partition=partition,
            )
            for r in records
        ]