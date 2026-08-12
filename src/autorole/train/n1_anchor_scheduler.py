"""Deterministic equal-dataset, group-balanced scheduling over fixture identifiers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

import numpy as np


ANCHOR_DATASETS: Final[tuple[str, ...]] = (
    "uci_hydraulic_ps1", "indoor_fire", "intel_lab",
)


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _checked_groups(value: object, dataset_id: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{dataset_id} train groups must be a sequence")
    groups = tuple(value)
    if not groups or any(not isinstance(group, str) or not group for group in groups):
        raise ValueError(f"{dataset_id} train groups must be non-empty strings")
    if len(set(groups)) != len(groups):
        raise ValueError(f"{dataset_id} train groups must be unique")
    return groups


def _seed(seed: int, cycle: int, dataset_id: str) -> int:
    payload = f"n1-anchor-scheduler-v1:{seed}:{cycle}:{dataset_id}".encode()
    return int.from_bytes(sha256(payload).digest()[:8], "little", signed=False)


@dataclass(frozen=True)
class BatchSelection:
    dataset_id: str
    group_id: str
    cycle: int


class EqualDatasetGroupBatchScheduler:
    """Generate one group per batch, equally interleaving the three fixed anchors."""

    def __init__(
        self,
        train_groups: Mapping[str, Sequence[str]],
        *,
        held_or_test_groups: Mapping[str, Sequence[str]],
        seed: int,
    ) -> None:
        if set(train_groups) != set(ANCHOR_DATASETS) or set(held_or_test_groups) != set(ANCHOR_DATASETS):
            raise ValueError("scheduler requires exactly the three N1 anchor datasets")
        self._seed = _positive_int(seed, "scheduler seed")
        checked: dict[str, tuple[str, ...]] = {}
        for dataset_id in ANCHOR_DATASETS:
            groups = _checked_groups(train_groups[dataset_id], dataset_id)
            held = _checked_groups(held_or_test_groups[dataset_id], f"{dataset_id} held/test")
            if set(groups).intersection(held):
                raise ValueError("scheduler train groups overlap held/test groups")
            checked[dataset_id] = groups
        self._train_groups = checked

    def schedule(self, steps: int) -> list[BatchSelection]:
        """Return a deterministic schedule with exact dataset balance per full cycle."""

        count = _positive_int(steps, "scheduler steps")
        rows: list[BatchSelection] = []
        cycle = 0
        while len(rows) < count:
            datasets = list(ANCHOR_DATASETS)
            np.random.default_rng(_seed(self._seed, cycle, "dataset-order")).shuffle(datasets)
            for dataset_id in datasets:
                groups = list(self._train_groups[dataset_id])
                group_round, offset = divmod(cycle, len(groups))
                np.random.default_rng(_seed(self._seed, group_round, dataset_id)).shuffle(groups)
                if len(rows) == count:
                    return rows
                rows.append(BatchSelection(dataset_id, groups[offset], cycle))
            cycle += 1
        return rows


__all__ = ["ANCHOR_DATASETS", "BatchSelection", "EqualDatasetGroupBatchScheduler"]
