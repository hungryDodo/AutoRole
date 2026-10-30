"""Exact dual-view waveform packing for canonical WEAR frontend snapshots.

The declared counters are semantic protocol counters, rather than measurements
of Python execution, processor instructions, RAM, timing, or energy.
"""
from __future__ import annotations

import numpy as np

from autorole.data.wear_temporal_bins import _decode


WINDOW = 100
COST_FIELDS = (
    "slot_visits", "snapshot_axis_reads", "snapshot_mask_reads",
    "view_byte_stores", "tuple_comparisons", "axis_comparisons",
    "tuple_copies", "valid_count_additions",
)


def _greater(left: tuple[int, int, int], right: tuple[int, int, int], cost: dict[str, int]) -> bool:
    """Signed lexicographic comparison with the declared comparison charges."""
    cost["tuple_comparisons"] += 1
    for lhs, rhs in zip(left, right):
        cost["axis_comparisons"] += 1
        if lhs != rhs:
            return lhs > rhs
    return False


def views_from_snapshot(snapshot: bytes) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return chronological and stable signed-lexicographic 100x4 int8 views.

    Both views and the complete insertion sort are always materialized.  The
    fourth channel is ``0`` for absent samples and ``127`` for observations;
    absent XYZ channels are zero even if an observed sample is all zero.
    """
    _, slots = _decode(snapshot)
    costs = {field: 0 for field in COST_FIELDS}
    costs["slot_visits"] = WINDOW
    costs["snapshot_axis_reads"] = 3 * WINDOW
    costs["snapshot_mask_reads"] = WINDOW

    chronological = np.zeros((WINDOW, 4), dtype=np.int8)
    values: list[tuple[int, int, int]] = []
    for index, triple in enumerate(slots):
        if triple is None:
            continue
        chronological[index, :3] = triple
        chronological[index, 3] = 127
        values.append(triple)
        costs["valid_count_additions"] += 1

    count = len(values)
    if count:
        costs["tuple_copies"] += count  # extract
    for index in range(1, count):
        key = values[index]
        costs["tuple_copies"] += 1  # key load
        position = index
        while position and _greater(values[position - 1], key, costs):
            values[position] = values[position - 1]
            costs["tuple_copies"] += 1  # shift
            position -= 1
        values[position] = key
        costs["tuple_copies"] += 1  # key assignment

    sorted_values = np.zeros((WINDOW, 4), dtype=np.int8)
    cursor = 0
    for index, triple in enumerate(slots):
        if triple is None:
            continue
        sorted_values[index, :3] = values[cursor]
        sorted_values[index, 3] = 127
        cursor += 1
        costs["tuple_copies"] += 1  # reassign to the original valid position

    costs["view_byte_stores"] = 800 + 3 * count
    return chronological, sorted_values, costs


__all__ = ["COST_FIELDS", "views_from_snapshot"]
