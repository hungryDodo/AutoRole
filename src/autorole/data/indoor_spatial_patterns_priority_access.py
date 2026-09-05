"""Quantized, deterministic priority-timer access primitives.

The timer is an explicit single-collision-domain engineering abstraction.  A
priority bucket is followed by a unique node-id minislot, so it is collision
free but pays all elapsed and listening minislots.  It is not measured BLE.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


PRIORITY_BITS = (2, 4, 8)


@dataclass(frozen=True)
class PriorityCodec:
    lower_scale: float
    upper_scale: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.lower_scale)
            or not math.isfinite(self.upper_scale)
            or self.lower_scale <= 0
            or self.upper_scale <= self.lower_scale
        ):
            raise ValueError("Indoor priority codec is invalid")


@dataclass(frozen=True)
class PriorityTimerSelection:
    chosen: np.ndarray
    buckets: np.ndarray
    timer_indices: np.ndarray
    elapsed_minislots: int
    listening_node_minislots: int
    tied_nodes: int
    saturated_nodes: int
    grant_receptions: int

    def __post_init__(self) -> None:
        if (
            self.chosen.ndim != 1
            or self.buckets.ndim != 1
            or self.timer_indices.shape != self.buckets.shape
            or self.buckets.dtype != np.int64
            or self.timer_indices.dtype != np.int64
            or len(set(self.chosen.tolist())) != len(self.chosen)
            or self.elapsed_minislots < 1
            or self.listening_node_minislots < self.elapsed_minislots
            or self.tied_nodes < 0
            or self.saturated_nodes < 0
            or self.grant_receptions < len(self.chosen)
        ):
            raise ValueError("Indoor priority timer selection is invalid")
        for array in (self.chosen, self.buckets, self.timer_indices):
            array.setflags(write=False)


def fit_priority_codec(scores: np.ndarray) -> PriorityCodec:
    source = np.asarray(scores, dtype=np.float64)
    if source.ndim != 2 or source.size < 100 or not np.all(np.isfinite(source)) or np.any(source < 0):
        raise ValueError("Indoor priority codec fit input is invalid")
    positive = source[source > 0]
    if len(positive) < 100:
        raise ValueError("Indoor priority codec fit input is degenerate")
    lower = float(np.quantile(positive, 0.5))
    upper = float(np.quantile(positive, 0.999))
    return PriorityCodec(lower, upper)


def encode_priorities(
    priorities: np.ndarray,
    codec: PriorityCodec,
    *,
    bits: int,
) -> tuple[np.ndarray, int]:
    source = np.asarray(priorities, dtype=np.float64)
    if (
        source.ndim != 1
        or bits not in PRIORITY_BITS
        or not np.all(np.isfinite(source))
        or np.any(source < 0)
    ):
        raise ValueError("Indoor priority encoding input is invalid")
    levels = 1 << bits
    normalizer = math.log1p(codec.upper_scale / codec.lower_scale)
    transformed = np.log1p(source / codec.lower_scale) / normalizer
    buckets = np.clip(np.rint(transformed * (levels - 1)), 0, levels - 1).astype(
        np.int64
    )
    return buckets, int(np.sum(source > codec.upper_scale))


def select_priority_timer(
    active_nodes: np.ndarray,
    priorities: np.ndarray,
    count: int,
    codec: PriorityCodec,
    *,
    bits: int,
    node_count: int,
) -> PriorityTimerSelection:
    """Select the first reports under bucket then unique-node minislot order."""

    active = np.asarray(active_nodes, dtype=np.int64)
    priority = np.asarray(priorities, dtype=np.float64)
    if (
        active.ndim != 1
        or priority.shape != active.shape
        or len(active) < 2
        or not 1 <= count < len(active)
        or node_count <= int(active.max(initial=-1))
        or np.any(active < 0)
        or len(set(active.tolist())) != len(active)
    ):
        raise ValueError("Indoor priority timer input is invalid")
    buckets, saturated = encode_priorities(priority, codec, bits=bits)
    levels = 1 << bits
    timer = (levels - 1 - buckets) * node_count + active
    order = np.argsort(timer, kind="stable")
    chosen_positions = order[:count]
    chosen = active[chosen_positions]
    cutoff = int(timer[chosen_positions[-1]])
    # Selected nodes receive their own grant and may then sleep.  Non-selected
    # nodes receive all ``count`` grants before the gateway closes the round.
    grant_receptions = count * (len(active) - count) + count * (count + 1) // 2
    return PriorityTimerSelection(
        chosen.copy(),
        buckets.copy(),
        timer.copy(),
        cutoff + 1,
        int(np.sum(np.minimum(timer, cutoff) + 1)),
        len(active) - len(np.unique(buckets)),
        saturated,
        grant_receptions,
    )


__all__ = [
    "PRIORITY_BITS",
    "PriorityCodec",
    "PriorityTimerSelection",
    "encode_priorities",
    "fit_priority_codec",
    "select_priority_timer",
]
