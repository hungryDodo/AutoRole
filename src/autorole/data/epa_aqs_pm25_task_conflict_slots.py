"""Fit-only persistent slot assignments for the EPA PM2.5 conflict-slot pilot.

This is an abstract, single-collision-domain replay.  It counts slots and
listeners only; it does not model airtime, radio propagation, energy, retries,
or carrier sensing.  Assignment fitting consumes only fit crossings (and,
for the geometry control, coordinates).  Replay consumes only each node's own
evaluation high bit and its already-fixed slot.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from typing import Sequence

import numpy as np


# Exact bitmask matching is deliberately a small-roster baseline, not a scalable MAC.
MAX_EXACT_CONFLICT_NODES = 22


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def _slot_count(slots: int, nodes: int) -> int:
    if (
        isinstance(slots, bool)
        or not isinstance(slots, (int, np.integer))
        or not 1 <= int(slots) <= nodes
    ):
        raise ValueError("slot count must be an integer in [1, node count]")
    return int(slots)


def _coordinates(coordinates: np.ndarray) -> np.ndarray:
    raw = np.asarray(coordinates)
    if raw.ndim != 2 or raw.shape[1:] != (2,) or raw.shape[0] < 1:
        raise ValueError("coordinates must have shape [N, 2]")
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("coordinates must be numeric")
    result = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(result)) or len(np.unique(result, axis=0)) != len(result):
        raise ValueError("coordinates must be finite and unique")
    return result


def _fit_inputs(
    fit_crossings: np.ndarray, coordinates: np.ndarray, slots: int
) -> tuple[np.ndarray, np.ndarray, int]:
    crossings = np.asarray(fit_crossings)
    if crossings.dtype != np.bool_ or crossings.ndim != 2 or crossings.shape[0] < 1:
        raise ValueError("fit crossings must be a bool array with shape [T, N]")
    coords = _coordinates(coordinates)
    if crossings.shape[1] != len(coords):
        raise ValueError("fit crossings and coordinates disagree on node count")
    return crossings, coords, _slot_count(slots, len(coords))


def _identities(node_ids: Sequence[str] | None, nodes: int) -> tuple[str, ...]:
    if node_ids is None:
        return tuple(str(index) for index in range(nodes))
    result = tuple(node_ids)
    if (
        len(result) != nodes
        or any(not isinstance(value, str) or not value for value in result)
        or len(set(result)) != nodes
    ):
        raise ValueError("node identities must be unique nonempty strings")
    return result


def _capacities(nodes: int, slots: int) -> np.ndarray:
    """Balanced fixed capacities, with lower slot ids receiving any remainder."""
    quotient, remainder = divmod(nodes, slots)
    return np.asarray(
        [quotient + int(slot < remainder) for slot in range(slots)], dtype=np.int64
    )


def pair_conflict_weights(
    fit_crossings: np.ndarray, *, event_hours_only: bool = True
) -> np.ndarray:
    """Count fit hours in which each unordered node pair crosses together.

    Restricting to true event hours (two or more crossings) is mathematically
    identical for pairs: a simultaneous pair itself makes the hour an event.
    The flag is retained to make that pilot semantic explicit.
    """
    crossings = np.asarray(fit_crossings)
    if crossings.dtype != np.bool_ or crossings.ndim != 2 or min(crossings.shape) < 1:
        raise ValueError("fit crossings must be a nonempty bool array with shape [T, N]")
    if not isinstance(event_hours_only, (bool, np.bool_)):
        raise ValueError("event_hours_only must be boolean")
    selected = crossings
    if event_hours_only:
        selected = crossings[crossings.sum(axis=1) >= 2]
    weights = selected.astype(np.int64).T @ selected.astype(np.int64)
    np.fill_diagonal(weights, 0)
    return _readonly(weights.astype(np.int64, copy=False))


def fit_conflict_slots(
    fit_crossings: np.ndarray, coordinates: np.ndarray, slots: int
) -> np.ndarray:
    """Assign balanced persistent slots by fit-only coactivation conflict.

    Nodes are visited by descending weighted degree, then node index.  A node
    picks the non-full slot with least added within-slot conflict, then least
    current load, then lowest slot id.  The common capacity profile guarantees
    every requested slot is used and lets this mechanism match both controls.
    Coordinates are validated here because the pilot's fit contract supplies
    the same node geometry to every assignment mechanism, but not consulted.
    """
    crossings, _coords, width = _fit_inputs(fit_crossings, coordinates, slots)
    weights = pair_conflict_weights(crossings)
    nodes = crossings.shape[1]
    order = sorted(range(nodes), key=lambda node: (-int(weights[node].sum()), node))
    result = np.full(nodes, -1, dtype=np.int64)
    loads = np.zeros(width, dtype=np.int64)
    caps = _capacities(nodes, width)
    for node in order:
        candidates = np.flatnonzero(loads < caps)
        chosen = min(
            candidates.tolist(),
            key=lambda slot: (
                int(weights[node, result == slot].sum()), int(loads[slot]), int(slot)
            ),
        )
        result[node] = chosen
        loads[chosen] += 1
    if not np.array_equal(np.bincount(result, minlength=width), caps):
        raise RuntimeError("conflict assignment did not satisfy fixed slot capacities")
    return _readonly(result)


def exact_conflict_slots(
    fit_crossings: np.ndarray, coordinates: np.ndarray, slots: int,
    *, node_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Return the fit-only exact capacity-two conflict assignment.

    Every slot contains a pair, except for one singleton when the roster is odd.
    The slot count is consequently fixed to ``ceil(N / 2)``.  Coordinates are
    validated for the common pilot contract but are not an optimization input.
    """
    crossings, _coords, width = _fit_inputs(fit_crossings, coordinates, slots)
    nodes = crossings.shape[1]
    required = (nodes + 1) // 2
    if width != required:
        raise ValueError("capacity-two exact slots must equal ceil(node count / 2)")
    if nodes > MAX_EXACT_CONFLICT_NODES:
        raise ValueError("node count exceeds exact conflict-slot maximum")
    identities = _identities(node_ids, nodes)
    weights = pair_conflict_weights(crossings)
    order = tuple(sorted(range(nodes), key=lambda node: identities[node]))
    size = nodes + (nodes % 2)

    @lru_cache(maxsize=None)
    def solve(remaining: int) -> int:
        if remaining == 0:
            return 0
        first_bit = remaining & -remaining
        first = first_bit.bit_length() - 1
        rest = remaining ^ first_bit
        best: int | None = None
        candidates = rest
        while candidates:
            second_bit = candidates & -candidates
            second = second_bit.bit_length() - 1
            candidate_cost = solve(rest ^ second_bit)
            edge_cost = 0 if size > nodes and second == nodes else int(weights[order[first], order[second]])
            candidate = edge_cost + candidate_cost
            if best is None or candidate < best:
                best = candidate
            candidates ^= second_bit
        if best is None:
            raise RuntimeError("exact matching reached an invalid odd remainder")
        return best

    remaining = (1 << size) - 1
    matched: list[tuple[int, int]] = []
    while remaining:
        first_bit = remaining & -remaining
        first = first_bit.bit_length() - 1
        rest = remaining ^ first_bit
        choices: list[tuple[int, int, int]] = []
        candidates = rest
        while candidates:
            second_bit = candidates & -candidates
            second = second_bit.bit_length() - 1
            edge_cost = 0 if size > nodes and second == nodes else int(weights[order[first], order[second]])
            choices.append((edge_cost + solve(rest ^ second_bit), second, second_bit))
            candidates ^= second_bit
        _cost, second, second_bit = min(choices)
        matched.append((first, second))
        remaining = rest ^ second_bit
    result = np.full(nodes, -1, dtype=np.int64)
    slot = 0
    singleton = -1
    for first, second in matched:
        if size > nodes and second == nodes:
            singleton = order[first]
        else:
            result[order[first]] = result[order[second]] = slot
            slot += 1
    if singleton >= 0:
        result[singleton] = slot
    if (
        np.any(result < 0) or slot + int(singleton >= 0) != width
        or not np.array_equal(np.bincount(result, minlength=width), _capacities(nodes, width))
    ):
        raise RuntimeError("exact conflict assignment did not satisfy capacity-two slots")
    return _readonly(result)


def public_hash_slots(
    node_ids: Sequence[str], slots: int, public_key: str
) -> np.ndarray:
    """Balanced value-blind assignment from a public SHA-256 key and identity."""
    identities = _identities(node_ids, len(node_ids))
    width = _slot_count(slots, len(identities))
    if not isinstance(public_key, str) or not public_key:
        raise ValueError("public key must be a nonempty string")

    def digest(node: str) -> bytes:
        return hashlib.sha256(
            b"epa-aqs-pm25-task-conflict-slots-v1\0"
            + public_key.encode("utf-8") + b"\0" + node.encode("utf-8")
        ).digest()

    ranked = sorted(range(len(identities)), key=lambda node: (digest(identities[node]), identities[node]))
    result = np.empty(len(identities), dtype=np.int64)
    for rank, node in enumerate(ranked):
        result[node] = rank % width
    return _readonly(result)


def geometry_spread_slots(
    coordinates: np.ndarray, slots: int, *, node_ids: Sequence[str] | None = None
) -> np.ndarray:
    """Balanced coordinate-only slots using deterministic max-min group spread.

    First, farthest-point seeds are selected (starting with the lowest stable
    identity).  Then each remaining node/eligible-slot pair maximizing that
    node's minimum Euclidean distance to the slot's current members is added.
    Ties use node identity then slot id.  This deliberately does not fit a
    length scale or consume crossings/evaluation labels.
    """
    coords = _coordinates(coordinates)
    nodes, width = len(coords), _slot_count(slots, len(coords))
    identities = _identities(node_ids, nodes)
    caps = _capacities(nodes, width)
    distances = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    result = np.full(nodes, -1, dtype=np.int64)
    unassigned = set(range(nodes))
    first = min(unassigned, key=lambda node: identities[node])
    result[first] = 0
    unassigned.remove(first)
    for slot in range(1, width):
        node = min(
            unassigned,
            key=lambda candidate: (-float(distances[candidate, result >= 0].min()), identities[candidate]),
        )
        result[node] = slot
        unassigned.remove(node)
    while unassigned:
        choices: list[tuple[float, str, int, int]] = []
        for node in unassigned:
            for slot in range(width):
                members = np.flatnonzero(result == slot)
                if len(members) < caps[slot]:
                    choices.append((
                        float(distances[node, members].min()), identities[node], slot, node
                    ))
        _spread, _identity, slot, node = min(
            choices, key=lambda item: (-item[0], item[1], item[2])
        )
        result[node] = slot
        unassigned.remove(node)
    if not np.array_equal(np.bincount(result, minlength=width), caps):
        raise RuntimeError("geometry assignment did not satisfy fixed slot capacities")
    return _readonly(result)


@dataclass(frozen=True)
class FixedSlotReplay:
    """Per-hour fixed-slot replay accounting for the K=2 event task."""

    delivered_nodes: tuple[tuple[int, ...], ...]
    collided_nodes: tuple[tuple[int, ...], ...]
    collision_slots: np.ndarray
    underfill: np.ndarray
    early_close: np.ndarray
    elapsed_slots: np.ndarray
    sensor_listener_node_slots: np.ndarray
    gateway_listener_slots: np.ndarray
    reports: int
    setup_role_bytes: int
    role_switches: int = 0

    def __post_init__(self) -> None:
        hours = len(self.delivered_nodes)
        arrays = (
            self.collision_slots, self.underfill, self.early_close, self.elapsed_slots,
            self.sensor_listener_node_slots, self.gateway_listener_slots,
        )
        if (
            any(array.shape != (hours,) or array.dtype != np.int64 for array in arrays)
            or any(array.flags.writeable for array in arrays)
            or any(value < 0 for array in arrays for value in array)
            or np.any((self.early_close != 0) & (self.early_close != 1))
            or self.reports != sum(len(row) for row in self.delivered_nodes)
            or self.role_switches != 0
            or any(len(row) != len(set(row)) for row in self.delivered_nodes + self.collided_nodes)
            or any(set(delivered) & set(collided) for delivered, collided in zip(self.delivered_nodes, self.collided_nodes))
        ):
            raise ValueError("invalid fixed-slot replay accounting")


def replay_fixed_slots(
    high_mask: np.ndarray, assignment: np.ndarray, *, max_reports: int = 2
) -> FixedSlotReplay:
    """Replay a fixed assignment using only each evaluation node's own high bit."""
    high = np.asarray(high_mask)
    slots = np.asarray(assignment)
    if (
        high.dtype != np.bool_ or high.ndim != 2 or high.shape[0] < 1
        or slots.ndim != 1 or not np.issubdtype(slots.dtype, np.integer)
        or slots.shape[0] != high.shape[1] or high.shape[1] < 1
        or isinstance(max_reports, bool) or not isinstance(max_reports, (int, np.integer))
        or int(max_reports) != 2
        or np.any(slots < 0)
    ):
        raise ValueError("invalid fixed-slot replay inputs")
    width = int(slots.max()) + 1
    if not np.array_equal(np.unique(slots), np.arange(width)):
        raise ValueError("fixed assignment must use contiguous slot ids from zero")
    expected_caps = _capacities(len(slots), width)
    if not np.array_equal(np.bincount(slots, minlength=width), expected_caps):
        raise ValueError("fixed assignment must have balanced pilot capacities")

    delivered_rows: list[tuple[int, ...]] = []
    collided_rows: list[tuple[int, ...]] = []
    collision_counts: list[int] = []
    underfill: list[int] = []
    early_close: list[int] = []
    elapsed: list[int] = []
    sensor_listener: list[int] = []
    for row in high:
        delivered: list[int] = []
        collided: list[int] = []
        collisions = 0
        stopped = False
        close_at = width
        for slot in range(width):
            contenders = np.flatnonzero(row & (slots == slot)).tolist()
            if len(contenders) > 1:
                collisions += 1
                collided.extend(contenders)
            elif len(contenders) == 1:
                delivered.append(contenders[0])
                if len(delivered) == int(max_reports):
                    stopped = True
                    close_at = slot + 1
                    break
        hour_elapsed = close_at if stopped else width
        # A node listens through its fixed send slot, or through the close.
        listener = sum(min(int(slots[node]), hour_elapsed) for node in np.flatnonzero(row))
        delivered_rows.append(tuple(delivered))
        collided_rows.append(tuple(collided))
        collision_counts.append(collisions)
        underfill.append(int(row.sum() >= 2 and len(delivered) < int(max_reports)))
        early_close.append(int(stopped and close_at < width))
        elapsed.append(hour_elapsed)
        sensor_listener.append(listener)
    bits_per_node = int(math.ceil(math.log2(width))) if width > 1 else 0
    return FixedSlotReplay(
        tuple(delivered_rows), tuple(collided_rows),
        _readonly(np.asarray(collision_counts, dtype=np.int64)),
        _readonly(np.asarray(underfill, dtype=np.int64)),
        _readonly(np.asarray(early_close, dtype=np.int64)),
        _readonly(np.asarray(elapsed, dtype=np.int64)),
        _readonly(np.asarray(sensor_listener, dtype=np.int64)),
        _readonly(np.asarray(elapsed, dtype=np.int64)),
        reports=sum(len(row) for row in delivered_rows),
        setup_role_bytes=int(math.ceil(len(slots) * bits_per_node / 8.0)),
    )


__all__ = [
    "FixedSlotReplay", "MAX_EXACT_CONFLICT_NODES", "exact_conflict_slots", "fit_conflict_slots", "geometry_spread_slots",
    "pair_conflict_weights", "public_hash_slots", "replay_fixed_slots",
]
