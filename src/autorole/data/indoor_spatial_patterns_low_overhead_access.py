"""Low-overhead, causally local Indoor access primitives.

These functions model abstract contention minislots and frame-byte endpoints;
they do not convert either quantity to radio time or energy.  Every round uses
one reliable end-of-round two-byte winner bitmap as ACK/close.  Start timing,
link loss, retries, hidden terminals, and physical carrier sensing are outside
this narrow ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from autorole.data.indoor_spatial_patterns_priority_access import (
    PriorityCodec,
    encode_priorities,
    select_priority_timer,
)


NODE_COUNT = 13
ACTIVE_COUNT = 8
TIMER_BITS = 4
TIER_SLOT_COUNT = NODE_COUNT * 2
THRESHOLD_WINDOW_SLOTS = 8
BUCKET_HASH_WIDTHS = (2, 4, 8)
DATA_FRAME_BYTES = 11
CLOSE_BITMAP_FRAME_BYTES = 11
PROTOCOLS = (
    "timer4_single_close",
    "tiered_threshold",
    "threshold_w8",
) + tuple(f"bucketed_hash_w{width}" for width in BUCKET_HASH_WIDTHS)

SemanticPart = Union[str, int]
SemanticKey = Tuple[SemanticPart, ...]


@dataclass(frozen=True)
class AccessAccounting:
    """Separate abstract slot work from decoded frame-byte endpoints."""

    elapsed_minislots: int
    sensor_listener_node_minislots: int
    gateway_listener_minislots: int
    empty_minislots: int
    data_tx_frames: int
    data_tx_bytes: int
    delivered_frames: int
    gateway_data_rx_frames: int
    gateway_data_rx_bytes: int
    peer_data_rx_frames: int
    peer_data_rx_bytes: int
    control_tx_frames: int
    control_tx_bytes: int
    control_rx_frames: int
    control_rx_bytes: int
    collision_slots: int
    collision_listener_node_minislots: int
    collided_tx_frames: int
    collided_tx_bytes: int
    underfill: int

    def __post_init__(self) -> None:
        values = tuple(self.__dict__.values())
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError("Indoor access accounting must contain integer counts")
        if any(value < 0 for value in values) or self.elapsed_minislots < 1:
            raise ValueError("Indoor access accounting counts are invalid")
        if (
            self.gateway_listener_minislots != self.elapsed_minislots
            or self.data_tx_bytes != self.data_tx_frames * DATA_FRAME_BYTES
            or self.gateway_data_rx_frames != self.delivered_frames
            or self.gateway_data_rx_bytes
            != self.gateway_data_rx_frames * DATA_FRAME_BYTES
            or self.peer_data_rx_bytes != self.peer_data_rx_frames * DATA_FRAME_BYTES
            or self.control_tx_frames != 1
            or self.control_tx_bytes != CLOSE_BITMAP_FRAME_BYTES
            or self.control_rx_bytes
            != self.control_rx_frames * CLOSE_BITMAP_FRAME_BYTES
            or self.collided_tx_bytes != self.collided_tx_frames * DATA_FRAME_BYTES
            or self.collided_tx_frames > self.data_tx_frames
            or self.collision_slots > self.elapsed_minislots
        ):
            raise ValueError("Indoor access byte accounting is inconsistent")

    @property
    def network_tx_bytes(self) -> int:
        return self.data_tx_bytes + self.control_tx_bytes

    @property
    def decoded_network_rx_bytes(self) -> int:
        return (
            self.gateway_data_rx_bytes
            + self.peer_data_rx_bytes
            + self.control_rx_bytes
        )


@dataclass(frozen=True)
class LowOverheadAccessResult:
    protocol: str
    semantic_key_sha256: str
    requested_reports: int
    threshold: Optional[float]
    active_nodes: np.ndarray
    priority_levels: np.ndarray
    slot_indices: np.ndarray
    participating_nodes: np.ndarray
    attempted_nodes: np.ndarray
    delivered_nodes: np.ndarray
    collided_nodes: np.ndarray
    suppressed_nodes: np.ndarray
    accounting: AccessAccounting

    def __post_init__(self) -> None:
        vectors = (
            self.active_nodes,
            self.priority_levels,
            self.slot_indices,
            self.participating_nodes,
            self.attempted_nodes,
            self.delivered_nodes,
            self.collided_nodes,
            self.suppressed_nodes,
        )
        if (
            self.protocol not in PROTOCOLS
            or len(self.semantic_key_sha256) != 64
            or self.requested_reports < 1
            or any(array.ndim != 1 or array.dtype != np.int64 for array in vectors)
            or self.priority_levels.shape != self.active_nodes.shape
            or self.slot_indices.shape != self.active_nodes.shape
            or len(self.active_nodes) < 2
            or np.any(np.diff(self.active_nodes) <= 0)
        ):
            raise ValueError("Indoor low-overhead access result is invalid")
        active = set(self.active_nodes.tolist())
        participating = self.participating_nodes.tolist()
        attempted = self.attempted_nodes.tolist()
        delivered = self.delivered_nodes.tolist()
        collided = self.collided_nodes.tolist()
        suppressed = self.suppressed_nodes.tolist()
        if (
            any(
                len(items) != len(set(items))
                for items in (participating, attempted, delivered, collided, suppressed)
            )
            or not set(
                participating + attempted + delivered + collided + suppressed
            ).issubset(active)
            or not set(attempted + suppressed).issubset(set(participating))
            or not set(delivered + collided).issubset(set(attempted))
            or set(delivered) & set(collided)
            or set(attempted) & set(suppressed)
            or self.accounting.data_tx_frames != len(attempted)
            or self.accounting.delivered_frames != len(delivered)
            or self.accounting.collided_tx_frames != len(collided)
            or self.accounting.underfill != self.requested_reports - len(delivered)
            or self.accounting.control_rx_frames != len(participating)
            or self.accounting.peer_data_rx_frames
            != len(delivered) * max(len(participating) - 1, 0)
            or self.accounting.sensor_listener_node_minislots
            != len(participating) * self.accounting.elapsed_minislots - len(attempted)
        ):
            raise ValueError("Indoor low-overhead access membership is inconsistent")
        for array in vectors:
            array.setflags(write=False)


def _semantic_payload(semantic_key: Sequence[SemanticPart]) -> bytes:
    if not isinstance(semantic_key, tuple) or not semantic_key:
        raise ValueError("Indoor access semantic key must be a nonempty tuple")
    normalized = []
    for part in semantic_key:
        if isinstance(part, bool):
            raise ValueError("Indoor access semantic key contains a boolean")
        if isinstance(part, (int, np.integer)):
            if int(part) < 0:
                raise ValueError("Indoor access semantic key contains a negative integer")
            normalized.append(["i", int(part)])
        elif isinstance(part, str) and part:
            normalized.append(["s", part])
        else:
            raise ValueError("Indoor access semantic key part is invalid")
    return json.dumps(normalized, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def _digest(payload: bytes, domain: str, node: int) -> bytes:
    prefix = domain.encode("ascii") + b"\0" + payload + b"\0"
    return hashlib.sha256(prefix + int(node).to_bytes(2, "big")).digest()


def _inputs(
    active_nodes: np.ndarray,
    priorities: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_nodes = np.asarray(active_nodes)
    priority = np.asarray(priorities, dtype=np.float64)
    if (
        raw_nodes.ndim != 1
        or not np.issubdtype(raw_nodes.dtype, np.integer)
        or priority.shape != raw_nodes.shape
        or not 2 <= len(raw_nodes) <= NODE_COUNT
        or isinstance(count, bool)
        or not isinstance(count, (int, np.integer))
        or not 1 <= int(count) < len(raw_nodes)
        or not np.all(np.isfinite(priority))
        or np.any(priority < 0)
    ):
        raise ValueError("Indoor low-overhead access input is invalid")
    nodes = raw_nodes.astype(np.int64, copy=False)
    if (
        np.any(nodes < 0)
        or np.any(nodes >= NODE_COUNT)
        or len(set(nodes.tolist())) != len(nodes)
    ):
        raise ValueError("Indoor low-overhead active node identifiers are invalid")
    canonical = np.argsort(nodes, kind="stable")
    return nodes, priority, canonical


def _threshold(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Indoor fit-only priority threshold is invalid")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Indoor fit-only priority threshold is invalid") from error
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Indoor fit-only priority threshold is invalid")
    return threshold


def _accounting(
    *,
    participant_count: int,
    requested: int,
    elapsed: int,
    groups: dict[int, tuple[int, ...]],
    delivered: int,
) -> AccessAccounting:
    attempts = sum(len(group) for group in groups.values())
    collisions = tuple(group for group in groups.values() if len(group) > 1)
    collision_frames = sum(len(group) for group in collisions)
    collision_listeners = sum(participant_count - len(group) for group in collisions)
    nonempty = len(groups)
    peer_rx = delivered * max(participant_count - 1, 0)
    return AccessAccounting(
        elapsed_minislots=elapsed,
        sensor_listener_node_minislots=participant_count * elapsed - attempts,
        gateway_listener_minislots=elapsed,
        empty_minislots=elapsed - nonempty,
        data_tx_frames=attempts,
        data_tx_bytes=attempts * DATA_FRAME_BYTES,
        delivered_frames=delivered,
        gateway_data_rx_frames=delivered,
        gateway_data_rx_bytes=delivered * DATA_FRAME_BYTES,
        peer_data_rx_frames=peer_rx,
        peer_data_rx_bytes=peer_rx * DATA_FRAME_BYTES,
        control_tx_frames=1,
        control_tx_bytes=CLOSE_BITMAP_FRAME_BYTES,
        control_rx_frames=participant_count,
        control_rx_bytes=participant_count * CLOSE_BITMAP_FRAME_BYTES,
        collision_slots=len(collisions),
        collision_listener_node_minislots=collision_listeners,
        collided_tx_frames=collision_frames,
        collided_tx_bytes=collision_frames * DATA_FRAME_BYTES,
        underfill=requested - delivered,
    )


def _result(
    *,
    protocol: str,
    payload: bytes,
    requested: int,
    threshold: Optional[float],
    nodes: np.ndarray,
    canonical: np.ndarray,
    levels: np.ndarray,
    slots: np.ndarray,
    participating: Sequence[int],
    attempted: Sequence[int],
    delivered: Sequence[int],
    collided: Sequence[int],
    suppressed: Sequence[int],
    accounting: AccessAccounting,
) -> LowOverheadAccessResult:
    return LowOverheadAccessResult(
        protocol=protocol,
        semantic_key_sha256=hashlib.sha256(payload).hexdigest(),
        requested_reports=requested,
        threshold=threshold,
        active_nodes=nodes[canonical].copy(),
        priority_levels=levels[canonical].astype(np.int64, copy=True),
        slot_indices=slots[canonical].astype(np.int64, copy=True),
        participating_nodes=np.asarray(participating, dtype=np.int64),
        attempted_nodes=np.asarray(attempted, dtype=np.int64),
        delivered_nodes=np.asarray(delivered, dtype=np.int64),
        collided_nodes=np.asarray(collided, dtype=np.int64),
        suppressed_nodes=np.asarray(suppressed, dtype=np.int64),
        accounting=accounting,
    )


def timer4_single_close_access(
    active_nodes: np.ndarray,
    priorities: np.ndarray,
    count: int,
    codec: PriorityCodec,
    *,
    semantic_key: SemanticKey,
) -> LowOverheadAccessResult:
    """Keep timer4 winners/slots but replace winner grants with one bitmap close."""

    nodes, priority, canonical = _inputs(active_nodes, priorities, count)
    if not isinstance(codec, PriorityCodec):
        raise ValueError("Indoor timer4 access requires a fit-only priority codec")
    payload = _semantic_payload(semantic_key)
    selection = select_priority_timer(
        nodes, priority, int(count), codec, bits=TIMER_BITS, node_count=NODE_COUNT
    )
    levels, _ = encode_priorities(priority, codec, bits=TIMER_BITS)
    slots = selection.timer_indices
    attempted = selection.chosen.tolist()
    delivered = attempted.copy()
    delivered_set = set(delivered)
    suppressed = sorted(
        (int(node) for node in nodes if int(node) not in delivered_set),
        key=lambda node: int(slots[np.flatnonzero(nodes == node)[0]]),
    )
    groups = {
        int(slots[np.flatnonzero(nodes == node)[0]]): (int(node),)
        for node in attempted
    }
    elapsed = max(groups) + 1
    accounting = _accounting(
        participant_count=len(nodes), requested=int(count), elapsed=elapsed,
        groups=groups, delivered=len(delivered),
    )
    return _result(
        protocol="timer4_single_close", payload=payload, requested=int(count),
        threshold=None, nodes=nodes, canonical=canonical, levels=levels, slots=slots,
        participating=nodes[canonical].tolist(), attempted=attempted,
        delivered=delivered, collided=(), suppressed=suppressed,
        accounting=accounting,
    )


def tiered_threshold_access(
    active_nodes: np.ndarray,
    priorities: np.ndarray,
    count: int,
    fit_threshold: float,
    *,
    semantic_key: SemanticKey,
) -> LowOverheadAccessResult:
    """Use one fit-only high/low bit and a keyed 13-node permutation per tier."""

    nodes, priority, canonical = _inputs(active_nodes, priorities, count)
    threshold = _threshold(fit_threshold)
    payload = _semantic_payload(semantic_key)
    permutation = sorted(
        range(NODE_COUNT),
        key=lambda node: (_digest(payload, "indoor-tier-permutation-v1", node), node),
    )
    ranks = {node: rank for rank, node in enumerate(permutation)}
    high = (priority >= threshold).astype(np.int64)
    slots = np.asarray(
        [(0 if level else NODE_COUNT) + ranks[int(node)] for node, level in zip(nodes, high)],
        dtype=np.int64,
    )
    order = np.argsort(slots, kind="stable")
    selected_positions = order[: int(count)]
    attempted = nodes[selected_positions].tolist()
    delivered = attempted.copy()
    suppressed = nodes[order[int(count) :]].tolist()
    groups = {int(slots[position]): (int(nodes[position]),) for position in selected_positions}
    elapsed = max(groups) + 1
    accounting = _accounting(
        participant_count=len(nodes), requested=int(count), elapsed=elapsed,
        groups=groups, delivered=len(delivered),
    )
    return _result(
        protocol="tiered_threshold", payload=payload, requested=int(count),
        threshold=threshold, nodes=nodes, canonical=canonical, levels=high, slots=slots,
        participating=nodes[canonical].tolist(), attempted=attempted,
        delivered=delivered, collided=(), suppressed=suppressed,
        accounting=accounting,
    )


def threshold_w8_access(
    active_nodes: np.ndarray,
    priorities: np.ndarray,
    count: int,
    fit_threshold: float,
    *,
    semantic_key: SemanticKey,
) -> LowOverheadAccessResult:
    """Run one keyed W=8 attempt for each threshold-eligible active node."""

    nodes, priority, canonical = _inputs(active_nodes, priorities, count)
    threshold = _threshold(fit_threshold)
    payload = _semantic_payload(semantic_key)
    high = (priority >= threshold).astype(np.int64)
    slots = np.full(len(nodes), -1, dtype=np.int64)
    for position in np.flatnonzero(high):
        slots[position] = int.from_bytes(
            _digest(payload, "indoor-threshold-w8-v1", int(nodes[position]))[:8], "big"
        ) % THRESHOLD_WINDOW_SLOTS

    attempted: list[int] = []
    delivered: list[int] = []
    collided: list[int] = []
    groups: dict[int, tuple[int, ...]] = {}
    elapsed = THRESHOLD_WINDOW_SLOTS
    for slot in range(THRESHOLD_WINDOW_SLOTS):
        group = tuple(sorted(int(nodes[position]) for position in np.flatnonzero(slots == slot)))
        if not group:
            continue
        groups[slot] = group
        attempted.extend(group)
        if len(group) == 1:
            delivered.extend(group)
            if len(delivered) == int(count):
                elapsed = slot + 1
                break
        else:
            collided.extend(group)
    attempted_set = set(attempted)
    suppressed = sorted(
        int(node)
        for position, node in enumerate(nodes)
        if high[position] and int(node) not in attempted_set
    )
    accounting = _accounting(
        participant_count=int(high.sum()), requested=int(count), elapsed=elapsed,
        groups=groups, delivered=len(delivered),
    )
    return _result(
        protocol="threshold_w8", payload=payload, requested=int(count),
        threshold=threshold, nodes=nodes, canonical=canonical, levels=high, slots=slots,
        participating=sorted(int(nodes[position]) for position in np.flatnonzero(high)),
        attempted=attempted, delivered=delivered, collided=collided,
        suppressed=suppressed, accounting=accounting,
    )


def bucketed_hash_access(
    active_nodes: np.ndarray,
    priorities: np.ndarray,
    count: int,
    codec: PriorityCodec,
    bucket_width: int,
    *,
    semantic_key: SemanticKey,
) -> LowOverheadAccessResult:
    """Map each 4-bit priority bucket to a small keyed collision window.

    Every active node attempts at most once. The gateway closes the round after
    ``count`` successfully decoded frames or after all 16 bucket windows. A
    collision loses every frame in that slot; this reliable access ceiling has
    no retry.
    """

    nodes, priority, canonical = _inputs(active_nodes, priorities, count)
    if not isinstance(codec, PriorityCodec):
        raise ValueError("Indoor bucketed access requires a fit-only priority codec")
    if (
        isinstance(bucket_width, (bool, np.bool_))
        or not isinstance(bucket_width, (int, np.integer))
        or int(bucket_width) not in BUCKET_HASH_WIDTHS
    ):
        raise ValueError("Indoor bucketed access width is invalid")
    width = int(bucket_width)
    payload = _semantic_payload(semantic_key)
    levels, _ = encode_priorities(priority, codec, bits=TIMER_BITS)
    slots = np.empty(len(nodes), dtype=np.int64)
    for position, node in enumerate(nodes):
        offset = int.from_bytes(
            _digest(payload, f"indoor-bucket-hash-w{width}-v1", int(node))[:8],
            "big",
        ) % width
        slots[position] = ((1 << TIMER_BITS) - 1 - levels[position]) * width + offset

    attempted: list[int] = []
    delivered: list[int] = []
    collided: list[int] = []
    groups: dict[int, tuple[int, ...]] = {}
    elapsed = (1 << TIMER_BITS) * width
    for slot in range(elapsed):
        group = tuple(
            sorted(int(nodes[position]) for position in np.flatnonzero(slots == slot))
        )
        if not group:
            continue
        groups[slot] = group
        attempted.extend(group)
        if len(group) == 1:
            delivered.extend(group)
            if len(delivered) == int(count):
                elapsed = slot + 1
                break
        else:
            collided.extend(group)
    attempted_set = set(attempted)
    suppressed = sorted(int(node) for node in nodes if int(node) not in attempted_set)
    accounting = _accounting(
        participant_count=len(nodes),
        requested=int(count),
        elapsed=elapsed,
        groups=groups,
        delivered=len(delivered),
    )
    return _result(
        protocol=f"bucketed_hash_w{width}",
        payload=payload,
        requested=int(count),
        threshold=None,
        nodes=nodes,
        canonical=canonical,
        levels=levels,
        slots=slots,
        participating=nodes[canonical].tolist(),
        attempted=attempted,
        delivered=delivered,
        collided=collided,
        suppressed=suppressed,
        accounting=accounting,
    )


__all__ = [
    "ACTIVE_COUNT",
    "AccessAccounting",
    "BUCKET_HASH_WIDTHS",
    "CLOSE_BITMAP_FRAME_BYTES",
    "DATA_FRAME_BYTES",
    "LowOverheadAccessResult",
    "NODE_COUNT",
    "THRESHOLD_WINDOW_SLOTS",
    "TIER_SLOT_COUNT",
    "TIMER_BITS",
    "bucketed_hash_access",
    "threshold_w8_access",
    "tiered_threshold_access",
    "timer4_single_close_access",
]
