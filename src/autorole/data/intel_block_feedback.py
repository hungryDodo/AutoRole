"""Paid tree-wide Intel block feedback under aggregate directed-link sensitivity."""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from typing import Sequence

from autorole.data.intel_directed_link import (
    DirectedDataTree,
    FrameAttemptOutcome,
    HopOutcome,
    LinkAccounting,
    NodeLinkAccounting,
)


ACCOUNTING_FIELDS = tuple(field.name for field in fields(LinkAccounting))


def _empty_work() -> dict[str, int]:
    return {name: 0 for name in ACCOUNTING_FIELDS}


def _freeze(row: dict[str, int]) -> LinkAccounting:
    return LinkAccounting(**{name: int(row[name]) for name in ACCOUNTING_FIELDS})


def _airtime_us(frame_bytes: int, bitrate_bps: int) -> int:
    return math.ceil(frame_bytes * 8_000_000 / bitrate_bps)


@dataclass(frozen=True)
class BlockFeedbackPacket:
    logical_step: int
    block_period: int
    node_count: int
    success_bitmap: int
    payload_bytes: int

    def __post_init__(self) -> None:
        if (
            type(self.logical_step) is not int or self.logical_step < 0
            or type(self.block_period) is not int or self.block_period < 2
            or type(self.node_count) is not int or self.node_count < 2
            or type(self.success_bitmap) is not int
            or not 0 <= self.success_bitmap < (1 << self.node_count)
            or self.payload_bytes != math.ceil(self.node_count / 8)
        ):
            raise ValueError("Intel block-feedback packet is invalid")

    def delivered_for(self, node_index: int) -> bool:
        if type(node_index) is not int or not 0 <= node_index < self.node_count:
            raise ValueError("Intel block-feedback node index is invalid")
        return bool(self.success_bitmap & (1 << node_index))


@dataclass(frozen=True)
class BlockFeedbackNodeOutcome:
    node_id: str
    delivered: bool
    latency_us: int | None


@dataclass(frozen=True)
class BlockFeedbackBroadcastResult:
    packet: BlockFeedbackPacket
    outcomes: tuple[BlockFeedbackNodeOutcome, ...]
    hops: tuple[HopOutcome, ...]
    totals: LinkAccounting
    per_node: tuple[NodeLinkAccounting, ...]
    maximum_per_node: LinkAccounting
    scheduled_data_listener_units: int
    active_frame_listener_lower_bound: int

    def __post_init__(self) -> None:
        if (
            len(self.outcomes) != len(self.per_node)
            or self.scheduled_data_listener_units < 0
            or self.active_frame_listener_lower_bound < 0
        ):
            raise ValueError("Intel block-feedback result is invalid")


def keyed_block_feedback_uniform(
    transport_seed: int,
    outcome_namespace: str,
    packet: BlockFeedbackPacket,
    link_source: str,
    link_destination: str,
    attempt: int,
    frame_type: str,
) -> float:
    """Key physical outcomes independently of policy ID and bitmap contents."""

    if (
        type(transport_seed) is not int or transport_seed < 0
        or not outcome_namespace or not isinstance(packet, BlockFeedbackPacket)
        or type(attempt) is not int or attempt not in (1, 2)
        or frame_type not in {"block_feedback_data", "block_feedback_hop_ack"}
    ):
        raise ValueError("Intel block-feedback outcome key is invalid")
    raw = json.dumps({
        "schema": "autorole.intel-block-feedback-edge-frame.v1",
        "transport_seed": transport_seed,
        "outcome_namespace": outcome_namespace,
        "logical_step": packet.logical_step,
        "block_period": packet.block_period,
        "root": None,
        "link_source": str(link_source),
        "link_destination": str(link_destination),
        "attempt": attempt,
        "frame_type": frame_type,
    }, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / float(1 << 64)


def _children(tree: DirectedDataTree) -> dict[str, tuple[str, ...]]:
    rank = {node: index for index, node in enumerate(tree.matrix.node_ids)}
    rows: dict[str, list[str]] = {node: [] for node in tree.matrix.node_ids}
    for child, parent in tree.parent_edges:
        rows[parent].append(child)
    return {
        parent: tuple(sorted(children, key=rank.__getitem__))
        for parent, children in rows.items()
    }


def expected_block_feedback_combined_bytes(
    tree: DirectedDataTree,
    *,
    payload_bytes: int,
    frame_overhead_bytes: int,
    ack_bytes: int,
    max_retries: int,
) -> float:
    """Return analytic expected TX+RX bytes for one tree broadcast.

    A child forwards only after receiving the data frame.  Link ACK loss may
    trigger the one allowed retry, but does not erase an already received copy.
    This mirrors :func:`simulate_block_feedback_broadcast` without sampling an
    outcome or inspecting bitmap contents.
    """

    if not isinstance(tree, DirectedDataTree):
        raise TypeError("Intel block-feedback tree must use the frozen type")
    if (
        type(payload_bytes) is not int or payload_bytes <= 0
        or type(frame_overhead_bytes) is not int or frame_overhead_bytes < 0
        or type(ack_bytes) is not int or ack_bytes <= 0
        or type(max_retries) is not int or max_retries not in (0, 1)
    ):
        raise ValueError("Intel block-feedback expected-work input is invalid")
    children = _children(tree)
    reach = {tree.root: 1.0}
    total = 0.0
    frame_bytes = payload_bytes + frame_overhead_bytes
    ordered_parents = sorted(
        tree.matrix.node_ids,
        key=lambda node: (tree.path_for(node).hops, tree.matrix.node_ids.index(node)),
    )
    for parent in ordered_parents:
        for child in children[parent]:
            data = tree.matrix.probability(parent, child)
            ack = tree.matrix.probability(child, parent)
            if data is None or ack is None:
                raise ValueError("Intel block-feedback edge is unmeasured")
            attempts = sum(
                (1.0 - data * ack) ** index for index in range(max_retries + 1)
            )
            receptions = data * attempts
            # The sender and intended receiver both pay each data frame; after
            # a data reception, both endpoints likewise pay the link ACK.
            total += reach[parent] * 2.0 * (
                attempts * frame_bytes + receptions * ack_bytes
            )
            reach[child] = reach[parent] * (
                1.0 - (1.0 - data) ** (max_retries + 1)
            )
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Intel block-feedback expected work is invalid")
    return total


def simulate_block_feedback_broadcast(
    tree: DirectedDataTree,
    packet: BlockFeedbackPacket,
    *,
    transport_seed: int,
    max_retries: int,
    frame_overhead_bytes: int,
    ack_bytes: int,
    bitrate_bps: int,
    propagation_delay_us: int,
    ack_turnaround_us: int,
    retry_backoff_us: int,
    outcome_namespace: str,
) -> BlockFeedbackBroadcastResult:
    """Forward one bitmap once per tree edge; failed ancestors suppress descendants."""

    if not isinstance(tree, DirectedDataTree) or not isinstance(packet, BlockFeedbackPacket):
        raise TypeError("Intel block-feedback tree and packet use frozen types")
    if packet.node_count != len(tree.matrix.node_ids) or max_retries not in (0, 1):
        raise ValueError("Intel block-feedback topology or retry setting changed")
    if any(type(value) is not int or value < 0 for value in (
        transport_seed, frame_overhead_bytes, propagation_delay_us,
        ack_turnaround_us, retry_backoff_us,
    )) or ack_bytes <= 0 or bitrate_bps <= 0 or not outcome_namespace:
        raise ValueError("Intel block-feedback transport input is invalid")
    work = {node: _empty_work() for node in tree.matrix.node_ids}
    work[tree.root]["requested_packets"] = 1
    work[tree.root]["logical_payload_bytes"] = packet.payload_bytes
    children = _children(tree)
    available = {tree.root}
    completion = {tree.root: 0}
    arrival: dict[str, int] = {tree.root: 0}
    received: set[tuple[int, int, str]] = set()
    hop_rows = []
    ordered_parents = sorted(
        tree.matrix.node_ids,
        key=lambda node: (tree.path_for(node).hops, tree.matrix.node_ids.index(node)),
    )
    for parent in ordered_parents:
        for child in children[parent]:
            if parent not in available:
                continue
            data = tree.matrix.probability(parent, child)
            ack = tree.matrix.probability(child, parent)
            if data is None or ack is None:
                raise ValueError("Intel block-feedback edge is unmeasured")
            frame_bytes = packet.payload_bytes + frame_overhead_bytes
            data_airtime = _airtime_us(frame_bytes, bitrate_bps)
            ack_airtime = _airtime_us(ack_bytes, bitrate_bps)
            hop_elapsed = 0
            first_delivery: int | None = None
            delivered = acknowledged = False
            attempts = []
            for attempt in range(1, max_retries + 2):
                if attempt == 2:
                    work[parent]["retries"] += 1
                    hop_elapsed += retry_backoff_us
                work[parent]["payload_bytes"] += packet.payload_bytes
                work[parent]["data_frame_bytes"] += frame_bytes
                work[parent]["tx_bytes"] += frame_bytes
                work[parent]["hop_attempts"] += 1
                work[child]["rx_bytes"] += frame_bytes
                hop_elapsed += data_airtime + propagation_delay_us
                data_success = keyed_block_feedback_uniform(
                    transport_seed, outcome_namespace, packet, parent, child,
                    attempt, "block_feedback_data",
                ) < data
                duplicate = ack_success = False
                if data_success:
                    key = (packet.logical_step, packet.block_period, child)
                    duplicate = key in received
                    if duplicate:
                        work[child]["duplicate_receptions"] += 1
                        work[child]["deduplicated_receptions"] += 1
                    else:
                        received.add(key)
                        delivered = True
                        first_delivery = hop_elapsed
                    work[child]["data_receptions"] += 1
                    work[child]["ack_frame_bytes"] += ack_bytes
                    work[child]["tx_bytes"] += ack_bytes
                    work[child]["ack_attempts"] += 1
                    work[parent]["rx_bytes"] += ack_bytes
                    hop_elapsed += ack_turnaround_us + ack_airtime + propagation_delay_us
                    ack_success = keyed_block_feedback_uniform(
                        transport_seed, outcome_namespace, packet, child, parent,
                        attempt, "block_feedback_hop_ack",
                    ) < ack
                    if ack_success:
                        work[child]["ack_successes"] += 1
                        acknowledged = True
                attempts.append(FrameAttemptOutcome(
                    attempt, data_success, data_success, ack_success, duplicate
                ))
                if acknowledged:
                    break
            if not delivered:
                work[parent]["hop_failures"] += 1
            elif not acknowledged:
                work[parent]["unacknowledged_hops"] += 1
            hop_rows.append(HopOutcome(
                parent, child, delivered, acknowledged, len(attempts) - 1,
                first_delivery, hop_elapsed, tuple(attempts),
            ))
            if delivered:
                available.add(child)
                arrival[child] = completion[parent] + int(first_delivery)
                completion[child] = completion[parent] + hop_elapsed
    if len(available) == len(tree.matrix.node_ids):
        work[tree.root]["delivered_packets"] = 1
        work[tree.root]["delivery_latency_us"] = max(arrival.values())
    else:
        work[tree.root]["failed_packets"] = 1
    per_node = tuple(
        NodeLinkAccounting(node, _freeze(work[node])) for node in tree.matrix.node_ids
    )
    totals = _freeze({
        name: sum(getattr(row.work, name) for row in per_node)
        for name in ACCOUNTING_FIELDS
    })
    maxima = _freeze({
        name: max(getattr(row.work, name) for row in per_node)
        for name in ACCOUNTING_FIELDS
    })
    outcomes = tuple(BlockFeedbackNodeOutcome(
        node, node in available, arrival.get(node)
    ) for node in tree.matrix.node_ids)
    return BlockFeedbackBroadcastResult(
        packet, outcomes, tuple(hop_rows), totals, per_node, maxima,
        (len(tree.matrix.node_ids) - 1) * (max_retries + 1),
        totals.hop_attempts + totals.ack_attempts,
    )


def bitmap_from_indices(node_count: int, delivered_indices: Sequence[int]) -> int:
    if type(node_count) is not int or node_count < 2:
        raise ValueError("Intel block-feedback node count is invalid")
    bitmap = 0
    for node in delivered_indices:
        if type(node) is not int or not 0 <= node < node_count:
            raise ValueError("Intel block-feedback delivered index is invalid")
        bitmap |= 1 << node
    return bitmap


__all__ = [
    "BlockFeedbackBroadcastResult", "BlockFeedbackNodeOutcome",
    "BlockFeedbackPacket", "bitmap_from_indices",
    "expected_block_feedback_combined_bytes", "keyed_block_feedback_uniform",
    "simulate_block_feedback_broadcast",
]
