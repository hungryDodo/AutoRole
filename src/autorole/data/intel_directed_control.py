"""Paid downstream control over a fixed Intel collection tree.

This module complements upstream aggregate-data sensitivity with control packets
that originate at the tree root and follow the exact reverse source path.  Intel
connectivity remains an aggregate-IID sensitivity input, never a packet trace.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
import math
from typing import Iterable, Mapping, Protocol

from autorole.data.intel_directed_link import (
    DirectedDataTree,
    FrameAttemptOutcome,
    HopOutcome,
    LinkAccounting,
    NodeLinkAccounting,
)


ACCOUNTING_FIELDS = (
    "logical_payload_bytes", "payload_bytes", "data_frame_bytes", "ack_frame_bytes",
    "tx_bytes", "rx_bytes", "hop_attempts", "retries", "data_receptions",
    "duplicate_receptions", "deduplicated_receptions", "ack_attempts",
    "ack_successes", "hop_failures", "unacknowledged_hops", "requested_packets",
    "delivered_packets", "failed_packets", "delivery_latency_us",
)


def _node_id(value: object) -> str:
    if isinstance(value, bool):
        raise ValueError("control node IDs must be integers or non-empty strings")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("control node IDs must be integers or non-empty strings")


def _exact_nonnegative(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _airtime_us(frame_bytes: int, bitrate_bps: int) -> int:
    return math.ceil(frame_bytes * 8_000_000 / bitrate_bps)


def keyed_control_frame_uniform(
    transport_seed: int,
    outcome_namespace: str,
    packet: DownstreamControlPacket,
    root: object,
    link_source: object,
    link_destination: object,
    attempt: int,
    frame_type: str,
) -> float:
    """Return a v2 edge-keyed draw shared by common links across routes."""

    _exact_nonnegative(transport_seed, "transport_seed")
    if not isinstance(outcome_namespace, str) or not outcome_namespace:
        raise ValueError("outcome_namespace must be a non-empty string")
    if not isinstance(packet, DownstreamControlPacket):
        raise TypeError("packet must be DownstreamControlPacket")
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("attempt must be one or two")
    if frame_type not in {"receipt_data", "receipt_hop_ack"}:
        raise ValueError("control frame_type changed")
    document = {
        "schema": "autorole.intel-aggregate-edge-frame-key.v2",
        "transport_seed": transport_seed,
        "outcome_namespace": outcome_namespace,
        "logical_step": packet.logical_step,
        "logical_packet": packet.logical_packet,
        "root": _node_id(root),
        "target": packet.target,
        "link_source": _node_id(link_source),
        "link_destination": _node_id(link_destination),
        "attempt": attempt,
        "frame_type": frame_type,
    }
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / float(1 << 64)


def _empty_work() -> dict[str, int]:
    return {name: 0 for name in ACCOUNTING_FIELDS}


def _freeze(row: Mapping[str, int]) -> LinkAccounting:
    return LinkAccounting(**{name: int(row[name]) for name in ACCOUNTING_FIELDS})


def _as_work(row: LinkAccounting) -> dict[str, int]:
    if hasattr(row, "_asdict"):
        values = dict(row._asdict())
    elif is_dataclass(row):
        values = {field.name: getattr(row, field.name) for field in fields(row)}
    else:
        raise TypeError("network work must be LinkAccounting")
    if tuple(values) != ACCOUNTING_FIELDS or any(
        type(values[name]) is not int or values[name] < 0 for name in ACCOUNTING_FIELDS
    ):
        raise ValueError("network work schema or value changed")
    return values


@dataclass(frozen=True)
class DownstreamControlPacket:
    logical_step: int
    logical_packet: str
    target: str
    payload_bytes: int

    def __post_init__(self) -> None:
        _exact_nonnegative(self.logical_step, "logical_step")
        if not isinstance(self.logical_packet, str) or not self.logical_packet:
            raise ValueError("logical_packet must be a non-empty string")
        object.__setattr__(self, "target", _node_id(self.target))
        if type(self.payload_bytes) is not int or self.payload_bytes <= 0:
            raise ValueError("payload_bytes must be a positive integer")

    @property
    def semantic_key(self) -> tuple[int, str, str]:
        return (self.logical_step, self.target, self.logical_packet)


@dataclass(frozen=True)
class DownstreamControlOutcome:
    packet: DownstreamControlPacket
    path: tuple[str, ...]
    delivered: bool
    failure_hop: int | None
    latency_us: int | None
    completion_latency_us: int
    hops: tuple[HopOutcome, ...]


@dataclass(frozen=True)
class DownstreamControlResult:
    outcomes: tuple[DownstreamControlOutcome, ...]
    totals: LinkAccounting
    per_node: tuple[NodeLinkAccounting, ...]
    maximum_per_node: LinkAccounting

    def work_for(self, node: object) -> LinkAccounting:
        node_id = _node_id(node)
        for row in self.per_node:
            if row.node_id == node_id:
                return row.work
        raise KeyError(f"node is outside downstream accounting: {node_id}")


class _NetworkBatch(Protocol):
    per_node: tuple[NodeLinkAccounting, ...]


@dataclass(frozen=True)
class CombinedLinkAccounting:
    totals: LinkAccounting
    per_node: tuple[NodeLinkAccounting, ...]
    maximum_per_node: LinkAccounting

    def work_for(self, node: object) -> LinkAccounting:
        node_id = _node_id(node)
        for row in self.per_node:
            if row.node_id == node_id:
                return row.work
        raise KeyError(f"node is outside combined accounting: {node_id}")


def combine_link_accounting(
    node_ids: Iterable[object], batches: Iterable[_NetworkBatch],
) -> CombinedLinkAccounting:
    nodes = tuple(_node_id(node) for node in node_ids)
    if len(nodes) < 2 or len(set(nodes)) != len(nodes):
        raise ValueError("combined accounting requires unique nodes")
    work = {node: _empty_work() for node in nodes}
    for batch in batches:
        rows = tuple(batch.per_node)
        if tuple(row.node_id for row in rows) != nodes:
            raise ValueError("network batches do not share canonical node order")
        for row in rows:
            values = _as_work(row.work)
            for name in ACCOUNTING_FIELDS:
                work[row.node_id][name] += values[name]
    per_node = tuple(NodeLinkAccounting(node, _freeze(work[node])) for node in nodes)
    totals = _freeze({
        name: sum(getattr(row.work, name) for row in per_node)
        for name in ACCOUNTING_FIELDS
    })
    maxima = _freeze({
        name: max(getattr(row.work, name) for row in per_node)
        for name in ACCOUNTING_FIELDS
    })
    return CombinedLinkAccounting(totals, per_node, maxima)


def simulate_downstream_control(
    tree: DirectedDataTree,
    packets: Iterable[DownstreamControlPacket],
    *,
    transport_seed: int,
    max_retries: int,
    frame_overhead_bytes: int,
    ack_bytes: int,
    bitrate_bps: int = 250_000,
    propagation_delay_us: int = 1,
    ack_turnaround_us: int = 192,
    retry_backoff_us: int = 320,
    outcome_namespace: str = "intel_aggregate_downstream_control",
) -> DownstreamControlResult:
    """Route root-originated controls down exact reversed collection paths."""

    if not isinstance(tree, DirectedDataTree):
        raise TypeError("tree must be DirectedDataTree")
    _exact_nonnegative(transport_seed, "transport_seed")
    if type(max_retries) is not int or max_retries not in (0, 1):
        raise ValueError("max_retries must be zero or one")
    for name, value in (
        ("frame_overhead_bytes", frame_overhead_bytes),
        ("propagation_delay_us", propagation_delay_us),
        ("ack_turnaround_us", ack_turnaround_us),
        ("retry_backoff_us", retry_backoff_us),
    ):
        _exact_nonnegative(value, name)
    if type(ack_bytes) is not int or ack_bytes <= 0:
        raise ValueError("ack_bytes must be a positive integer")
    if type(bitrate_bps) is not int or bitrate_bps <= 0:
        raise ValueError("bitrate_bps must be a positive integer")
    if not isinstance(outcome_namespace, str) or not outcome_namespace:
        raise ValueError("outcome_namespace must be a non-empty string")
    rows = tuple(packets)
    if any(not isinstance(packet, DownstreamControlPacket) for packet in rows):
        raise TypeError("packets must contain DownstreamControlPacket values")
    if any(packet.target == tree.root or packet.target not in tree.matrix.node_ids for packet in rows):
        raise ValueError("control targets must be non-root selected nodes")
    keys = tuple(packet.semantic_key for packet in rows)
    if len(keys) != len(set(keys)):
        raise ValueError("control packets contain duplicate semantic identities")
    rows = tuple(sorted(rows, key=lambda packet: packet.semantic_key))
    work = {node: _empty_work() for node in tree.matrix.node_ids}
    received: set[tuple[tuple[int, str, str], int, str]] = set()
    outcomes: list[DownstreamControlOutcome] = []
    for packet in rows:
        path = tuple(reversed(tree.path_for(packet.target).nodes))
        origin = work[tree.root]
        origin["requested_packets"] += 1
        origin["logical_payload_bytes"] += packet.payload_bytes
        elapsed, failure_hop = 0, None
        packet_latency: int | None = None
        hop_rows: list[HopOutcome] = []
        for hop_index, (source, destination) in enumerate(zip(path, path[1:])):
            data_probability = tree.matrix.probability(source, destination)
            ack_probability = tree.matrix.probability(destination, source)
            if data_probability is None or ack_probability is None:
                raise ValueError("control path contains an unmeasured directed link")
            frame_bytes = packet.payload_bytes + frame_overhead_bytes
            data_airtime = _airtime_us(frame_bytes, bitrate_bps)
            ack_airtime = _airtime_us(ack_bytes, bitrate_bps)
            hop_elapsed, first_delivery = 0, None
            delivered, acknowledged = False, False
            attempts: list[FrameAttemptOutcome] = []
            for attempt in range(1, max_retries + 2):
                if attempt == 2:
                    work[source]["retries"] += 1
                    hop_elapsed += retry_backoff_us
                work[source]["payload_bytes"] += packet.payload_bytes
                work[source]["data_frame_bytes"] += frame_bytes
                work[source]["tx_bytes"] += frame_bytes
                work[source]["hop_attempts"] += 1
                work[destination]["rx_bytes"] += frame_bytes
                hop_elapsed += data_airtime + propagation_delay_us
                data_success = keyed_control_frame_uniform(
                    transport_seed, outcome_namespace, packet, tree.root,
                    source, destination, attempt, "receipt_data",
                ) < data_probability
                duplicate = ack_success = False
                if data_success:
                    reception_key = (packet.semantic_key, hop_index, destination)
                    duplicate = reception_key in received
                    if duplicate:
                        work[destination]["duplicate_receptions"] += 1
                        work[destination]["deduplicated_receptions"] += 1
                    else:
                        received.add(reception_key)
                        delivered, first_delivery = True, hop_elapsed
                    work[destination]["data_receptions"] += 1
                    work[destination]["ack_frame_bytes"] += ack_bytes
                    work[destination]["tx_bytes"] += ack_bytes
                    work[destination]["ack_attempts"] += 1
                    work[source]["rx_bytes"] += ack_bytes
                    hop_elapsed += ack_turnaround_us + ack_airtime + propagation_delay_us
                    ack_success = keyed_control_frame_uniform(
                        transport_seed, outcome_namespace, packet, tree.root,
                        destination, source, attempt, "receipt_hop_ack",
                    ) < ack_probability
                    if ack_success:
                        work[destination]["ack_successes"] += 1
                        acknowledged = True
                attempts.append(FrameAttemptOutcome(
                    attempt, data_success, data_success, ack_success, duplicate,
                ))
                if acknowledged:
                    break
            if not delivered:
                work[source]["hop_failures"] += 1
                failure_hop = hop_index
            elif not acknowledged:
                work[source]["unacknowledged_hops"] += 1
            hop_rows.append(HopOutcome(
                source, destination, delivered, acknowledged, len(attempts) - 1,
                first_delivery, hop_elapsed, tuple(attempts),
            ))
            if not delivered:
                elapsed += hop_elapsed
                break
            if hop_index == len(path) - 2:
                if first_delivery is None:
                    raise AssertionError("delivered control hop lacks latency")
                packet_latency = elapsed + first_delivery
            elapsed += hop_elapsed
        delivered_packet = failure_hop is None
        if delivered_packet:
            if packet_latency is None:
                raise AssertionError("delivered control packet lacks latency")
            origin["delivered_packets"] += 1
            origin["delivery_latency_us"] += packet_latency
        else:
            origin["failed_packets"] += 1
        outcomes.append(DownstreamControlOutcome(
            packet, path, delivered_packet, failure_hop,
            packet_latency if delivered_packet else None, elapsed, tuple(hop_rows),
        ))
    per_node = tuple(
        NodeLinkAccounting(node, _freeze(work[node])) for node in tree.matrix.node_ids
    )
    totals = _freeze({
        name: sum(getattr(row.work, name) for row in per_node)
        for name in ACCOUNTING_FIELDS
    })
    maxima = _freeze({
        name: max((getattr(row.work, name) for row in per_node), default=0)
        for name in ACCOUNTING_FIELDS
    })
    return DownstreamControlResult(tuple(outcomes), totals, per_node, maxima)


__all__ = [
    "CombinedLinkAccounting",
    "DownstreamControlOutcome",
    "DownstreamControlPacket",
    "DownstreamControlResult",
    "combine_link_accounting",
    "keyed_control_frame_uniform",
    "simulate_downstream_control",
]
