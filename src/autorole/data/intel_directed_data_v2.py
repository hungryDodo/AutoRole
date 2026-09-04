"""Route-comparable Intel uplink simulation with edge-stable outcome keys.

The indexed aggregate-link frontier uses the historical path-hop key schema.  A
route intervention can move a shared physical edge to another hop ordinal, so
that schema is unsuitable for paired route comparisons.  This module preserves
the same aggregate-IID transport and accounting semantics while keying each
frame by its directed edge and application identity instead.
"""

from __future__ import annotations

from dataclasses import fields
import hashlib
import json
import math
from typing import Iterable, Literal

from autorole.data.intel_directed_link import (
    AggregatePacket,
    AggregateSimulationResult,
    DirectedDataTree,
    FrameAttemptOutcome,
    HopOutcome,
    LinkAccounting,
    NodeLinkAccounting,
    PacketOutcome,
)


ACCOUNTING_FIELDS = tuple(field.name for field in fields(LinkAccounting))


def _node_id(value: object) -> str:
    if isinstance(value, bool):
        raise ValueError("node IDs must be integers or non-empty strings")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("node IDs must be integers or non-empty strings")


def _nonnegative(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _airtime_us(frame_bytes: int, bitrate_bps: int) -> int:
    return math.ceil(frame_bytes * 8_000_000 / bitrate_bps)


def _empty_work() -> dict[str, int]:
    return {name: 0 for name in ACCOUNTING_FIELDS}


def _freeze(row: dict[str, int]) -> LinkAccounting:
    return LinkAccounting(**{name: int(row[name]) for name in ACCOUNTING_FIELDS})


def keyed_data_frame_uniform_v2(
    transport_seed: int,
    outcome_namespace: str,
    packet: AggregatePacket,
    root: object,
    link_source: object,
    link_destination: object,
    attempt: int,
    frame_type: Literal["measurement_data", "measurement_hop_ack"],
) -> float:
    """Return an edge-keyed draw shared by common edges across route arms."""

    _nonnegative(transport_seed, "transport_seed")
    if not isinstance(outcome_namespace, str) or not outcome_namespace:
        raise ValueError("outcome_namespace must be a non-empty string")
    if not isinstance(packet, AggregatePacket):
        raise TypeError("packet must be AggregatePacket")
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("attempt must be one or two")
    if frame_type not in {"measurement_data", "measurement_hop_ack"}:
        raise ValueError("measurement frame_type changed")
    document = {
        "schema": "autorole.intel-aggregate-edge-frame-key.v2",
        "transport_seed": transport_seed,
        "outcome_namespace": outcome_namespace,
        "logical_step": packet.logical_step,
        "logical_packet": {
            "type": type(packet.logical_packet).__name__,
            "value": packet.logical_packet,
        },
        "packet_source": packet.source,
        "root": _node_id(root),
        "link_source": _node_id(link_source),
        "link_destination": _node_id(link_destination),
        "attempt": attempt,
        "frame_type": frame_type,
    }
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / float(1 << 64)


def simulate_directed_aggregate_v2(
    tree: DirectedDataTree,
    packets: Iterable[AggregatePacket],
    *,
    transport_seed: int,
    max_retries: int,
    frame_overhead_bytes: int,
    ack_bytes: int,
    bitrate_bps: int = 250_000,
    propagation_delay_us: int = 1,
    ack_turnaround_us: int = 192,
    retry_backoff_us: int = 320,
    outcome_namespace: str = "intel_aggregate_link_v2",
) -> AggregateSimulationResult:
    """Simulate the historical transport with a route-comparable v2 key."""

    if not isinstance(tree, DirectedDataTree):
        raise TypeError("tree must be DirectedDataTree")
    _nonnegative(transport_seed, "transport_seed")
    if type(max_retries) is not int or max_retries not in (0, 1):
        raise ValueError("max_retries must be zero or one")
    for name, value in (
        ("frame_overhead_bytes", frame_overhead_bytes),
        ("propagation_delay_us", propagation_delay_us),
        ("ack_turnaround_us", ack_turnaround_us),
        ("retry_backoff_us", retry_backoff_us),
    ):
        _nonnegative(value, name)
    if type(ack_bytes) is not int or ack_bytes <= 0:
        raise ValueError("ack_bytes must be a positive integer")
    if type(bitrate_bps) is not int or bitrate_bps <= 0:
        raise ValueError("bitrate_bps must be a positive integer")
    if not isinstance(outcome_namespace, str) or not outcome_namespace:
        raise ValueError("outcome_namespace must be a non-empty string")
    rows = tuple(packets)
    if any(not isinstance(packet, AggregatePacket) for packet in rows):
        raise TypeError("packets must contain AggregatePacket values")
    if any(packet.source not in tree.matrix.node_ids for packet in rows):
        raise ValueError("every packet source must be in the directed data tree")
    keys = tuple(packet.semantic_key for packet in rows)
    if len(keys) != len(set(keys)):
        raise ValueError("packets contain a duplicate semantic identity")
    rows = tuple(sorted(rows, key=lambda packet: packet.semantic_key))
    work = {node: _empty_work() for node in tree.matrix.node_ids}
    received: set[tuple[tuple[int, str, str], str]] = set()
    packet_outcomes: list[PacketOutcome] = []
    delivered_latencies: list[int] = []
    for packet in rows:
        path = tree.path_for(packet.source).nodes
        origin = work[packet.source]
        origin["requested_packets"] += 1
        origin["logical_payload_bytes"] += packet.payload_bytes
        elapsed, failure_hop = 0, None
        packet_latency: int | None = 0 if len(path) == 1 else None
        hop_rows: list[HopOutcome] = []
        for hop_index, (source, destination) in enumerate(zip(path, path[1:])):
            data_probability = tree.matrix.probability(source, destination)
            ack_probability = tree.matrix.probability(destination, source)
            if data_probability is None or ack_probability is None:
                raise ValueError("tree contains an unmeasured directed hop")
            frame_bytes = packet.payload_bytes + frame_overhead_bytes
            data_airtime = _airtime_us(frame_bytes, bitrate_bps)
            ack_airtime = _airtime_us(ack_bytes, bitrate_bps)
            hop_elapsed, first_delivery = 0, None
            delivered = acknowledged = False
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
                data_success = keyed_data_frame_uniform_v2(
                    transport_seed, outcome_namespace, packet, tree.root,
                    source, destination, attempt, "measurement_data",
                ) < data_probability
                duplicate = ack_success = False
                if data_success:
                    reception_key = (packet.semantic_key, destination)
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
                    ack_success = keyed_data_frame_uniform_v2(
                        transport_seed, outcome_namespace, packet, tree.root,
                        destination, source, attempt, "measurement_hop_ack",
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
                    raise AssertionError("delivered hop lacks latency")
                packet_latency = elapsed + first_delivery
            elapsed += hop_elapsed
        delivered_packet = failure_hop is None
        if delivered_packet:
            if packet_latency is None:
                raise AssertionError("delivered packet lacks latency")
            origin["delivered_packets"] += 1
            origin["delivery_latency_us"] += packet_latency
            delivered_latencies.append(packet_latency)
        else:
            origin["failed_packets"] += 1
        packet_outcomes.append(PacketOutcome(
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
    mean_latency = (
        sum(delivered_latencies) / len(delivered_latencies)
        if delivered_latencies else None
    )
    return AggregateSimulationResult(
        tuple(packet_outcomes), totals, per_node, maxima, mean_latency,
        max(delivered_latencies) if delivered_latencies else None,
        accounting_semantics=(
            "edge_stable_v2_full_intended_frame_rx_work_including_erased_frames;"
            "duplicate_data_is_charged_then_deduplicated"
        ),
    )


__all__ = ["keyed_data_frame_uniform_v2", "simulate_directed_aggregate_v2"]
