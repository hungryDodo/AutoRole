"""Pure accounting and time-bound checks for routed event transport batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from autorole.sim.event_network import RadioProfile
from autorole.sim.routed_event_transport_types import (
    DeliveredPayload,
    LogicalApplicationWork,
    NodeRadioState,
    NodeTransportWork,
    PacketRouteResult,
    SemanticPacketKey,
    SenderFeedback,
)


@dataclass(frozen=True)
class _HopWorkContext:
    key: SemanticPacketKey
    path_hop: int
    payload_bytes: int


def account_logical_application_work(
    *,
    trace: Sequence[dict[str, object]],
    contexts: dict[str, _HopWorkContext],
    node_count: int,
) -> tuple[LogicalApplicationWork, ...]:
    """Count each actually attempted logical application path hop once."""

    origins = [0] * node_count
    relays = [0] * node_count
    seen: set[tuple[SemanticPacketKey, int]] = set()
    for event in trace:
        if event.get("event") != "tx_start":
            continue
        context = contexts.get(str(event.get("packet_id")))
        if context is None:
            continue
        logical_hop = (context.key, context.path_hop)
        if logical_hop in seen:
            continue
        seen.add(logical_hop)
        node = int(event["src"])
        if context.path_hop == 0:
            origins[node] += context.payload_bytes
        else:
            relays[node] += context.payload_bytes
    return tuple(
        LogicalApplicationWork(node, origins[node], relays[node])
        for node in range(node_count)
    )


def account_transport_work(
    *,
    trace: Sequence[dict[str, object]],
    contexts: dict[str, _HopWorkContext],
    states: Sequence[NodeRadioState],
    radio: RadioProfile,
    node_count: int,
) -> tuple[NodeTransportWork, ...]:
    """Reduce an immutable event trace to disjoint per-node physical work."""

    names = (
        "originated_task_payload_byte_hops",
        "originated_control_payload_byte_hops",
        "relayed_payload_byte_hops",
        "tx_frame_bytes",
        "rx_frame_bytes",
        "tx_airtime_us",
        "rx_airtime_us",
        "data_tx_attempts",
        "retry_attempts",
    )
    rows = [{name: 0 for name in names} for _ in range(node_count)]
    for event in trace:
        packet_id = event.get("packet_id")
        context = contexts.get(str(packet_id))
        if context is None:
            continue
        kind = event["event"]
        payload_bytes = context.payload_bytes
        if kind == "tx_start":
            node = int(event["src"])
            receiver = int(event["dst"])
            rows[node]["data_tx_attempts"] += 1
            rows[node]["tx_frame_bytes"] += (
                payload_bytes + radio.frame_overhead_bytes
            )
            rows[node]["tx_airtime_us"] += int(event["airtime_us"])
            if states[receiver].can_receive:
                rows[receiver]["rx_frame_bytes"] += (
                    payload_bytes + radio.frame_overhead_bytes
                )
                rows[receiver]["rx_airtime_us"] += int(event["airtime_us"])
            if context.path_hop:
                rows[node]["relayed_payload_byte_hops"] += payload_bytes
            elif context.key.packet_class == "task":
                rows[node]["originated_task_payload_byte_hops"] += payload_bytes
            else:
                rows[node]["originated_control_payload_byte_hops"] += payload_bytes
        elif kind == "ack_start":
            node = int(event["dst"])
            rows[node]["tx_frame_bytes"] += radio.ack_bytes
            rows[node]["tx_airtime_us"] += int(event["airtime_us"])
            receiver = int(event["src"])
            if states[receiver].can_receive:
                rows[receiver]["rx_frame_bytes"] += radio.ack_bytes
                rows[receiver]["rx_airtime_us"] += int(event["airtime_us"])
        elif kind == "retry_scheduled":
            rows[int(event["src"])]["retry_attempts"] += 1
    return tuple(
        NodeTransportWork(
            node=node,
            idle_listen_us=(
                max(
                    states[node].listen_window_us
                    - rows[node]["tx_airtime_us"]
                    - rows[node]["rx_airtime_us"],
                    0,
                )
                if states[node].can_receive
                else 0
            ),
            **rows[node],
        )
        for node in range(node_count)
    )


def assert_batch_bounds(
    *,
    start_time_us: int,
    deadline_us: int,
    backend_now_us: int,
    trace: Sequence[dict[str, object]],
    routes: Sequence[PacketRouteResult],
    deliveries: Sequence[DeliveredPayload],
    feedback: Sequence[SenderFeedback],
) -> None:
    """Fail closed if an event backend escapes the declared causal step cut."""

    def bounded(value: int) -> bool:
        return start_time_us <= value <= deadline_us

    if not bounded(backend_now_us):
        raise RuntimeError("event backend escaped the transport batch")
    realized_trace_times = (
        "time_us",
        "requested_time_us",
        "arrival_us",
        "resume_time_us",
        "retry_time_us",
        "scheduled_time_us",
        "received_at_us",
        "deadline_us",
    )
    for event in trace:
        for field in realized_trace_times:
            if field not in event:
                continue
            value = event[field]
            if type(value) is not int or not bounded(value):
                raise RuntimeError(f"transport trace {field} escaped the batch")
    if any(not bounded(route.completed_at_us) for route in routes):
        raise RuntimeError("route completion timestamp escaped the batch")
    if any(
        route.receiver_delivery_time_us is not None
        and not bounded(route.receiver_delivery_time_us)
        for route in routes
    ):
        raise RuntimeError("route delivery timestamp escaped the batch")
    if any(not bounded(delivery.received_at_us) for delivery in deliveries):
        raise RuntimeError("payload delivery timestamp escaped the batch")
    if any(not bounded(item.observed_at_us) for item in feedback):
        raise RuntimeError("sender feedback timestamp escaped the batch")


__all__ = [
    "account_logical_application_work",
    "account_transport_work",
    "assert_batch_bounds",
]
