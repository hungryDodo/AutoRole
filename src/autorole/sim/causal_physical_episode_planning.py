"""Pure packet and relay-admission planning for causal physical episodes."""

from __future__ import annotations

from typing import Sequence

from autorole.sim.episode_types import (
    FastDecision,
    PostSenseContext,
    PowerIntent,
    validate_fast_decision,
)
from autorole.sim.resource_accounting import ResourceCostModel
from autorole.sim.resource_control import ResourceController
from autorole.sim.routed_event_transport import RoutedEventTransport
from autorole.sim.routed_event_transport_types import (
    RoutedPacketRequest,
    SemanticPacketKey,
)


def plan_routed_requests(
    *,
    step: int,
    node_count: int,
    decisions: tuple[FastDecision, ...],
    post_sense: tuple[PostSenseContext, ...],
    intents: tuple[PowerIntent, ...],
    controllers: Sequence[ResourceController],
    transport: RoutedEventTransport,
    cost_model: ResourceCostModel,
) -> tuple[tuple[RoutedPacketRequest, ...], tuple[int, ...]]:
    """Build canonical requests and a capacity-bounded relay-prefix plan."""

    packet_rows: list[
        tuple[SemanticPacketKey, FastDecision, tuple[int, ...] | None]
    ] = []
    for node, (decision, post, intent) in enumerate(
        zip(decisions, post_sense, intents)
    ):
        validate_fast_decision(decision, intent, post.action_mask)
        if not decision.transmit:
            continue
        assert decision.destination is not None
        assert decision.semantic_slot is not None
        assert decision.packet_class is not None
        if not 0 <= decision.destination < node_count:
            raise ValueError("packet destination is outside the episode")
        if decision.destination == node:
            raise ValueError("self-addressed packets are forbidden")
        key = SemanticPacketKey(
            step,
            decision.semantic_slot,
            node,
            decision.destination,
            decision.packet_class,
        )
        packet_rows.append(
            (key, decision, transport.fixed_path(node, decision.destination))
        )
    if len({row[0] for row in packet_rows}) != len(packet_rows):
        raise ValueError("fast decisions contain duplicate semantic packet keys")

    accepted = {key: set() for key, _, _ in packet_rows}
    planned = [0] * node_count
    capacities = [
        _relay_capacity(node, decisions[node], intents, controllers, cost_model)
        for node in range(node_count)
    ]
    for key, decision, path in sorted(packet_rows, key=lambda row: row[0]):
        if path is None or len(path) - 1 > decision.hop_limit:
            continue
        payload_bytes = decision.payload_bytes
        for relay in path[1:-1]:
            maximum = controllers[relay].snapshot.resource_state.max_payload_bytes
            if payload_bytes > maximum or payload_bytes > capacities[relay]:
                break
            accepted[key].add(relay)
            planned[relay] += payload_bytes
            capacities[relay] -= payload_bytes
    requests = tuple(
        RoutedPacketRequest(
            key=key,
            payload=decision.payload or b"",
            hop_limit=decision.hop_limit,
            admitted_relays=frozenset(accepted[key]),
        )
        for key, decision, _ in sorted(packet_rows, key=lambda row: row[0])
    )
    return requests, tuple(planned)


def _relay_capacity(
    node: int,
    origin: FastDecision,
    intents: tuple[PowerIntent, ...],
    controllers: Sequence[ResourceController],
    costs: ResourceCostModel,
) -> int:
    if not intents[node].relay_ready:
        return 0
    snapshot = controllers[node].snapshot
    remaining = snapshot.remaining
    origin_bytes = origin.payload_bytes
    capacities = [
        remaining.relay_logical_byte_hops,
        max(remaining.tx_bytes - origin_bytes, 0),
    ]
    relay_compute = costs.relay_compute_units_per_logical_byte_hop
    if relay_compute:
        capacities.append(remaining.compute_units // relay_compute)
    battery_after_origin = max(
        snapshot.battery_units - origin_bytes * costs.battery_per_tx_byte, 0
    )
    battery_per_relay_byte = (
        relay_compute * costs.battery_per_compute_unit + costs.battery_per_tx_byte
    )
    if battery_per_relay_byte:
        capacities.append(battery_after_origin // battery_per_relay_byte)
    return min(capacities)


__all__ = ["plan_routed_requests"]
