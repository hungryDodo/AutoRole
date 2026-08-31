from __future__ import annotations

import pytest

from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.physical_world import PhysicalWorld, PhysicalWorldSpec, RadioGraphSpec
from autorole.sim.routed_event_transport import (
    DirectedLinkAvailability,
    NodeRadioState,
    RoutedEventTransport,
    RoutedPacketRequest,
    SemanticPacketKey,
)


def _radio(*, max_retries: int = 0) -> RadioProfile:
    return RadioProfile(
        bitrate_bps=1_000_000,
        frame_overhead_bytes=2,
        ack_bytes=1,
        propagation_delay_us=0,
        ack_turnaround_us=1,
        interframe_gap_us=0,
        retry_backoff_us=5,
        max_retries=max_retries,
    )


def _loss(probability: float) -> BurstLossConfig:
    return BurstLossConfig(
        good_drop_probability=probability,
        bad_drop_probability=probability,
        good_to_bad_probability=0.0,
        bad_to_good_probability=0.0,
    )


def _graphs():
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=3,
        layout_seed=1701,
        extent_m=(80.0, 120.0),
        sensing_neighbors=2,
    ))
    pairs = sorted(
        (float(world.pairwise_distances_m[a, b]), a, b)
        for a in range(3)
        for b in range(a + 1, 3)
    )
    connected = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius",
        seed=1702,
        max_range_m=(pairs[1][0] + pairs[2][0]) / 2.0,
    ))
    src, dst = pairs[2][1:]
    probe = RoutedEventTransport(connected, transport_seed=1703, radio=_radio())
    path = probe.fixed_path(src, dst)
    assert path is not None and len(path) == 3
    return connected, src, path[1], dst


def _states() -> tuple[NodeRadioState, ...]:
    return tuple(NodeRadioState(True, True, True, 2_000) for _ in range(3))


def _request(
    *,
    step: int,
    slot: int,
    src: int,
    dst: int,
    payload: bytes = b"data",
    hop_limit: int = 2,
    admitted_relays: frozenset[int] = frozenset(),
) -> RoutedPacketRequest:
    return RoutedPacketRequest(
        key=SemanticPacketKey(step, slot, src, dst),
        payload=payload,
        hop_limit=hop_limit,
        admitted_relays=admitted_relays,
    )


def _execute(
    transport: RoutedEventTransport,
    requests,
    *,
    step: int,
    states=None,
    link_availability=None,
):
    start = step * 1_000_000
    return transport.execute_batch(
        requests,
        step=step,
        radio_states=_states() if states is None else states,
        start_time_us=start,
        deadline_us=start + 100_000,
        link_availability=link_availability,
    )


def _assert_logical_zero(result) -> None:
    assert all(
        row.origin_payload_bytes == row.relay_payload_byte_hops == 0
        for row in result.logical_work
    )


def test_no_attempt_means_no_logical_origin_work() -> None:
    connected, src, relay, dst = _graphs()
    unreachable = _request(step=0, slot=0, src=0, dst=1, hop_limit=3)
    unreachable_transport = RoutedEventTransport(
        connected, transport_seed=1, radio=_radio()
    )
    unreachable_transport._adjacency = tuple(() for _ in range(3))
    unreachable_result = _execute(
        unreachable_transport,
        (unreachable,),
        step=0,
    )
    assert unreachable_result.route(unreachable.key).status == "unreachable"
    _assert_logical_zero(unreachable_result)

    sleeping_states = list(_states())
    sleeping_states[src] = NodeRadioState(False, False, False)
    asleep = _request(
        step=1,
        slot=0,
        src=src,
        dst=dst,
        admitted_relays=frozenset((relay,)),
    )
    asleep_result = _execute(
        RoutedEventTransport(connected, transport_seed=2, radio=_radio()),
        (asleep,),
        step=1,
        states=sleeping_states,
    )
    assert asleep_result.route(asleep.key).status == "source_asleep"
    _assert_logical_zero(asleep_result)

    local = _request(step=2, slot=0, src=src, dst=src, hop_limit=0)
    local_result = _execute(
        RoutedEventTransport(connected, transport_seed=3, radio=_radio()),
        (local,),
        step=2,
    )
    assert local_result.route(local.key).status == "delivered"
    assert local_result.route(local.key).executed_hops == 0
    _assert_logical_zero(local_result)


def test_retry_inclusive_physical_work_is_deduplicated_in_logical_work() -> None:
    graph, src, relay, dst = _graphs()
    payload = b"retry"
    request = _request(
        step=3,
        slot=0,
        src=src,
        dst=dst,
        payload=payload,
        admitted_relays=frozenset((relay,)),
    )
    first_hop_drop = _execute(
        RoutedEventTransport(
            graph,
            transport_seed=4,
            radio=_radio(max_retries=2),
            burst_loss=_loss(1.0),
        ),
        (request,),
        step=3,
    )
    assert first_hop_drop.route(request.key).status == "dropped"
    assert first_hop_drop.work_for(src).retry_attempts == 2
    assert first_hop_drop.work_for(src).originated_task_payload_byte_hops == 3 * len(payload)
    assert first_hop_drop.logical_work_for(src).origin_payload_bytes == len(payload)
    assert first_hop_drop.logical_work_for(relay).relay_payload_byte_hops == 0

    second_hop_drop = _execute(
        RoutedEventTransport(
            graph, transport_seed=5, radio=_radio(max_retries=2)
        ),
        (request,),
        step=3,
        link_availability=DirectedLinkAvailability(
            step=3, unavailable_links=frozenset(((relay, dst),))
        ),
    )
    assert second_hop_drop.route(request.key).status == "dropped"
    assert second_hop_drop.work_for(relay).retry_attempts == 2
    assert second_hop_drop.work_for(relay).relayed_payload_byte_hops == 3 * len(payload)
    assert second_hop_drop.logical_work_for(src).origin_payload_bytes == len(payload)
    assert second_hop_drop.logical_work_for(relay).relay_payload_byte_hops == len(payload)


def test_per_packet_relay_admission_is_canonical_and_stops_unadmitted_work() -> None:
    graph, src, relay, dst = _graphs()
    accepted = _request(
        step=4,
        slot=0,
        src=src,
        dst=dst,
        admitted_relays=frozenset((relay,)),
    )
    rejected = _request(step=4, slot=1, src=src, dst=dst)

    forward = _execute(
        RoutedEventTransport(graph, transport_seed=6, radio=_radio()),
        (accepted, rejected),
        step=4,
    )
    reverse = _execute(
        RoutedEventTransport(graph, transport_seed=6, radio=_radio()),
        (rejected, accepted),
        step=4,
    )
    assert forward == reverse
    assert forward.route(accepted.key).status == "delivered"
    assert forward.route(rejected.key).status == "relay_blocked"
    assert forward.route(rejected.key).admitted_relays == frozenset()
    assert forward.logical_work_for(src).origin_payload_bytes == 8
    assert forward.logical_work_for(relay).relay_payload_byte_hops == 4

    invalid = _request(
        step=5,
        slot=0,
        src=src,
        dst=dst,
        admitted_relays=frozenset((src,)),
    )
    with pytest.raises(ValueError, match="continuous fixed-path prefix"):
        _execute(
            RoutedEventTransport(graph, transport_seed=7, radio=_radio()),
            (invalid,),
            step=5,
        )


def test_reverse_link_gate_preserves_delivery_and_charges_ack_receive() -> None:
    graph, src, _, _ = _graphs()
    dst = next(
        target for source, target, _ in graph.directed_link_distances_m
        if source == src
    )
    radio = _radio()
    request = _request(
        step=20, slot=1, src=src, dst=dst, payload=b"ack", hop_limit=1
    )
    result = _execute(
        RoutedEventTransport(graph, transport_seed=111, radio=radio),
        (request,),
        step=20,
        link_availability=DirectedLinkAvailability(
            step=20, unavailable_links=frozenset(((dst, src),))
        ),
    )

    route = result.route(request.key)
    assert route.status == "delivered_unconfirmed"
    assert route.receiver_delivered is True
    assert route.all_hops_acknowledged is False
    assert result.deliveries[0].payload == b"ack"
    assert result.work_for(src).rx_frame_bytes == radio.ack_bytes
    assert result.work_for(src).rx_airtime_us == radio.ack_airtime_us()
    [feedback] = result.scheduled_sender_feedback
    assert feedback.acknowledged is False
    assert feedback.packet_status == "delivered_unconfirmed"


def test_relay_admission_must_be_a_continuous_path_prefix(monkeypatch) -> None:
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=4,
        layout_seed=1711,
        extent_m=(40.0, 40.0),
        sensing_neighbors=3,
    ))
    graph = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=1712, max_range_m=100.0
    ))
    transport = RoutedEventTransport(graph, transport_seed=1713, radio=_radio())
    monkeypatch.setattr(transport, "fixed_path", lambda src, dst: (0, 1, 2, 3))
    request = RoutedPacketRequest(
        key=SemanticPacketKey(6, 0, 0, 3),
        payload=b"x",
        hop_limit=3,
        admitted_relays=frozenset((2,)),
    )
    states = tuple(NodeRadioState(True, True, True, 2_000) for _ in range(4))

    with pytest.raises(ValueError, match="continuous fixed-path prefix"):
        _execute(transport, (request,), step=6, states=states)
    assert transport._used_keys == set()
