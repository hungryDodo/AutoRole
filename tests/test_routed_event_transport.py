from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.physical_world import (
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)
from autorole.sim.routed_event_transport import (
    DirectedLinkAvailability,
    NodeRadioState,
    RoutedEventTransport,
    RoutedPacketRequest,
    SemanticPacketKey,
)


def _radio(*, max_retries: int = 0, bitrate_bps: int = 1_000_000) -> RadioProfile:
    return RadioProfile(
        bitrate_bps=bitrate_bps,
        frame_overhead_bytes=2,
        ack_bytes=1,
        propagation_delay_us=0,
        ack_turnaround_us=1,
        interframe_gap_us=0,
        retry_backoff_us=5,
        max_retries=max_retries,
    )


def _loss(probability: float = 0.0) -> BurstLossConfig:
    return BurstLossConfig(
        good_drop_probability=probability,
        bad_drop_probability=probability,
        good_to_bad_probability=0.0,
        bad_to_good_probability=0.0,
    )


def _two_hop_graph():
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=3,
        layout_seed=1701,
        extent_m=(80.0, 120.0),
        sensing_neighbors=2,
    ))
    pairs = sorted(
        (
            float(world.pairwise_distances_m[left, right]),
            left,
            right,
        )
        for left in range(3)
        for right in range(left + 1, 3)
    )
    radius = (pairs[1][0] + pairs[2][0]) / 2.0
    graph = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius",
        seed=1702,
        max_range_m=radius,
    ))
    src, dst = pairs[2][1:]
    probe = RoutedEventTransport(graph, transport_seed=1703, radio=_radio())
    path = probe.fixed_path(src, dst)
    assert path is not None and len(path) == 3
    return graph, src, path[1], dst


def _states(
    node_count: int, *, listen_window_us: int = 2_000
) -> tuple[NodeRadioState, ...]:
    return tuple(NodeRadioState(
        awake=True,
        listening=True,
        relay=True,
        listen_window_us=listen_window_us,
    )
                 for _ in range(node_count))


def _request(
    *,
    step: int,
    slot: int,
    src: int,
    dst: int,
    payload: bytes,
    hop_limit: int,
    packet_class: str = "task",
    deadline_us: int | None = None,
    admitted_relays: frozenset[int] = frozenset(),
) -> RoutedPacketRequest:
    return RoutedPacketRequest(
        key=SemanticPacketKey(
            step=step,
            semantic_slot=slot,
            src=src,
            dst=dst,
            packet_class=packet_class,
        ),
        payload=payload,
        hop_limit=hop_limit,
        deadline_us=deadline_us,
        admitted_relays=admitted_relays,
    )


def _execute(
    transport: RoutedEventTransport,
    requests,
    states,
    *,
    step: int,
    duration_us: int = 100_000,
    link_availability: DirectedLinkAvailability | None = None,
):
    start = step * 1_000_000
    return transport.execute_batch(
        requests,
        step=step,
        radio_states=states,
        start_time_us=start,
        deadline_us=start + duration_us,
        link_availability=link_availability,
    )


def test_two_hop_payload_requires_an_awake_listening_relay() -> None:
    graph, src, relay, dst = _two_hop_graph()
    payload = b"\x00\x81mesh\xff"
    request = _request(
        step=3, slot=7, src=src, dst=dst, payload=payload, hop_limit=2,
        admitted_relays=frozenset((relay,)),
    )
    active = _states(3)

    delivered = _execute(
        RoutedEventTransport(graph, transport_seed=31, radio=_radio()),
        (request,),
        active,
        step=3,
    )

    assert delivered.route(request.key).status == "delivered"
    assert delivered.route(request.key).path == (src, relay, dst)
    assert delivered.deliveries[0].payload == payload
    assert delivered.work_for(src).originated_task_payload_byte_hops == len(payload)
    assert delivered.work_for(relay).relayed_payload_byte_hops == len(payload)
    assert delivered.logical_work_for(src).origin_payload_bytes == len(payload)
    assert delivered.logical_work_for(relay).relay_payload_byte_hops == len(payload)

    relay_off = list(active)
    relay_off[relay] = replace(relay_off[relay], relay=False)
    blocked = _execute(
        RoutedEventTransport(graph, transport_seed=31, radio=_radio()),
        (request,),
        relay_off,
        step=3,
    )

    assert blocked.route(request.key).status == "relay_blocked"
    assert blocked.route(request.key).executed_hops == 1
    assert blocked.deliveries == ()
    assert blocked.work_for(src).tx_frame_bytes > 0
    assert blocked.work_for(relay).relayed_payload_byte_hops == 0
    assert blocked.logical_work_for(src).origin_payload_bytes == len(payload)
    assert blocked.logical_work_for(relay).relay_payload_byte_hops == 0

    sleeping = list(active)
    sleeping[relay] = NodeRadioState(False, False, False)
    unavailable = _execute(
        RoutedEventTransport(graph, transport_seed=31, radio=_radio()),
        (request,),
        sleeping,
        step=3,
    )

    assert unavailable.route(request.key).status == "dropped"
    assert unavailable.deliveries == ()
    assert unavailable.work_for(src).tx_frame_bytes > 0
    assert unavailable.work_for(relay).rx_frame_bytes == 0
    assert unavailable.logical_work_for(src).origin_payload_bytes == len(payload)

    not_listening = list(active)
    not_listening[relay] = replace(
        not_listening[relay], listening=False, listen_window_us=0
    )
    unheard = _execute(
        RoutedEventTransport(graph, transport_seed=31, radio=_radio()),
        (request,),
        not_listening,
        step=3,
    )

    assert unheard.route(request.key).status == "dropped"
    assert unheard.work_for(src).tx_frame_bytes > 0
    assert unheard.work_for(relay).rx_frame_bytes == 0
    assert unheard.logical_work_for(src).origin_payload_bytes == len(payload)


def test_receiver_delivery_is_distinct_from_delayed_sender_ack() -> None:
    graph, src, _, _ = _two_hop_graph()
    one_hop_dst = next(
        destination for source, destination, _ in graph.directed_link_distances_m
        if source == src
    )
    request = _request(
        step=5, slot=2, src=src, dst=one_hop_dst, payload=b"real", hop_limit=1
    )
    transport = RoutedEventTransport(
        graph, transport_seed=41, radio=_radio(), ack_delay_steps=2
    )

    result = _execute(transport, (request,), _states(3), step=5)

    assert result.deliveries[0].payload == b"real"
    [scheduled] = result.scheduled_sender_feedback
    assert scheduled.acknowledged is True
    assert result.deliveries[0].received_at_us < scheduled.observed_at_us
    assert transport.pop_sender_feedback(step=5, node=src) == ()
    assert transport.pop_sender_feedback(step=6, node=src) == ()
    assert transport.pop_sender_feedback(step=7, node=src) == (scheduled,)
    assert transport.pop_sender_feedback(step=7, node=src) == ()

    no_ack_states = list(_states(3))
    no_ack_states[src] = replace(
        no_ack_states[src], listening=False, listen_window_us=0
    )
    unconfirmed = _execute(
        RoutedEventTransport(graph, transport_seed=41, radio=_radio()),
        (request,),
        no_ack_states,
        step=5,
    )

    assert unconfirmed.route(request.key).status == "delivered_unconfirmed"
    assert unconfirmed.route(request.key).receiver_delivered is True
    assert unconfirmed.route(request.key).all_hops_acknowledged is False
    assert unconfirmed.deliveries[0].payload == b"real"
    assert unconfirmed.scheduled_sender_feedback[0].acknowledged is False


def test_node_outage_can_discard_ready_and_future_feedback() -> None:
    graph, src, _, _ = _two_hop_graph()
    one_hop_dst = next(
        destination
        for source, destination, _ in graph.directed_link_distances_m
        if source == src
    )
    request = _request(
        step=5, slot=17, src=src, dst=one_hop_dst, payload=b"x", hop_limit=1
    )
    transport = RoutedEventTransport(
        graph, transport_seed=43, radio=_radio(), ack_delay_steps=2
    )
    _execute(transport, (request,), _states(3), step=5)

    assert transport.pop_sender_feedback(step=6, node=src) == ()
    assert transport.discard_sender_feedback(node=src) == 1
    assert transport.pop_sender_feedback(step=7, node=src) == ()


def test_hop_limit_and_deadline_fail_without_free_delivery() -> None:
    graph, src, _, dst = _two_hop_graph()
    too_short = _request(
        step=8, slot=1, src=src, dst=dst, payload=b"h", hop_limit=1
    )
    result = _execute(
        RoutedEventTransport(graph, transport_seed=51, radio=_radio()),
        (too_short,),
        _states(3),
        step=8,
    )

    assert result.route(too_short.key).status == "outside_horizon"
    assert result.route(too_short.key).executed_hops == 0
    assert result.route(too_short.key).planned_frame_byte_hops == 8
    assert sum(row.tx_frame_bytes for row in result.work) == 0
    assert all(
        row.origin_payload_bytes == row.relay_payload_byte_hops == 0
        for row in result.logical_work
    )
    assert all(row.idle_listen_us == 2_000 for row in result.work)
    with pytest.raises(ValueError, match="hop_limit"):
        _request(
            step=8, slot=2, src=src, dst=dst, payload=b"h", hop_limit=4
        )
    oversized_window = list(_states(3))
    oversized_window[0] = replace(
        oversized_window[0], listen_window_us=100_001
    )
    with pytest.raises(ValueError, match="batch duration"):
        _execute(
            RoutedEventTransport(graph, transport_seed=51, radio=_radio()),
            (_request(
                step=8, slot=5, src=src, dst=dst, payload=b"h", hop_limit=2
            ),),
            oversized_window,
            step=8,
        )

    one_hop_dst = next(
        destination for source, destination, _ in graph.directed_link_distances_m
        if source == src
    )
    start = 9 * 1_000_000
    late = _request(
        step=9,
        slot=3,
        src=src,
        dst=one_hop_dst,
        payload=bytes(100),
        hop_limit=1,
        deadline_us=start + 10,
    )
    expired = _execute(
        RoutedEventTransport(
            graph,
            transport_seed=52,
            radio=_radio(bitrate_bps=250_000),
        ),
        (late,),
        _states(3),
        step=9,
    )

    assert expired.route(late.key).status == "deadline_expired"
    assert expired.route(late.key).attempts == 0
    assert expired.deliveries == ()
    assert expired.scheduled_sender_feedback[0].acknowledged is False
    assert sum(row.tx_frame_bytes for row in expired.work) == 0
    assert all(row.origin_payload_bytes == 0 for row in expired.logical_work)


def test_batch_order_is_canonical_and_common_keyed_draws_survive_extra_traffic() -> None:
    graph, src, relay, dst = _two_hop_graph()
    first = _request(
        step=11, slot=10, src=src, dst=dst, payload=b"first", hop_limit=2,
        admitted_relays=frozenset((relay,)),
    )
    second = _request(
        step=11, slot=4, src=dst, dst=relay, payload=b"second", hop_limit=1
    )
    radio = _radio(max_retries=2)
    loss = _loss(0.43)

    forward = _execute(
        RoutedEventTransport(
            graph, transport_seed=61, radio=radio, burst_loss=loss
        ),
        (first, second),
        _states(3),
        step=11,
    )
    reversed_input = _execute(
        RoutedEventTransport(
            graph, transport_seed=61, radio=radio, burst_loss=loss
        ),
        (second, first),
        _states(3),
        step=11,
    )

    assert forward == reversed_input

    common_only = _execute(
        RoutedEventTransport(
            graph, transport_seed=61, radio=radio, burst_loss=loss
        ),
        (first,),
        _states(3),
        step=11,
    ).route(first.key)
    with_extra = forward.route(first.key)
    assert (
        with_extra.status,
        with_extra.attempts,
        with_extra.retries,
        with_extra.receiver_delivered,
        with_extra.all_hops_acknowledged,
    ) == (
        common_only.status,
        common_only.attempts,
        common_only.retries,
        common_only.receiver_delivered,
        common_only.all_hops_acknowledged,
    )


def test_per_node_ledger_separates_task_control_relay_and_radio_work() -> None:
    graph, src, relay, dst = _two_hop_graph()
    task = _request(
        step=13, slot=1, src=src, dst=dst, payload=b"abc", hop_limit=2,
        admitted_relays=frozenset((relay,)),
    )
    control = _request(
        step=13,
        slot=2,
        src=dst,
        dst=relay,
        payload=b"xy",
        hop_limit=1,
        packet_class="control",
    )
    result = _execute(
        RoutedEventTransport(graph, transport_seed=71, radio=_radio()),
        (task, control),
        _states(3, listen_window_us=5_000),
        step=13,
    )

    assert result.route(task.key).status == "delivered"
    assert result.route(control.key).status == "delivered"
    assert sum(row.originated_task_payload_byte_hops for row in result.work) == 3
    assert sum(row.originated_control_payload_byte_hops for row in result.work) == 2
    assert sum(row.relayed_payload_byte_hops for row in result.work) == 3
    assert sum(row.origin_payload_bytes for row in result.logical_work) == 5
    assert sum(row.relay_payload_byte_hops for row in result.logical_work) == 3
    assert result.planned_frame_byte_hops == sum(
        row.tx_frame_bytes for row in result.work
    )
    assert sum(row.data_tx_attempts for row in result.work) == 3
    assert sum(row.retry_attempts for row in result.work) == 0
    assert sum(row.tx_frame_bytes for row in result.work) == sum(
        row.rx_frame_bytes for row in result.work
    )
    assert all(0 <= row.idle_listen_us <= 5_000 for row in result.work)
    assert any(row.idle_listen_us < 5_000 for row in result.work)

    quiet_states = tuple(
        NodeRadioState(True, True, False, window)
        for window in (101, 202, 303)
    )
    quiet = _execute(
        RoutedEventTransport(graph, transport_seed=72, radio=_radio()),
        (),
        quiet_states,
        step=14,
    )
    assert [row.idle_listen_us for row in quiet.work] == [101, 202, 303]


def test_packet_deadline_and_every_realized_timestamp_stay_inside_batch() -> None:
    graph, src, _, _ = _two_hop_graph()
    dst = next(
        destination
        for source, destination, _ in graph.directed_link_distances_m
        if source == src
    )
    step = 17
    start = step * 1_000_000
    batch_deadline = start + 2_000

    for invalid_deadline in (start - 1, batch_deadline + 1):
        request = _request(
            step=step,
            slot=invalid_deadline - start + 10,
            src=src,
            dst=dst,
            payload=b"bounds",
            hop_limit=1,
            deadline_us=invalid_deadline,
        )
        with pytest.raises(ValueError, match="within the transport batch"):
            RoutedEventTransport(
                graph, transport_seed=81, radio=_radio()
            ).execute_batch(
                (request,),
                step=step,
                radio_states=_states(3, listen_window_us=2_000),
                start_time_us=start,
                deadline_us=batch_deadline,
            )

    request = _request(
        step=step,
        slot=9,
        src=src,
        dst=dst,
        payload=b"bounded",
        hop_limit=1,
        deadline_us=batch_deadline,
    )
    result = RoutedEventTransport(
        graph, transport_seed=82, radio=_radio()
    ).execute_batch(
        (request,),
        step=step,
        radio_states=_states(3, listen_window_us=2_000),
        start_time_us=start,
        deadline_us=batch_deadline,
    )

    assert all(
        start <= int(event["time_us"]) <= batch_deadline
        for event in result.trace
    )
    route = result.route(request.key)
    assert start <= route.completed_at_us <= batch_deadline
    assert route.receiver_delivery_time_us is not None
    assert start <= route.receiver_delivery_time_us <= batch_deadline
    assert all(
        start <= delivery.received_at_us <= batch_deadline
        for delivery in result.deliveries
    )
    assert all(
        start <= feedback.observed_at_us <= batch_deadline
        for feedback in result.scheduled_sender_feedback
    )


def test_listening_receiver_is_charged_once_for_successful_or_lost_frames() -> None:
    graph, src, _, _ = _two_hop_graph()
    dst = next(
        destination
        for source, destination, _ in graph.directed_link_distances_m
        if source == src
    )
    payload = b"radio-work"
    request = _request(
        step=18, slot=1, src=src, dst=dst, payload=payload, hop_limit=1
    )
    radio = _radio(max_retries=0)
    states = _states(3, listen_window_us=2_000)

    delivered = _execute(
        RoutedEventTransport(
            graph,
            transport_seed=91,
            radio=radio,
            burst_loss=_loss(0.0),
        ),
        (request,),
        states,
        step=18,
    )
    lost = _execute(
        RoutedEventTransport(
            graph,
            transport_seed=91,
            radio=radio,
            burst_loss=_loss(1.0),
        ),
        (request,),
        states,
        step=18,
    )

    expected_data_bytes = len(payload) + radio.frame_overhead_bytes
    expected_data_airtime = radio.data_airtime_us(len(payload))
    for result in (delivered, lost):
        receiver_work = result.work_for(dst)
        assert receiver_work.rx_frame_bytes == expected_data_bytes
        assert receiver_work.rx_airtime_us == expected_data_airtime
    assert delivered.work_for(src).rx_frame_bytes == radio.ack_bytes
    assert delivered.work_for(src).rx_airtime_us == radio.ack_airtime_us()
    assert lost.work_for(src).rx_frame_bytes == 0
    assert lost.work_for(src).rx_airtime_us == 0
