from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from autorole.sim.routed_event_transport import (
    DirectedLinkAvailability,
    RoutedEventTransport,
)
from test_routed_event_transport import (
    _execute,
    _radio,
    _request,
    _states,
    _two_hop_graph,
)


def test_directed_link_gate_blocks_data_without_free_receiver_or_fault_truth() -> None:
    graph, src, relay, dst = _two_hop_graph()
    step = 19
    request = _request(
        step=step,
        slot=1,
        src=src,
        dst=dst,
        payload=b"gated",
        hop_limit=2,
        admitted_relays=frozenset((relay,)),
    )
    mutable_links = {(src, relay)}
    gate = DirectedLinkAvailability(step=step, unavailable_links=mutable_links)
    mutable_links.clear()
    assert gate.unavailable_links == frozenset(((src, relay),))
    with pytest.raises(FrozenInstanceError):
        gate.step = step + 1

    with pytest.raises(ValueError, match="step must match"):
        _execute(
            RoutedEventTransport(graph, transport_seed=101, radio=_radio()),
            (request,),
            _states(3),
            step=step,
            link_availability=DirectedLinkAvailability(
                step=step + 1, unavailable_links={(src, relay)}
            ),
        )

    result = _execute(
        RoutedEventTransport(graph, transport_seed=101, radio=_radio()),
        (request,),
        _states(3),
        step=step,
        link_availability=gate,
    )

    route = result.route(request.key)
    assert route.path == (src, relay, dst)
    assert route.status == "dropped"
    assert route.executed_hops == 1
    assert result.work_for(src).tx_frame_bytes > 0
    assert result.logical_work_for(src).origin_payload_bytes == len(request.payload)
    assert result.work_for(relay).rx_frame_bytes == (
        len(request.payload) + _radio().frame_overhead_bytes
    )
    [feedback] = result.scheduled_sender_feedback
    assert feedback.acknowledged is False
    assert feedback.packet_status == "dropped"
