from __future__ import annotations

import numpy as np
import pytest

from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.event_network import BurstLossConfig, RadioProfile


def _radio(*, max_retries: int = 0) -> RadioProfile:
    return RadioProfile(
        bitrate_bps=1_000_000,
        frame_overhead_bytes=2,
        ack_bytes=1,
        propagation_delay_us=0,
        ack_turnaround_us=0,
        interframe_gap_us=0,
        retry_backoff_us=10,
        max_retries=max_retries,
    )


@pytest.mark.parametrize("node_count", [5, 10, 20])
def test_ring_neighborhoods_scale_without_changing_hop_semantics(node_count: int) -> None:
    simulator = CausalMeshSimulator(
        node_count=node_count,
        topology="ring",
        seed=17,
        radio=_radio(),
    )

    assert simulator.nodes_within_hops(0, 0) == (0,)
    assert simulator.nodes_within_hops(0, 1) == (0, 1, node_count - 1)
    assert len(simulator.nodes_within_hops(0, 2)) == min(node_count, 5)
    assert simulator.resolve_horizon("adaptive", adaptive_hops=3) == 3


def test_causal_view_is_prior_only_and_horizon_bounded() -> None:
    simulator = CausalMeshSimulator(
        node_count=5,
        topology="line",
        seed=3,
        radio=_radio(),
    )
    history = np.arange(4 * 5 * 2, dtype=np.float32).reshape(4, 5, 2)

    view = simulator.causal_view(history, observer=2, step=3, horizon=1)

    assert view.source_step == 2
    assert view.node_ids == (2, 1, 3)
    assert view.hop_distances == (0, 1, 1)
    np.testing.assert_array_equal(view.values, history[2, [2, 1, 3]])
    assert not np.shares_memory(view.values, history)
    with pytest.raises(ValueError, match="prior step"):
        simulator.causal_view(history, observer=2, step=0, horizon=1)
    with pytest.raises(ValueError, match="adaptive_hops"):
        simulator.causal_view(history, observer=2, step=3, horizon="adaptive")


def test_three_hop_route_accounts_data_ack_latency_and_listening() -> None:
    simulator = CausalMeshSimulator(
        node_count=5,
        topology="line",
        seed=5,
        radio=_radio(),
    )

    route = simulator.route_payload(0, 3, payload_bytes=3, horizon=3)

    assert route.status == "delivered"
    assert route.path == (0, 1, 2, 3)
    assert route.planned_hops == route.executed_hops == route.successful_hops == 3
    assert route.attempts == 3
    assert route.retries == 0
    # Each hop transmits/receives a 5-byte data frame and a 1-byte ACK.
    assert route.tx_byte_hops == 18
    assert route.rx_byte_hops == 18
    assert route.rx_listening_us == 144
    assert route.latency_us == 144
    assert simulator.accounting().delivered_packets == 1


def test_horizon_zero_and_too_small_horizon_never_touch_the_radio() -> None:
    simulator = CausalMeshSimulator(
        node_count=5,
        topology="line",
        seed=7,
        radio=_radio(),
    )

    local = simulator.route_payload(2, 2, payload_bytes=8, horizon=0)
    blocked = simulator.route_payload(0, 3, payload_bytes=8, horizon=2)

    assert local.status == "local"
    assert blocked.status == "outside_horizon"
    assert blocked.attempts == blocked.tx_byte_hops == blocked.rx_listening_us == 0
    totals = simulator.accounting()
    assert totals.logical_packets == 2
    assert totals.delivered_packets == 1
    assert totals.dropped_packets == 1
    assert totals.tx_byte_hops == totals.rx_byte_hops == 0


def test_drop_retries_are_deterministic_and_charged_per_attempt() -> None:
    loss = BurstLossConfig(
        good_drop_probability=1.0,
        bad_drop_probability=1.0,
        good_to_bad_probability=0.0,
        bad_to_good_probability=0.0,
    )
    simulator = CausalMeshSimulator(
        node_count=5,
        topology="line",
        seed=11,
        radio=_radio(max_retries=2),
        burst_loss=loss,
    )

    route = simulator.route_payload(
        0,
        1,
        payload_bytes=3,
        horizon="adaptive",
        adaptive_hops=1,
    )

    assert route.status == "dropped"
    assert route.attempts == 3
    assert route.retries == 2
    assert route.tx_byte_hops == 15
    assert route.rx_byte_hops == 0
    assert route.rx_listening_us == 120
    assert route.latency_us == 140
    totals = simulator.accounting()
    assert totals.retry_attempts == 2
    assert totals.dropped_packets == 1
    assert totals.packet_attempts == 3


def test_invalid_scale_and_horizon_fail_clearly() -> None:
    with pytest.raises(ValueError, match="node_count"):
        CausalMeshSimulator(node_count=1)
    simulator = CausalMeshSimulator(node_count=5, topology="ring")
    with pytest.raises(ValueError, match="0, 1, 2, or 3"):
        simulator.nodes_within_hops(0, 4)
    with pytest.raises(ValueError, match="adaptive_hops"):
        simulator.resolve_horizon("adaptive")
