from __future__ import annotations

import numpy as np
import pytest

from autorole.data.spatial_event_network import (
    KeyedFrameTransport,
    MomentSummary,
    TopKSummary,
    build_geometry_tree,
    merge_moments,
    merge_topk,
    quantized_coordinates,
)
from autorole.sim.event_network_types import BurstLossConfig, RadioProfile
from autorole.sim.event_network import DetailedEventNetworkBackend
from autorole.sim.event_network_types import NetworkScenario, TxRequest
from autorole.sim.keyed_link_outcomes import KeyedLinkOutcomes, KeyedPacketIdentity


def _coords() -> np.ndarray:
    return np.asarray([
        [0.0, 0.0], [1.0, 0.0], [2.0, 0.0],
        [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
    ])


def test_geometry_tree_binds_distinct_coordinate_radio_and_data_layers() -> None:
    tree = build_geometry_tree(_coords(), neighbors=2, maximum_hops=3)
    assert tree.node_count == 6
    assert len({tree.coordinate_sha256, tree.radio_graph_sha256, tree.data_tree_sha256}) == 3
    assert tree.maximum_depth <= 3
    assert all(path[0] == node and path[-1] == tree.root for node, path in enumerate(tree.path_to_root))
    for node, parent in enumerate(tree.parent):
        if parent >= 0:
            assert parent in tree.neighbors[node]
            assert node in tree.neighbors[parent]


def test_geometry_tree_is_outcome_blind_and_coordinate_sensitive() -> None:
    first = build_geometry_tree(_coords(), neighbors=2, maximum_hops=3)
    second = build_geometry_tree(_coords(), neighbors=2, maximum_hops=3)
    changed = _coords().copy()
    changed[-1, 0] += 0.2
    third = build_geometry_tree(changed, neighbors=2, maximum_hops=3)
    assert first == second
    assert first.coordinate_sha256 != third.coordinate_sha256
    assert first.radio_graph_sha256 != third.radio_graph_sha256


def test_moment_wire_format_is_fixed_size_additive_and_bounded() -> None:
    qcoords = quantized_coordinates(_coords())
    left = merge_moments(80, tuple(int(v) for v in qcoords[0]), (), trigger_code=51)
    right = merge_moments(100, tuple(int(v) for v in qcoords[5]), (), trigger_code=51)
    merged = merge_moments(None, (0, 0), (left, right), trigger_code=51)
    assert len(merged.encode()) == 9
    assert MomentSummary.decode(merged.encode()) == merged
    assert merged.weight == 78
    assert merged.contributors == 2
    with pytest.raises(OverflowError):
        MomentSummary(0x10000, 0, 0, 0)


def test_topk_wire_format_is_exact_and_stably_tied() -> None:
    left = merge_topk(3, 90, (), trigger_code=51, k=2)
    right = merge_topk(1, 90, (), trigger_code=51, k=2)
    merged = merge_topk(4, 80, (left, right), trigger_code=51, k=2)
    assert merged.entries == ((1, 90), (3, 90))
    assert TopKSummary.decode(merged.encode()) == merged
    assert len(merged.encode()) == 5


def test_keyed_frame_transport_is_reproducible_and_protocol_order_independent() -> None:
    radio = RadioProfile(max_retries=2)
    loss = BurstLossConfig(
        good_drop_probability=0.2, bad_drop_probability=0.6,
        good_to_bad_probability=0.1, bad_to_good_probability=0.5,
    )
    def execute(order: tuple[int, ...]):
        transport = KeyedFrameTransport(3, seed=91, radio=radio, loss=loss, receive_window_us=2000)
        rows = {}
        for slot in order:
            rows[slot] = transport.send(
                step=7, logical_packet=slot, origin=slot % 2, final_dst=2,
                path_hop=0, src=slot % 2, dst=2, payload=bytes((slot % 255,)),
                origin_frame=True,
            )
        return rows
    assert execute((10, 11, 12)) == execute((12, 10, 11))


def test_keyed_transport_counts_full_frames_retries_and_receive_windows() -> None:
    transport = KeyedFrameTransport(
        2, seed=1, radio=RadioProfile(max_retries=0),
        loss=BurstLossConfig(), receive_window_us=2000,
    )
    outcome = transport.send(
        step=0, logical_packet=1, origin=0, final_dst=1, path_hop=0,
        src=0, dst=1, payload=b"x", origin_frame=True,
    )
    totals = transport.work.summary()["totals"]
    assert outcome.delivered and outcome.acknowledged
    assert totals["origin_payload_bytes"] == 1
    assert totals["tx_frame_bytes"] == totals["rx_frame_bytes"] == 15
    assert totals["data_frame_bytes"] == 10
    assert totals["ack_frame_bytes"] == 5
    assert totals["attempts"] == 1 and totals["retries"] == 0
    assert totals["scheduled_receive_window_us"] == 2000


def test_analytic_one_hop_matches_the_repository_event_backend_without_contention() -> None:
    radio, loss, identity = RadioProfile(max_retries=2), BurstLossConfig(), KeyedPacketIdentity(
        logical_step=4, logical_packet=9, packet_src=0, packet_dst=1,
        path_hop=0, link_src=0, link_dst=1,
    )
    analytic = KeyedFrameTransport(2, seed=77, radio=radio, loss=loss, receive_window_us=2000)
    ours = analytic.send(
        step=4, logical_packet=9, origin=0, final_dst=1, path_hop=0,
        src=0, dst=1, payload=b"x", origin_frame=True,
    )
    backend = DetailedEventNetworkBackend(
        NetworkScenario(2, ((0, 1), (1, 0)), seed=77), radio, loss,
        keyed_outcomes=KeyedLinkOutcomes(77),
    )
    backend.submit(
        TxRequest("one-hop", 0, 0, 1, b"x", ack=True),
        outcome_keys={"one-hop": identity},
    )
    event = backend.run_until_idle()[0]
    assert (ours.delivered, ours.attempts, ours.retries, ours.delivery_latency_us) == (
        event.payload is not None, event.attempts, event.retries, event.latency_us,
    )
