from __future__ import annotations

import pandas as pd
import pytest

from autorole.data.intel_directed_control import (
    DownstreamControlPacket,
    combine_link_accounting,
    keyed_control_frame_uniform,
    simulate_downstream_control,
)
from autorole.data.intel_directed_link import (
    AggregatePacket,
    build_directed_data_tree,
    parse_selected_prr_matrix,
    simulate_directed_aggregate,
)


def _tree():
    rows = (
        (1, 2, 1.0), (2, 1, 1.0),
        (2, 3, 1.0), (3, 2, 1.0),
        (1, 3, 0.2), (3, 1, 0.2),
    )
    matrix = parse_selected_prr_matrix(
        pd.DataFrame(rows, columns=("src", "dst", "prob")), (1, 2, 3)
    )
    return build_directed_data_tree(matrix, root=3, min_prr=0.5, max_hops=2)


def _options():
    return dict(
        transport_seed=71,
        max_retries=1,
        frame_overhead_bytes=1,
        ack_bytes=1,
        bitrate_bps=1_000_000,
        propagation_delay_us=0,
        ack_turnaround_us=0,
        retry_backoff_us=0,
        outcome_namespace="downstream-fixture",
    )


def test_control_uses_exact_reverse_collection_path_and_full_work() -> None:
    result = simulate_downstream_control(
        _tree(), (DownstreamControlPacket(4, "sink-age-pull", "1", 2),), **_options()
    )
    outcome = result.outcomes[0]

    assert outcome.path == ("3", "2", "1")
    assert outcome.delivered
    assert outcome.latency_us == 56
    assert result.totals.logical_payload_bytes == 2
    assert result.totals.data_frame_bytes == 6
    assert result.totals.ack_frame_bytes == 2
    assert result.totals.tx_bytes == result.totals.rx_bytes == 8
    assert result.work_for(3).tx_bytes == 3
    assert result.work_for(2).tx_bytes == 4
    assert result.work_for(1).tx_bytes == 1


def test_control_outcomes_are_semantic_and_order_independent() -> None:
    tree = _tree()
    packets = (
        DownstreamControlPacket(5, "receipt:1", "1", 2),
        DownstreamControlPacket(5, "receipt:2", "2", 2),
    )
    assert simulate_downstream_control(tree, packets, **_options()) == (
        simulate_downstream_control(tree, reversed(packets), **_options())
    )


def test_control_key_is_directed_edge_based_not_path_position() -> None:
    packet = DownstreamControlPacket(5, "receipt:1", "1", 2)
    first = keyed_control_frame_uniform(
        71, "edge-fixture", packet, "3", "2", "1", 1, "receipt_data"
    )
    repeated = keyed_control_frame_uniform(
        71, "edge-fixture", packet, "3", "2", "1", 1, "receipt_data"
    )
    reverse = keyed_control_frame_uniform(
        71, "edge-fixture", packet, "3", "1", "2", 1, "receipt_data"
    )

    assert first == repeated
    assert first != reverse


def test_upstream_and_downstream_work_merge_without_cross_layer_loss() -> None:
    tree = _tree()
    options = _options()
    data = simulate_directed_aggregate(
        tree,
        (AggregatePacket(7, "temperature", "1", 2),),
        **{key: value for key, value in options.items() if key != "outcome_namespace"},
        outcome_namespace="upstream-fixture",
    )
    control = simulate_downstream_control(
        tree,
        (DownstreamControlPacket(7, "receipt", "1", 2),),
        **options,
    )
    merged = combine_link_accounting(tree.matrix.node_ids, (data, control))

    assert merged.totals.tx_bytes == data.totals.tx_bytes + control.totals.tx_bytes
    assert merged.totals.rx_bytes == data.totals.rx_bytes + control.totals.rx_bytes
    assert merged.maximum_per_node.tx_bytes == max(
        merged.work_for(node).tx_bytes for node in tree.matrix.node_ids
    )
    assert merged.work_for(2).tx_bytes == (
        data.work_for(2).tx_bytes + control.work_for(2).tx_bytes
    )


def test_downstream_control_rejects_root_targets_and_duplicate_identity() -> None:
    tree = _tree()
    with pytest.raises(ValueError, match="non-root"):
        simulate_downstream_control(
            tree, (DownstreamControlPacket(1, "bad", "3", 1),), **_options()
        )
    packet = DownstreamControlPacket(1, "duplicate", "1", 1)
    with pytest.raises(ValueError, match="duplicate semantic"):
        simulate_downstream_control(tree, (packet, packet), **_options())
