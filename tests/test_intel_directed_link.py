from __future__ import annotations

import pandas as pd
import pytest
import numpy as np

from autorole.data import intel_directed_link, intel_load_aware_tree

from autorole.data.intel_directed_link import (
    AGGREGATE_IID_SENSITIVITY,
    AggregatePacket,
    build_directed_data_tree,
    keyed_frame_uniform,
    parse_selected_prr_matrix,
    simulate_directed_aggregate,
)
from autorole.data.intel_load_aware_tree import (
    OBJECTIVE_ORDER,
    build_validation_rate_aware_collection_tree,
    end_to_end_delivery_probabilities,
)


def _matrix(rows, nodes):
    frame = pd.DataFrame(rows, columns=("src", "dst", "prob"))
    return parse_selected_prr_matrix(frame, nodes)


def test_node_id_shared_helper_identity_and_boundaries() -> None:
    assert intel_load_aware_tree._node_id is intel_directed_link._node_id
    assert intel_load_aware_tree._node_id(np.int64(7)) == "7"
    assert intel_load_aware_tree._node_id("  node  ") == "node"
    for value in (True, False, "", "  ", None):
        with pytest.raises(ValueError, match="node IDs must be integers or non-empty strings"):
            intel_load_aware_tree._node_id(value)


def test_asymmetric_prr_and_static_path_probabilities_are_preserved() -> None:
    matrix = _matrix(((1, 2, 0.8), (2, 1, 0.25)), (2, 1))
    tree = build_directed_data_tree(matrix, root=2, min_prr=0.2, max_hops=1)
    path = tree.path_for(1)

    assert matrix.node_ids == ("1", "2")
    assert matrix.probability(1, 2) == pytest.approx(0.8)
    assert matrix.probability(2, 1) == pytest.approx(0.25)
    assert path.nodes == ("1", "2")
    assert path.end_to_end_data_probability == pytest.approx(0.8)
    assert path.end_to_end_ack_probability == pytest.approx(0.25)
    assert path.bidirectional_etx == pytest.approx(5.0)
    assert tree.end_to_end_data_probabilities["1"] == pytest.approx(0.8)
    assert tree.end_to_end_ack_probabilities["1"] == pytest.approx(0.25)
    assert matrix.link_semantics == AGGREGATE_IID_SENSITIVITY
    assert matrix.native_trace is False


def test_bidirectional_etx_selects_deterministic_bounded_path() -> None:
    rows = (
        (1, 3, 0.4), (3, 1, 0.4),
        (1, 2, 0.9), (2, 1, 0.9),
        (2, 3, 0.9), (3, 2, 0.9),
    )
    forward = build_directed_data_tree(
        _matrix(rows, (1, 2, 3)), root=3, min_prr=0.1, max_hops=2
    )
    reordered = build_directed_data_tree(
        _matrix(tuple(reversed(rows)), (3, 1, 2)),
        root=3,
        min_prr=0.1,
        max_hops=2,
    )

    assert forward == reordered
    assert forward.path_for(1).nodes == ("1", "2", "3")
    assert forward.path_for(1).bidirectional_etx == pytest.approx(2 / 0.81)
    assert forward.path_for(1).end_to_end_data_probability == pytest.approx(0.81)
    one_hop = build_directed_data_tree(
        forward.matrix, root=3, min_prr=0.1, max_hops=1
    )
    assert one_hop.path_for(1).nodes == ("1", "3")


def test_semantic_outcomes_and_batch_result_ignore_packet_iteration_order() -> None:
    tree = build_directed_data_tree(
        _matrix(
            ((1, 3, 0.55), (3, 1, 0.65), (2, 3, 0.7), (3, 2, 0.6)),
            (1, 2, 3),
        ),
        root=3,
        min_prr=0.5,
        max_hops=1,
    )
    packets = (
        AggregatePacket(4, "node-1-temperature", "1", 3),
        AggregatePacket(4, "node-2-temperature", "2", 5),
    )
    options = dict(
        transport_seed=91,
        max_retries=1,
        frame_overhead_bytes=2,
        ack_bytes=1,
        outcome_namespace="order-fixture",
    )

    forward = simulate_directed_aggregate(tree, packets, **options)
    reverse = simulate_directed_aggregate(tree, reversed(packets), **options)
    assert forward == reverse
    assert tuple(row.packet.semantic_key for row in forward.outcomes) == tuple(
        sorted(packet.semantic_key for packet in packets)
    )


def test_ack_loss_retry_charges_duplicate_then_deduplicates() -> None:
    tree = build_directed_data_tree(
        _matrix(((1, 2, 1.0), (2, 1, 0.5)), (1, 2)),
        root=2,
        min_prr=0.5,
        max_hops=1,
    )
    packet = AggregatePacket(7, "temperature", "1", 3)
    namespace = "retry-fixture"
    seed = next(
        candidate
        for candidate in range(10_000)
        if keyed_frame_uniform(
            candidate, namespace, packet, 0, "2", "1", 1, "ack"
        ) >= 0.5
        and keyed_frame_uniform(
            candidate, namespace, packet, 0, "2", "1", 2, "ack"
        ) < 0.5
    )
    result = simulate_directed_aggregate(
        tree,
        (packet,),
        transport_seed=seed,
        max_retries=1,
        frame_overhead_bytes=2,
        ack_bytes=1,
        bitrate_bps=1_000_000,
        propagation_delay_us=0,
        ack_turnaround_us=0,
        retry_backoff_us=0,
        outcome_namespace=namespace,
    )

    outcome = result.outcomes[0]
    assert outcome.delivered and outcome.failure_hop is None
    assert outcome.latency_us == 40
    assert outcome.completion_latency_us == 96
    assert [attempt.duplicate for attempt in outcome.hops[0].attempts] == [False, True]
    assert result.totals.logical_payload_bytes == 3
    assert result.totals.payload_bytes == 6
    assert result.totals.data_frame_bytes == 10
    assert result.totals.ack_frame_bytes == 2
    assert result.totals.tx_bytes == result.totals.rx_bytes == 12
    assert result.totals.hop_attempts == 2
    assert result.totals.retries == 1
    assert result.totals.data_receptions == 2
    assert result.totals.duplicate_receptions == 1
    assert result.totals.deduplicated_receptions == 1
    assert result.totals.delivered_packets == 1
    assert result.totals.failed_packets == 0
    assert result.maximum_per_node.tx_bytes == 10
    assert result.maximum_per_node.rx_bytes == 10
    assert result.work_for(2).duplicate_receptions == 1
    assert result.link_semantics == AGGREGATE_IID_SENSITIVITY
    assert result.native_trace is False


def test_impossible_bidirectional_route_fails_closed() -> None:
    matrix = _matrix(
        ((1, 2, 0.9), (2, 1, 0.9), (3, 2, 0.9)),
        (1, 2, 3),
    )
    with pytest.raises(ValueError, match="no bidirectionally measured route"):
        build_directed_data_tree(matrix, root=2, min_prr=0.5, max_hops=2)
    with pytest.raises(ValueError, match="one selected Intel mote"):
        build_directed_data_tree(matrix, root=0, min_prr=0.5, max_hops=2)


def test_validation_rates_balance_data_and_parent_ack_tx_load() -> None:
    rows = (
        (1, 3, 0.6), (3, 1, 0.6),
        (1, 2, 0.9), (2, 1, 0.9),
        (2, 3, 0.9), (3, 2, 0.9),
    )
    result = build_validation_rate_aware_collection_tree(
        _matrix(rows, (1, 2, 3)),
        root=3,
        max_hops=2,
        packet_rates={1: 10.0, 2: 1.0, 3: 0.0},
        min_prr=0.1,
        data_frame_bytes=11,
        ack_bytes=4,
        max_retries=1,
        beam_width=100,
    )

    # Pure ETX sends 1 through 2. Rate-aware maximum TX load selects direct 1->3.
    assert result.tree.parent_edges == (("1", "3"), ("2", "3"))
    assert result.load_for(1).subtree_packet_rate == pytest.approx(10.0)
    assert result.load_for(1).expected_data_tx_bytes == pytest.approx(180.4)
    assert result.load_for(1).expected_ack_tx_bytes == 0.0
    assert result.load_for(2).expected_data_tx_bytes == pytest.approx(13.09)
    assert result.load_for(3).subtree_packet_rate == pytest.approx(11.0)
    assert result.load_for(3).expected_ack_tx_bytes == pytest.approx(43.644)
    assert result.maximum_expected_node_tx_bytes == pytest.approx(180.4)
    assert result.total_expected_tx_bytes == pytest.approx(237.134)
    assert result.total_bidirectional_etx == pytest.approx(1 / 0.36 + 1 / 0.81)
    assert result.total_bidirectional_etx == pytest.approx(
        sum(path.bidirectional_etx for path in result.tree.paths)
    )
    assert result.objective_order == OBJECTIVE_ORDER
    assert result.optimizer_provenance.endswith("not_global_optimum")
    assert result.global_optimum_certified is False
    assert result.rate_provenance == "validation_packet_rates_only_no_audit_outcomes"
    assert result.uses_audit_outcomes is False
    assert result.native_trace is False

    no_retry = build_validation_rate_aware_collection_tree(
        result.tree.matrix,
        root=3,
        max_hops=2,
        packet_rates={1: 10.0, 2: 1.0, 3: 0.0},
        min_prr=0.1,
        max_retries=0,
        beam_width=100,
    )
    assert no_retry.load_for(1).expected_data_tx_bytes == pytest.approx(110.0)
    assert no_retry.load_for(3).expected_ack_tx_bytes == pytest.approx(27.6)


def test_delivery_floors_prevent_apparent_savings_from_lossier_paths() -> None:
    rows = (
        (1, 3, 0.6), (3, 1, 0.6),
        (1, 2, 0.9), (2, 1, 0.9),
        (2, 3, 0.9), (3, 2, 0.9),
    )
    matrix = _matrix(rows, (1, 2, 3))
    baseline = build_directed_data_tree(
        matrix, root=3, min_prr=0.1, max_hops=2
    )
    floors = end_to_end_delivery_probabilities(baseline, max_retries=1)
    result = build_validation_rate_aware_collection_tree(
        matrix,
        root=3,
        max_hops=2,
        packet_rates={1: 10.0, 2: 1.0, 3: 0.0},
        min_prr=0.1,
        data_frame_bytes=11,
        ack_bytes=4,
        max_retries=1,
        beam_width=100,
        delivery_probability_floors=floors,
    )

    assert baseline.parent_edges == (("1", "2"), ("2", "3"))
    assert result.tree.parent_edges == baseline.parent_edges
    assert result.reliability_constrained
    assert result.minimum_forward_delivery_ratio_to_floor >= 1.0
    assert result.minimum_reverse_delivery_ratio_to_floor >= 1.0
    assert floors["1"] == pytest.approx((0.9801, 0.9801))


def test_load_aware_tree_is_order_invariant_and_canonically_tied() -> None:
    rows = (
        (1, 2, 1.0), (2, 1, 1.0),
        (1, 3, 0.5), (3, 1, 1.0),
        (2, 3, 1.0), (3, 2, 1.0),
    )
    options = dict(
        root=3,
        max_hops=2,
        packet_rates={3: 0.0, 1: 0.0, 2: 0.0},
        min_prr=0.1,
        beam_width=100,
    )
    forward = build_validation_rate_aware_collection_tree(
        _matrix(rows, (1, 2, 3)), **options
    )
    reverse = build_validation_rate_aware_collection_tree(
        _matrix(tuple(reversed(rows)), (3, 2, 1)), **options
    )

    assert forward == reverse
    assert forward.tree.parent_edges == (("1", "2"), ("2", "3"))
    assert forward.canonical_parent_vector == (1, 2)
    assert forward.maximum_expected_node_tx_bytes == 0.0


def test_load_aware_builder_rejects_nonpublic_or_invalid_rates() -> None:
    frame = pd.DataFrame(
        ((1, 2, 0.9), (2, 1, 0.9)), columns=("src", "dst", "prob")
    )
    train_matrix = parse_selected_prr_matrix(
        frame, (1, 2), evidence_scope="train_aggregate"
    )
    with pytest.raises(ValueError, match="public aggregate"):
        build_validation_rate_aware_collection_tree(
            train_matrix,
            root=2,
            max_hops=1,
            packet_rates={1: 1.0, 2: 0.0},
            min_prr=0.1,
        )

    public_matrix = parse_selected_prr_matrix(frame, (1, 2))
    with pytest.raises(ValueError, match="finite and non-negative"):
        build_validation_rate_aware_collection_tree(
            public_matrix,
            root=2,
            max_hops=1,
            packet_rates={1: -1.0, 2: 0.0},
            min_prr=0.1,
        )
    with pytest.raises(ValueError, match="cover exactly"):
        build_validation_rate_aware_collection_tree(
            public_matrix,
            root=2,
            max_hops=1,
            packet_rates={1: 1.0},
            min_prr=0.1,
        )
