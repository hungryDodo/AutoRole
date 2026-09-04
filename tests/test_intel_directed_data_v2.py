from __future__ import annotations

import inspect
import pandas as pd

from autorole.data.intel_directed_data_v2 import (
    keyed_data_frame_uniform_v2,
    simulate_directed_aggregate_v2,
)
from autorole.data.intel_directed_link import (
    AggregatePacket,
    keyed_frame_uniform,
    parse_selected_prr_matrix,
    simulate_directed_aggregate,
    tree_from_parents,
)


def _trees():
    rows = [
        (left, right, 1.0)
        for left in range(1, 5)
        for right in range(1, 5)
        if left != right
    ]
    matrix = parse_selected_prr_matrix(
        pd.DataFrame(rows, columns=("src", "dst", "prob")), (1, 2, 3, 4)
    )
    short = tree_from_parents(
        matrix, "3", 0.1, 3, {"1": "2", "2": "3", "4": "3"}
    )
    long = tree_from_parents(
        matrix, "3", 0.1, 3, {"1": "4", "4": "2", "2": "3"}
    )
    return short, long


def _options():
    return dict(
        transport_seed=19,
        max_retries=1,
        frame_overhead_bytes=9,
        ack_bytes=4,
        bitrate_bps=250_000,
        propagation_delay_us=1,
        ack_turnaround_us=192,
        retry_backoff_us=320,
        outcome_namespace="route-paired-fixture",
    )


def test_v2_key_is_stable_when_a_common_edge_moves_hop_position() -> None:
    packet = AggregatePacket(71, "temperature_measurement", "1", 2)
    short, long = _trees()

    assert short.path_for("1").nodes == ("1", "2", "3")
    assert long.path_for("1").nodes == ("1", "4", "2", "3")
    assert "path_hop" not in inspect.signature(keyed_data_frame_uniform_v2).parameters
    edge_draw = keyed_data_frame_uniform_v2(
        19, "route-paired-fixture", packet, "3", "2", "3", 1,
        "measurement_data",
    )
    assert 0.0 <= edge_draw < 1.0
    assert keyed_frame_uniform(
        19, "route-paired-fixture", packet, 1, "2", "3", 1, "data"
    ) != keyed_frame_uniform(
        19, "route-paired-fixture", packet, 2, "2", "3", 1, "data"
    )


def test_v2_key_separates_direction_frame_class_and_absolute_step() -> None:
    packet = AggregatePacket(71, "temperature_measurement", "1", 2)
    values = {
        keyed_data_frame_uniform_v2(
            19, "route-paired-fixture", packet, "3", source, destination, 1, kind
        )
        for source, destination, kind in (
            ("2", "3", "measurement_data"),
            ("3", "2", "measurement_data"),
            ("3", "2", "measurement_hop_ack"),
        )
    }
    later = keyed_data_frame_uniform_v2(
        19, "route-paired-fixture",
        AggregatePacket(72, "temperature_measurement", "1", 2),
        "3", "2", "3", 1, "measurement_data",
    )

    assert len(values) == 3
    assert later not in values


def test_v2_preserves_historical_transport_behavior_on_one_fixed_tree() -> None:
    tree, _ = _trees()
    packets = (
        AggregatePacket(71, "temperature_measurement", "1", 2),
        AggregatePacket(71, "temperature_measurement", "2", 2),
    )
    options = _options()
    old = simulate_directed_aggregate(tree, packets, **options)
    new = simulate_directed_aggregate_v2(tree, packets, **options)

    assert new.outcomes == old.outcomes
    assert new.totals == old.totals
    assert new.per_node == old.per_node
    assert new.maximum_per_node == old.maximum_per_node


def test_v2_packet_iteration_order_cannot_shift_outcomes() -> None:
    tree, _ = _trees()
    packets = (
        AggregatePacket(71, "temperature_measurement", "1", 2),
        AggregatePacket(72, "temperature_measurement", "2", 2),
    )

    assert simulate_directed_aggregate_v2(tree, packets, **_options()) == (
        simulate_directed_aggregate_v2(tree, reversed(packets), **_options())
    )
