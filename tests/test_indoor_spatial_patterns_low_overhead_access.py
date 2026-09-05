from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_low_overhead_access import (
    BUCKET_HASH_WIDTHS,
    CLOSE_BITMAP_FRAME_BYTES,
    DATA_FRAME_BYTES,
    THRESHOLD_WINDOW_SLOTS,
    TIER_SLOT_COUNT,
    bucketed_hash_access,
    threshold_w8_access,
    tiered_threshold_access,
    timer4_single_close_access,
)
from autorole.data.indoor_spatial_patterns_priority_access import (
    PriorityCodec,
    select_priority_timer,
)


KEY = ("Sample00", "five_minute", 17)


def _assert_same(left, right) -> None:
    assert left.protocol == right.protocol
    assert left.semantic_key_sha256 == right.semantic_key_sha256
    assert left.requested_reports == right.requested_reports
    assert left.threshold == right.threshold
    for name in (
        "active_nodes",
        "priority_levels",
        "slot_indices",
        "participating_nodes",
        "attempted_nodes",
        "delivered_nodes",
        "collided_nodes",
        "suppressed_nodes",
    ):
        np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
    assert left.accounting == right.accounting


def test_timer4_keeps_legacy_winners_and_uses_one_close_frame() -> None:
    active = np.asarray((5, 1, 3, 7), dtype=np.int64)
    priority = np.asarray((9.0, 9.0, 4.0, 1.0))
    codec = PriorityCodec(1.0, 9.0)
    legacy = select_priority_timer(active, priority, 2, codec, bits=4, node_count=13)

    result = timer4_single_close_access(
        active, priority, 2, codec, semantic_key=("fixture", 1)
    )

    assert result.active_nodes.tolist() == [1, 3, 5, 7]
    assert result.slot_indices.tolist() == [1, 68, 5, 137]
    assert result.attempted_nodes.tolist() == legacy.chosen.tolist() == [1, 5]
    assert result.delivered_nodes.tolist() == [1, 5]
    assert result.suppressed_nodes.tolist() == [3, 7]
    accounting = result.accounting
    assert accounting.elapsed_minislots == 6
    assert accounting.sensor_listener_node_minislots == 4 * 6 - 2
    assert accounting.empty_minislots == 4
    assert accounting.data_tx_frames == accounting.delivered_frames == 2
    assert accounting.data_tx_bytes == accounting.gateway_data_rx_bytes == 22
    assert accounting.peer_data_rx_frames == 6
    assert accounting.peer_data_rx_bytes == 66
    assert accounting.control_tx_frames == 1
    assert accounting.control_tx_bytes == CLOSE_BITMAP_FRAME_BYTES == 11
    assert accounting.control_rx_frames == 4
    assert accounting.control_rx_bytes == 44
    assert accounting.collision_slots == accounting.underfill == 0
    assert accounting.network_tx_bytes == 33
    assert accounting.decoded_network_rx_bytes == 132


def test_tiered_threshold_boundary_fallback_and_manual_accounting() -> None:
    result = tiered_threshold_access(
        np.asarray((5, 1, 3, 7)),
        np.asarray((5.0, 5.0, 1.0, 0.0)),
        3,
        5.0,
        semantic_key=("fixture", 1),
    )

    assert result.active_nodes.tolist() == [1, 3, 5, 7]
    # Equality is high tier; all high-tier reports precede the low fallback.
    assert result.priority_levels.tolist() == [1, 0, 1, 0]
    assert result.slot_indices.tolist() == [2, 13, 1, 22]
    assert result.delivered_nodes.tolist() == [5, 1, 3]
    assert result.suppressed_nodes.tolist() == [7]
    assert np.all((0 <= result.slot_indices) & (result.slot_indices < TIER_SLOT_COUNT))
    accounting = result.accounting
    assert accounting.elapsed_minislots == 14
    assert accounting.sensor_listener_node_minislots == 4 * 14 - 3
    assert accounting.empty_minislots == 11
    assert accounting.data_tx_bytes == 3 * DATA_FRAME_BYTES
    assert accounting.gateway_data_rx_bytes == 3 * DATA_FRAME_BYTES
    assert accounting.peer_data_rx_bytes == 3 * 3 * DATA_FRAME_BYTES
    assert accounting.control_tx_bytes == 11
    assert accounting.control_rx_bytes == 4 * 11
    assert accounting.collision_slots == accounting.collided_tx_frames == 0
    assert accounting.underfill == 0


def test_threshold_w8_accounts_collisions_and_underfill_by_hand() -> None:
    result = threshold_w8_access(
        np.arange(8, dtype=np.int64),
        np.ones(8),
        7,
        1.0,
        semantic_key=("collision", 0),
    )

    assert result.slot_indices.tolist() == [2, 7, 6, 5, 5, 7, 2, 5]
    assert result.attempted_nodes.tolist() == [0, 6, 3, 4, 7, 2, 1, 5]
    assert result.delivered_nodes.tolist() == [2]
    assert result.collided_nodes.tolist() == [0, 6, 3, 4, 7, 1, 5]
    accounting = result.accounting
    assert accounting.elapsed_minislots == THRESHOLD_WINDOW_SLOTS == 8
    assert accounting.empty_minislots == 4
    assert accounting.sensor_listener_node_minislots == 8 * 8 - 8
    assert accounting.collision_slots == 3
    assert accounting.collision_listener_node_minislots == (8 - 2) + (8 - 3) + (8 - 2)
    assert accounting.data_tx_frames == 8
    assert accounting.data_tx_bytes == 88
    assert accounting.collided_tx_frames == 7
    assert accounting.collided_tx_bytes == 77
    assert accounting.gateway_data_rx_frames == 1
    assert accounting.peer_data_rx_frames == 7
    assert accounting.control_tx_frames == 1
    assert accounting.control_rx_frames == 8
    assert accounting.underfill == 6


def test_threshold_w8_equality_is_eligible_and_ineligible_nodes_sleep() -> None:
    result = threshold_w8_access(
        np.asarray((0, 1, 2, 3)),
        np.asarray((1.0, 0.0, 0.0, 0.0)),
        2,
        1.0,
        semantic_key=("underfill", 0),
    )

    assert result.priority_levels.tolist() == [1, 0, 0, 0]
    assert result.slot_indices.tolist() == [2, -1, -1, -1]
    assert result.participating_nodes.tolist() == [0]
    assert result.attempted_nodes.tolist() == result.delivered_nodes.tolist() == [0]
    assert result.accounting.elapsed_minislots == 8
    assert result.accounting.sensor_listener_node_minislots == 7
    assert result.accounting.peer_data_rx_frames == 0
    assert result.accounting.control_rx_frames == 1
    assert result.accounting.underfill == 1


def test_threshold_w8_closes_early_and_suppresses_later_contenders() -> None:
    result = threshold_w8_access(
        np.arange(8, dtype=np.int64),
        np.ones(8),
        1,
        1.0,
        semantic_key=("collision", 0),
    )

    assert result.accounting.elapsed_minislots == 7
    assert result.attempted_nodes.tolist() == [0, 6, 3, 4, 7, 2]
    assert result.delivered_nodes.tolist() == [2]
    assert result.collided_nodes.tolist() == [0, 6, 3, 4, 7]
    assert result.suppressed_nodes.tolist() == [1, 5]
    assert result.accounting.sensor_listener_node_minislots == 8 * 7 - 6
    assert result.accounting.underfill == 0
    assert len(result.attempted_nodes) == len(set(result.attempted_nodes.tolist()))


@pytest.mark.parametrize("width", BUCKET_HASH_WIDTHS)
def test_bucketed_hash_is_bounded_and_each_node_attempts_once(width: int) -> None:
    result = bucketed_hash_access(
        np.arange(8, dtype=np.int64),
        np.asarray((9.0, 8.0, 7.0, 6.0, 3.0, 2.0, 1.0, 0.5)),
        3,
        PriorityCodec(0.5, 9.0),
        width,
        semantic_key=("bucket", width),
    )
    assert result.protocol == f"bucketed_hash_w{width}"
    assert result.accounting.elapsed_minislots <= 16 * width
    assert len(result.attempted_nodes) == len(set(result.attempted_nodes.tolist()))
    assert result.accounting.data_tx_frames == len(result.attempted_nodes)
    assert result.accounting.underfill == 3 - len(result.delivered_nodes)
    assert set(result.delivered_nodes).isdisjoint(result.collided_nodes)


def test_bucketed_hash_collision_and_full_window_are_accounted() -> None:
    result = bucketed_hash_access(
        np.arange(8, dtype=np.int64),
        np.ones(8),
        3,
        PriorityCodec(0.1, 2.0),
        2,
        semantic_key=("bucket-collision", 4),
    )
    assert result.slot_indices.tolist() == [7, 7, 7, 7, 7, 6, 7, 6]
    assert result.attempted_nodes.tolist() == [5, 7, 0, 1, 2, 3, 4, 6]
    assert result.delivered_nodes.tolist() == []
    assert result.collided_nodes.tolist() == [5, 7, 0, 1, 2, 3, 4, 6]
    assert result.accounting.collision_slots == 2
    assert result.accounting.collided_tx_frames == 8
    assert result.accounting.underfill == 3
    assert result.accounting.elapsed_minislots == 32


@pytest.mark.parametrize("width", (1, 3, 16, True, "4"))
def test_bad_bucket_width_fails_closed(width) -> None:
    with pytest.raises(ValueError, match="bucketed access width"):
        bucketed_hash_access(
            np.arange(4), np.ones(4), 2, PriorityCodec(0.1, 2.0), width,
            semantic_key=KEY,
        )


@pytest.mark.parametrize("kind", ("timer", "tier", "w8"))
def test_access_is_invariant_to_input_and_arm_evaluation_order(kind: str) -> None:
    active = np.asarray((2, 6, 9, 11, 4), dtype=np.int64)
    priority = np.asarray((0.2, 5.0, 1.0, 5.0, 0.7))
    permutation = np.asarray((3, 0, 4, 1, 2))

    def run(nodes, scores):
        if kind == "timer":
            return timer4_single_close_access(
                nodes, scores, 3, PriorityCodec(0.1, 5.0), semantic_key=KEY
            )
        if kind == "tier":
            return tiered_threshold_access(nodes, scores, 3, 1.0, semantic_key=KEY)
        return threshold_w8_access(nodes, scores, 3, 1.0, semantic_key=KEY)

    first = run(active, priority)
    # An unrelated arm call cannot advance hidden RNG state or alter this key.
    threshold_w8_access(
        np.arange(8), np.ones(8), 3, 0.5, semantic_key=("other-arm", 99)
    )
    repeated = run(active, priority)
    permuted = run(active[permutation], priority[permutation])
    _assert_same(first, repeated)
    _assert_same(first, permuted)


@pytest.mark.parametrize(
    ("nodes", "priority", "count"),
    [
        (np.asarray((0, 0)), np.asarray((1.0, 2.0)), 1),
        (np.asarray((0, 13)), np.asarray((1.0, 2.0)), 1),
        (np.asarray((0.0, 1.0)), np.asarray((1.0, 2.0)), 1),
        (np.asarray((0, 1)), np.asarray((1.0, np.nan)), 1),
        (np.asarray((0, 1)), np.asarray((-1.0, 2.0)), 1),
        (np.asarray((0, 1)), np.asarray((1.0, 2.0)), 2),
    ],
)
def test_bad_common_inputs_fail_closed(nodes, priority, count) -> None:
    with pytest.raises(ValueError, match="Indoor low-overhead"):
        tiered_threshold_access(nodes, priority, count, 1.0, semantic_key=KEY)


@pytest.mark.parametrize("threshold", (-1.0, float("nan"), True, "bad"))
def test_bad_fit_threshold_fails_closed(threshold) -> None:
    with pytest.raises(ValueError, match="fit-only"):
        threshold_w8_access(
            np.asarray((0, 1)), np.asarray((1.0, 2.0)), 1, threshold,
            semantic_key=KEY,
        )


@pytest.mark.parametrize(
    "key",
    [(), ["not", "a", "tuple"], ("", 1), ("phase", -1), ("phase", True), (1.5,)],
)
def test_bad_semantic_keys_fail_closed(key) -> None:
    with pytest.raises(ValueError, match="semantic key"):
        tiered_threshold_access(
            np.asarray((0, 1)), np.asarray((1.0, 2.0)), 1, 1.0,
            semantic_key=key,
        )


def test_result_arrays_are_read_only_and_no_energy_scalar_is_reported() -> None:
    result = tiered_threshold_access(
        np.asarray((0, 1, 2)), np.asarray((3.0, 2.0, 1.0)), 2, 2.0,
        semantic_key=KEY,
    )
    with pytest.raises(ValueError):
        result.slot_indices[0] = 99
    assert not any("energy" in field.name for field in fields(result.accounting))
