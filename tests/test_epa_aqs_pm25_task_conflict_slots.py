from __future__ import annotations

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_task_conflict_slots import (
    fit_conflict_slots,
    geometry_spread_slots,
    pair_conflict_weights,
    public_hash_slots,
    replay_fixed_slots,
)


def _coordinates(count: int) -> np.ndarray:
    return np.column_stack((np.arange(count, dtype=float), np.zeros(count)))


def test_semantic_pair_separates_a_coactive_pair_from_balanced_hash_control() -> None:
    crossings = np.asarray(
        ((True, True, False, False),) * 3, dtype=np.bool_
    )
    semantic = fit_conflict_slots(crossings, _coordinates(4), 2)
    assert semantic[0] != semantic[1]
    weights = pair_conflict_weights(crossings)
    assert weights[0, 1] == weights[1, 0] == 3
    assert np.array_equal(weights, pair_conflict_weights(crossings, event_hours_only=False))

    identities = ("a", "b", "c", "d")
    control = next(
        public_hash_slots(identities, 2, f"public-control-{key}")
        for key in range(100)
        if public_hash_slots(identities, 2, f"public-control-{key}")[0]
        == public_hash_slots(identities, 2, f"public-control-{key}")[1]
    )
    high = np.asarray(((True, True, False, False),), dtype=np.bool_)
    semantic_replay = replay_fixed_slots(high, semantic)
    control_replay = replay_fixed_slots(high, control)
    assert semantic_replay.reports == 2
    assert control_replay.reports == 0
    assert control_replay.collision_slots.tolist() == [1]
    assert control_replay.underfill.tolist() == [1]


def test_all_mechanisms_match_balanced_slot_load_budget() -> None:
    crossings = np.asarray(
        ((True, True, False, False, False), (False, False, True, True, False)),
        dtype=np.bool_,
    )
    coordinates = np.asarray(
        ((0.0, 0.0), (4.0, 0.0), (1.0, 3.0), (5.0, 2.0), (3.0, 5.0))
    )
    assignments = (
        fit_conflict_slots(crossings, coordinates, 3),
        public_hash_slots(("a", "b", "c", "d", "e"), 3, "published-key"),
        geometry_spread_slots(coordinates, 3, node_ids=("a", "b", "c", "d", "e")),
    )
    assert [sorted(np.bincount(row, minlength=3).tolist()) for row in assignments] == [
        [1, 2, 2], [1, 2, 2], [1, 2, 2],
    ]


def test_public_hash_and_geometry_are_deterministic_under_node_permutation() -> None:
    identities = ("delta", "alpha", "charlie", "bravo")
    coordinates = np.asarray(((0.0, 0.0), (2.0, 0.0), (0.0, 3.0), (4.0, 3.0)))
    order = np.asarray((2, 0, 3, 1))
    hashed = public_hash_slots(identities, 2, "public-key")
    permuted_hash = public_hash_slots(tuple(identities[index] for index in order), 2, "public-key")
    geometry = geometry_spread_slots(coordinates, 2, node_ids=identities)
    permuted_geometry = geometry_spread_slots(
        coordinates[order], 2, node_ids=tuple(identities[index] for index in order)
    )
    assert {identities[index]: int(hashed[index]) for index in range(4)} == {
        identities[index]: int(permuted_hash[position]) for position, index in enumerate(order)
    }
    assert {identities[index]: int(geometry[index]) for index in range(4)} == {
        identities[index]: int(permuted_geometry[position]) for position, index in enumerate(order)
    }


def test_geometry_is_coordinate_only_and_fit_assignment_is_frozen_from_evaluation() -> None:
    coordinates = np.asarray(((0.0, 0.0), (3.0, 0.0), (0.0, 4.0), (4.0, 4.0)))
    baseline = geometry_spread_slots(coordinates, 2, node_ids=("a", "b", "c", "d"))
    changed_evaluation = np.asarray(
        ((True, True, True, True), (False, False, False, False)), dtype=np.bool_
    )
    assert np.array_equal(
        baseline, geometry_spread_slots(coordinates, 2, node_ids=("a", "b", "c", "d"))
    )
    fitted = fit_conflict_slots(
        np.asarray(((True, True, False, False),), dtype=np.bool_), coordinates, 2
    )
    before = fitted.copy()
    replay_fixed_slots(changed_evaluation, fitted)
    assert np.array_equal(fitted, before)
    with pytest.raises(ValueError):
        fitted[0] = 1


def test_replay_counts_collisions_early_close_and_listeners() -> None:
    assignment = np.asarray((0, 0, 1, 2), dtype=np.int64)
    high = np.asarray(
        ((True, True, True, True), (True, True, True, False)), dtype=np.bool_
    )
    replay = replay_fixed_slots(high, assignment)
    assert replay.delivered_nodes == ((2, 3), (2,))
    assert replay.collided_nodes == ((0, 1), (0, 1))
    assert replay.collision_slots.tolist() == [1, 1]
    assert replay.underfill.tolist() == [0, 1]
    assert replay.early_close.tolist() == [0, 0]
    assert replay.elapsed_slots.tolist() == [3, 3]
    assert replay.sensor_listener_node_slots.tolist() == [3, 1]
    assert replay.gateway_listener_slots.tolist() == [3, 3]
    assert replay.reports == 3
    assert replay.setup_role_bytes == 1
    assert replay.role_switches == 0


def test_early_close_is_observable_prefix_only() -> None:
    assignment = np.asarray((0, 1, 2), dtype=np.int64)
    without_future_high = replay_fixed_slots(
        np.asarray(((True, True, False),), dtype=np.bool_), assignment
    )
    with_future_high = replay_fixed_slots(
        np.asarray(((True, True, True),), dtype=np.bool_), assignment
    )
    assert without_future_high.delivered_nodes == with_future_high.delivered_nodes == ((0, 1),)
    assert without_future_high.elapsed_slots.tolist() == [2]
    assert with_future_high.elapsed_slots.tolist() == [2]
    assert without_future_high.early_close.tolist() == [1]
    assert with_future_high.early_close.tolist() == [1]

    final_slot_delivery = replay_fixed_slots(
        np.asarray(((True, False, True),), dtype=np.bool_), assignment
    )
    assert final_slot_delivery.delivered_nodes == ((0, 2),)
    assert final_slot_delivery.early_close.tolist() == [0]


@pytest.mark.parametrize(
    ("crossings", "coordinates", "slots"),
    [
        (np.ones((2, 2), dtype=np.int64), _coordinates(2), 1),
        (np.ones(2, dtype=np.bool_), _coordinates(2), 1),
        (np.ones((2, 2), dtype=np.bool_), np.asarray(((0.0, 0.0), (0.0, 0.0))), 1),
        (np.ones((2, 2), dtype=np.bool_), np.asarray(((0.0, 0.0), (np.nan, 1.0))), 1),
        (np.ones((2, 2), dtype=np.bool_), _coordinates(2), 0),
        (np.ones((2, 2), dtype=np.bool_), _coordinates(2), 3),
    ],
)
def test_invalid_fit_inputs_fail_closed(crossings, coordinates, slots) -> None:
    with pytest.raises(ValueError):
        fit_conflict_slots(crossings, coordinates, slots)


def test_invalid_hash_and_replay_inputs_fail_closed() -> None:
    with pytest.raises(ValueError):
        public_hash_slots(("same", "same"), 1, "key")
    with pytest.raises(ValueError):
        public_hash_slots(("a", "b"), 1, "")
    with pytest.raises(ValueError):
        replay_fixed_slots(np.ones((1, 2), dtype=np.int64), np.asarray((0, 1)))
    with pytest.raises(ValueError):
        replay_fixed_slots(np.ones((1, 2), dtype=np.bool_), np.asarray((0, 2)))
    with pytest.raises(ValueError):
        replay_fixed_slots(np.ones((1, 3), dtype=np.bool_), np.asarray((0, 1, 1)))
