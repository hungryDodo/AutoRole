from __future__ import annotations

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_task_conflict_slots import (
    MAX_EXACT_CONFLICT_NODES,
    exact_conflict_slots,
    fit_conflict_slots,
    geometry_spread_slots,
    pair_conflict_weights,
    public_hash_slots,
    replay_fixed_slots,
)


def _coordinates(count: int) -> np.ndarray:
    return np.column_stack((np.arange(count, dtype=float), np.zeros(count)))


def _assignment_cost(weights: np.ndarray, assignment: np.ndarray) -> int:
    return int(sum(
        weights[left, right]
        for left in range(len(assignment)) for right in range(left + 1, len(assignment))
        if assignment[left] == assignment[right]
    ))


def _brute_capacity_two_cost(weights: np.ndarray) -> int:
    """Independent exhaustive oracle, including exactly one odd singleton."""
    def solve(remaining: tuple[int, ...], singleton_left: int) -> int:
        if not remaining:
            return 0 if singleton_left == 0 else int(float("inf"))
        first = remaining[0]
        best = float("inf")
        if singleton_left:
            best = solve(remaining[1:], 0)
        for position in range(1, len(remaining)):
            second = remaining[position]
            best = min(best, int(weights[first, second]) + solve(
                remaining[1:position] + remaining[position + 1:], singleton_left
            ))
        return int(best)
    return solve(tuple(range(len(weights))), len(weights) % 2)


@pytest.mark.parametrize("nodes", (2, 3, 4, 5, 6, 7))
def test_exact_conflict_slots_matches_independent_bruteforce_oracle(nodes: int) -> None:
    rng = np.random.default_rng(nodes)
    crossings = rng.random((20, nodes)) < 0.43
    assignment = exact_conflict_slots(crossings, _coordinates(nodes), int(np.ceil(nodes / 2)))
    weights = pair_conflict_weights(crossings)
    assert _assignment_cost(weights, assignment) == _brute_capacity_two_cost(weights)
    assert assignment.max() + 1 == int(np.ceil(nodes / 2))
    assert sorted(np.bincount(assignment).tolist()) == [1] * (nodes % 2) + [2] * (nodes // 2)


def test_exact_conflict_slots_evidence461_costs_and_stable_identity_ties(monkeypatch) -> None:
    import autorole.data.epa_aqs_pm25_task_conflict_slots as slots_module

    matrices = (
        (np.asarray([
            [0, 89, 76, 79, 84, 63, 149, 52], [89, 0, 88, 110, 90, 79, 79, 99],
            [76, 88, 0, 70, 136, 81, 72, 72], [79, 110, 70, 0, 84, 87, 75, 108],
            [84, 90, 136, 84, 0, 107, 86, 80], [63, 79, 81, 87, 107, 0, 61, 74],
            [149, 79, 72, 75, 86, 61, 0, 59], [52, 99, 72, 108, 80, 74, 59, 0],
        ], dtype=np.int64), 273),
        (np.asarray([
            [0, 17, 6, 8, 8, 8, 9], [17, 0, 9, 16, 12, 18, 15],
            [6, 9, 0, 13, 9, 6, 14], [8, 16, 13, 0, 12, 8, 10],
            [8, 12, 9, 12, 0, 8, 13], [8, 18, 6, 8, 8, 0, 15],
            [9, 15, 14, 10, 13, 15, 0],
        ], dtype=np.int64), 24),
        (np.asarray([
            [0, 35, 24, 42, 30, 16, 29, 32, 32, 29, 26],
            [35, 0, 22, 27, 23, 12, 21, 27, 19, 21, 20],
            [24, 22, 0, 23, 24, 14, 17, 28, 24, 18, 17],
            [42, 27, 23, 0, 29, 21, 27, 39, 31, 28, 30],
            [30, 23, 24, 29, 0, 23, 29, 37, 30, 26, 32],
            [16, 12, 14, 21, 23, 0, 46, 34, 33, 35, 29],
            [29, 21, 17, 27, 29, 46, 0, 45, 41, 39, 36],
            [32, 27, 28, 39, 37, 34, 45, 0, 57, 36, 39],
            [32, 19, 24, 31, 30, 33, 41, 57, 0, 40, 38],
            [29, 21, 18, 28, 26, 35, 39, 36, 40, 0, 30],
            [26, 20, 17, 30, 32, 29, 36, 39, 38, 30, 0],
        ], dtype=np.int64), 105),
    )
    for matrix, expected in matrices:
        monkeypatch.setattr(slots_module, "pair_conflict_weights", lambda _crossings, matrix=matrix: matrix)
        assignment = exact_conflict_slots(np.zeros((1, len(matrix)), dtype=bool), _coordinates(len(matrix)), int(np.ceil(len(matrix) / 2)))
        assert _assignment_cost(matrix, assignment) == expected
    monkeypatch.undo()

    tied = np.zeros((3, 4), dtype=bool)
    identities = ("d", "a", "c", "b")
    first = exact_conflict_slots(tied, _coordinates(4), 2, node_ids=identities)
    order = np.asarray((2, 0, 3, 1))
    second = exact_conflict_slots(tied[:, order], _coordinates(4)[order], 2,
                                  node_ids=tuple(identities[index] for index in order))
    assert {identities[index]: int(first[index]) for index in range(4)} == {
        identities[index]: int(second[position]) for position, index in enumerate(order)
    }


def test_exact_conflict_slots_validates_capacity_bounds_and_readonly_output() -> None:
    crossings = np.zeros((2, 3), dtype=bool)
    assignment = exact_conflict_slots(crossings, _coordinates(3), 2)
    np.testing.assert_array_equal(
        assignment,
        exact_conflict_slots(crossings, np.asarray(((9.0, 2.0), (7.0, 8.0), (3.0, 4.0))), 2),
    )
    with pytest.raises(ValueError):
        assignment[0] = 9
    with pytest.raises(ValueError, match="ceil"):
        exact_conflict_slots(crossings, _coordinates(3), 1)
    with pytest.raises(ValueError):
        exact_conflict_slots(crossings, _coordinates(3), 2, node_ids=("a", "a", "b"))
    too_many = np.zeros((1, MAX_EXACT_CONFLICT_NODES + 1), dtype=bool)
    with pytest.raises(ValueError, match="maximum"):
        exact_conflict_slots(too_many, _coordinates(len(too_many[0])), int(np.ceil(len(too_many[0]) / 2)))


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
