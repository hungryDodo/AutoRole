from __future__ import annotations

import inspect

import numpy as np
import pytest

from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    SUMMARY_SLICE,
    TARGET_ID_SLICE,
    ScalarBidderModel,
    build_clock_only_bid_feature,
    build_identity_only_bid_feature,
    build_local_bid_feature,
    build_pair_training_design,
    circular_shift_by_run,
    fit_scalar_bidder,
    nonzero_run_shifts,
    predict_individual_bids,
    schedule_sha256,
    select_exact_k2,
    teacher_local_minus_pair_utilities,
    teacher_six_pair_row_losses,
)


def _local_segment(value: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.full((64, 13), value, dtype=np.float64)
    mask = np.ones_like(values)
    return values, mask


def _features(target: int, order: tuple[int, ...] | None = None) -> dict[int, np.ndarray]:
    reporters = tuple(node for node in range(5) if node != target)
    if order is not None:
        reporters = order
    result = {}
    for reporter in reporters:
        values, mask = _local_segment(float(reporter + 1))
        result[reporter] = build_local_bid_feature(
            values, mask, target=target, reporter=reporter
        )
    return result


def test_pair_design_is_exact_sum_and_bid_predictions_are_additive() -> None:
    features = _features(target=2, order=(4, 0, 3, 1))
    rows = build_pair_training_design(features, target=2)
    for index, pair in enumerate(rows.pairs):
        np.testing.assert_array_equal(
            rows.design[index], features[pair[0]] + features[pair[1]]
        )

    utility = np.linspace(-0.5, 0.5, len(rows.pairs))
    model = fit_scalar_bidder(rows.design, utility, ridge=0.1)
    bids = predict_individual_bids(model, features, target=2)
    predicted_pairs = model.predict(rows.design)
    np.testing.assert_allclose(
        predicted_pairs,
        [bids[left] + bids[right] for left, right in rows.pairs],
        rtol=0,
        atol=1e-12,
    )


def test_exact_k2_uses_lexicographic_ties_and_ignores_mapping_order() -> None:
    forward = {4: 3.0, 1: 3.0, 3: 3.0, 0: 3.0}
    reverse = dict(reversed(tuple(forward.items())))
    assert select_exact_k2(forward, target=2) == (0, 1)
    assert select_exact_k2(reverse, target=2) == (0, 1)

    model = ScalarBidderModel(np.zeros(BID_FEATURE_DIM))
    assert model.select(_features(2, (4, 3, 1, 0)), target=2) == (0, 1)


def test_actor_inputs_validate_order_and_have_no_target_current_or_label_api() -> None:
    values, mask = _local_segment(1.0)
    with pytest.raises(ValueError, match="different"):
        build_local_bid_feature(values, mask, target=1, reporter=1)
    with pytest.raises(ValueError, match="64, 13"):
        build_local_bid_feature(values[:-1], mask[:-1], target=1, reporter=2)
    with pytest.raises(ValueError, match="exactly four"):
        build_pair_training_design({0: np.zeros(BID_FEATURE_DIM)}, target=2)

    actor_functions = (
        build_local_bid_feature,
        build_identity_only_bid_feature,
        build_clock_only_bid_feature,
        predict_individual_bids,
        select_exact_k2,
    )
    forbidden = {"label", "labels", "target_values", "target_mask", "pair_losses"}
    for function in actor_functions:
        assert forbidden.isdisjoint(inspect.signature(function).parameters)


def test_identity_and_causal_clock_controls_preserve_only_allowed_fields() -> None:
    identity = build_identity_only_bid_feature(target=3, reporter=1)
    clock0 = build_clock_only_bid_feature(target=3, reporter=1, window_index=0)
    clock7 = build_clock_only_bid_feature(target=3, reporter=1, window_index=7)
    assert identity.shape == (BID_FEATURE_DIM,)
    np.testing.assert_array_equal(identity[SUMMARY_SLICE], 0.0)
    assert identity[TARGET_ID_SLICE].tolist() == [0, 0, 0, 1, 0]
    assert identity[REPORTER_ID_SLICE].tolist() == [0, 1, 0, 0, 0]
    np.testing.assert_array_equal(clock0, identity)
    assert np.any(clock7[SUMMARY_SLICE] != 0)
    np.testing.assert_array_equal(clock7[TARGET_ID_SLICE], identity[TARGET_ID_SLICE])
    np.testing.assert_array_equal(clock7[REPORTER_ID_SLICE], identity[REPORTER_ID_SLICE])
    with pytest.raises(ValueError, match="window_index"):
        build_clock_only_bid_feature(target=3, reporter=1, window_index=-1)


def test_teacher_losses_and_utilities_are_per_window_six_pair_rows() -> None:
    classes = (10, 20, 30)
    labels = np.asarray([10, 30])
    local = np.asarray([[1.0, 0.0, 0.0], [0.2, 0.2, 0.6]])
    pairs = np.repeat(local[:, None, :], 6, axis=1)
    pairs[0, 4] = [0.0, 1.0, 0.0]
    pairs[1, 2] = [0.0, 0.0, 1.0]
    losses = teacher_six_pair_row_losses(pairs, labels, classes)
    utilities = teacher_local_minus_pair_utilities(local, pairs, labels, classes)
    assert losses.shape == (2, 6)
    assert utilities.shape == (2, 6)
    assert utilities[0, 4] < 0
    assert utilities[1, 2] > 0


def test_training_utility_direction_selects_the_highest_additive_pair() -> None:
    features = _features(target=4)
    rows = build_pair_training_design(features, target=4)
    reporter_utility = {0: -0.4, 1: 0.1, 2: 0.7, 3: 1.2}
    utilities = np.asarray(
        [reporter_utility[left] + reporter_utility[right] for left, right in rows.pairs]
    )
    model = fit_scalar_bidder(rows.design, utilities, ridge=1e-9)
    selected = model.select(features, target=4)
    assert selected == (2, 3)
    selected_utility = sum(reporter_utility[node] for node in selected)
    assert selected_utility == max(
        reporter_utility[left] + reporter_utility[right] for left, right in rows.pairs
    )


def test_run_local_nonzero_shift_and_hash_are_deterministic_and_isolated() -> None:
    states = {
        "S1-ADL2": np.asarray([[10.0], [11.0], [12.0]]),
        "S1-ADL1": np.asarray([[1.0], [2.0], [3.0], [4.0]]),
    }
    shifts = nonzero_run_shifts(states, seed=71)
    assert 1 <= shifts["S1-ADL1"] < 4
    assert 1 <= shifts["S1-ADL2"] < 3
    shifted = circular_shift_by_run(states, shifts)
    for run_name, values in states.items():
        expected = np.roll(values, shifts[run_name], axis=0)
        np.testing.assert_array_equal(shifted[run_name], expected)
        assert set(shifted[run_name].ravel()) == set(values.ravel())

    reordered = dict(reversed(tuple(states.items())))
    assert nonzero_run_shifts(reordered, seed=71) == shifts
    assert schedule_sha256(reordered) == schedule_sha256(states)
    assert schedule_sha256(shifted) != schedule_sha256(states)
    with pytest.raises(ValueError, match="at least two"):
        nonzero_run_shifts({"short": np.zeros((1, 2))}, seed=1)


def test_node_mapping_order_does_not_change_design_bids_or_selection() -> None:
    first = _features(4, (0, 1, 2, 3))
    second = _features(4, (3, 2, 1, 0))
    rows_first = build_pair_training_design(first, target=4)
    rows_second = build_pair_training_design(second, target=4)
    assert rows_first.pairs == rows_second.pairs
    np.testing.assert_array_equal(rows_first.design, rows_second.design)
    model = ScalarBidderModel(np.arange(BID_FEATURE_DIM, dtype=np.float64) / 100)
    assert predict_individual_bids(model, first, target=4) == predict_individual_bids(
        model, second, target=4
    )
    assert model.select(first, target=4) == model.select(second, target=4)


def test_semantic_node_permutation_moves_state_ids_and_selected_pair_together() -> None:
    permutation = {0: 3, 1: 4, 2: 0, 3: 1, 4: 2}
    target = 4
    original = _features(target)
    permuted_target = permutation[target]
    permuted = {}
    for reporter, feature in original.items():
        mapped = permutation[reporter]
        values, mask = _local_segment(float(reporter + 1))
        permuted[mapped] = build_local_bid_feature(
            values, mask, target=permuted_target, reporter=mapped
        )
        np.testing.assert_array_equal(
            feature[SUMMARY_SLICE], permuted[mapped][SUMMARY_SLICE]
        )

    weights = np.zeros(BID_FEATURE_DIM, dtype=np.float64)
    weights[SUMMARY_SLICE.start] = 1.0
    model = ScalarBidderModel(weights)
    selected = model.select(original, target=target)
    mapped_selected = tuple(sorted(permutation[node] for node in selected))
    assert model.select(permuted, target=permuted_target) == mapped_selected
