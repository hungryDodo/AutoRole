from __future__ import annotations

import numpy as np

from autorole.train.opportunity_information_model import (
    CHANNEL_COUNT,
    FEATURE_DIM,
    REPORTER_SUMMARIES_SLICE,
    SELECTED_MASK_SLICE,
    TARGET_SUMMARY_SLICE,
    RidgeSufficientStatistics,
    build_all_target_window_arm_features,
    build_window_arm_features,
    class_weights_from_labels,
    fit_weighted_ridge,
    group_macro_weighted_one_hot_mse,
    majority_window_labels,
    reporter_pairs,
    summarize_segment,
    weighted_one_hot_mse,
    weighted_ridge_sufficient_statistics,
    window_starts_for_run,
)


def _window_arrays(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((96, 5, CHANNEL_COUNT))
    mask = (rng.random(values.shape) > 0.1).astype(np.float64)
    return values, mask


def test_run_safe_windows_depend_only_on_run_length() -> None:
    expected = (32, 96, 160)
    labels = np.zeros(225, dtype=np.int64)
    mask = np.ones((225, 5, CHANNEL_COUNT), dtype=np.float64)

    assert window_starts_for_run(len(labels)) == expected
    labels[:] = np.arange(len(labels))
    mask[:] = 0.0
    assert window_starts_for_run(len(labels)) == expected
    assert all(start >= 32 and start + 64 <= len(labels) for start in expected)


def test_missing_zero_is_distinct_from_observed_zero() -> None:
    values = np.zeros((8, CHANNEL_COUNT), dtype=np.float64)
    observed = summarize_segment(values, np.ones_like(values))
    missing = summarize_segment(values, np.zeros_like(values))

    np.testing.assert_array_equal(observed[0::4], missing[0::4])
    np.testing.assert_array_equal(observed[1::4], missing[1::4])
    np.testing.assert_array_equal(observed[2::4], missing[2::4])
    np.testing.assert_array_equal(observed[3::4], np.ones(CHANNEL_COUNT))
    np.testing.assert_array_equal(missing[3::4], np.zeros(CHANNEL_COUNT))
    assert not np.array_equal(observed, missing)


def test_window_arm_features_have_local_plus_six_exact_k2_arms() -> None:
    values, mask = _window_arrays()
    target = 2
    rows = build_window_arm_features(values, mask, start=32, target=target)

    assert len(rows) == 7
    assert rows[0][0] == ()
    assert tuple(pair for pair, _ in rows[1:]) == reporter_pairs(target)
    for pair, feature in rows:
        assert feature.shape == (FEATURE_DIM,)
        selected = feature[SELECTED_MASK_SLICE]
        if pair:
            assert len(pair) == 2
            assert target not in pair
            assert int(selected.sum()) == 2
            assert tuple(np.flatnonzero(selected)) == pair
        else:
            assert int(selected.sum()) == 0
            np.testing.assert_array_equal(
                feature[REPORTER_SUMMARIES_SLICE],
                np.zeros(REPORTER_SUMMARIES_SLICE.stop - REPORTER_SUMMARIES_SLICE.start),
            )

    all_targets = build_all_target_window_arm_features(values, mask, start=32)
    assert tuple(target_id for target_id, _ in all_targets) == tuple(range(5))
    assert all(len(target_rows) == 7 for _, target_rows in all_targets)
    assert all(
        len(pair) == 2 and target_id not in pair
        for target_id, target_rows in all_targets
        for pair, _ in target_rows[1:]
    )


def test_dropout_target_current_cannot_change_any_arm_feature() -> None:
    values, mask = _window_arrays()
    target = 3
    baseline = build_window_arm_features(values, mask, start=32, target=target)
    changed_values = values.copy()
    changed_mask = mask.copy()
    changed_values[32:96, target] = 1e30
    changed_mask[32:96, target] = 1.0 - changed_mask[32:96, target]
    changed = build_window_arm_features(
        changed_values, changed_mask, start=32, target=target
    )

    for (left_pair, left), (right_pair, right) in zip(baseline, changed, strict=True):
        assert left_pair == right_pair
        np.testing.assert_array_equal(left, right)

    history_mutation = values.copy()
    history_mutation[:32, target] += 5.0
    history_rows = build_window_arm_features(
        history_mutation, mask, start=32, target=target
    )
    assert not np.array_equal(
        baseline[0][1][TARGET_SUMMARY_SLICE],
        history_rows[0][1][TARGET_SUMMARY_SLICE],
    )


def test_majority_labels_use_only_fixed_windows_and_lower_code_ties() -> None:
    labels = np.full(160, 404_505, dtype=np.int64)
    labels[32:64] = 0
    starts = window_starts_for_run(len(labels))

    assert starts == (32, 96)
    np.testing.assert_array_equal(
        majority_window_labels(labels, starts),
        np.asarray([0, 404_505], dtype=np.int64),
    )


def test_weighted_ridge_sufficient_statistics_match_basic_fit() -> None:
    design = np.asarray([[-2.0], [-1.0], [1.0], [2.0]])
    labels = np.asarray([10, 10, 20, 20], dtype=np.int64)
    classes = (10, 20)
    class_weights = class_weights_from_labels(labels, classes)
    sample_weights = np.asarray([class_weights[int(label)] for label in labels])

    full = weighted_ridge_sufficient_statistics(
        design, labels, classes, sample_weights
    )
    merged = RidgeSufficientStatistics.merge(
        weighted_ridge_sufficient_statistics(
            design[:2], labels[:2], classes, sample_weights[:2]
        ),
        weighted_ridge_sufficient_statistics(
            design[2:], labels[2:], classes, sample_weights[2:]
        ),
    )
    np.testing.assert_allclose(full.gram, merged.gram)
    np.testing.assert_allclose(full.cross, merged.cross)

    model = fit_weighted_ridge(design, labels, classes, ridge=1e-3)
    prediction = model.predict(design)
    loss = weighted_one_hot_mse(prediction, labels, classes, class_weights)
    assert loss < 0.04

    groups = np.asarray(["left", "left", "right", "right"])
    aggregate, by_group = group_macro_weighted_one_hot_mse(
        prediction, labels, groups, classes, class_weights
    )
    assert set(by_group) == {"left", "right"}
    assert aggregate == np.mean(list(by_group.values()))
