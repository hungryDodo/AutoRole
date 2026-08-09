from __future__ import annotations

import numpy as np

from autorole.train.kaist_dropout_model import (
    bidder_feature,
    decoder_feature,
    fit_q7_bid_calibration,
    fit_ridge,
    fixed_target_history,
    predict_ridge,
    quantize_bid_q7,
    reporter_pairs,
)


def test_reporter_pairs_are_exact_k2_and_target_excluding() -> None:
    assert reporter_pairs(0) == ((1, 2), (1, 3), (2, 3))
    assert reporter_pairs(2) == ((0, 1), (0, 3), (1, 3))


def test_dropout_features_never_read_clean_current_target() -> None:
    x = np.arange(80 * 4 * 2, dtype=np.float64).reshape(80, 4, 2)
    group = np.arange(80, dtype=np.int64)
    history = fixed_target_history(x, group, 32, target=0, history_steps=16)
    decoder = decoder_feature(x, group, history, 40, 0, (1, 2), 8, 32)
    bidder = bidder_feature(x, group, 40, 1, 0, 16, 8, 32)

    changed = x.copy()
    changed[40, 0] = -1e30
    np.testing.assert_array_equal(
        decoder_feature(changed, group, history, 40, 0, (1, 2), 8, 32),
        decoder,
    )
    np.testing.assert_array_equal(
        bidder_feature(changed, group, 40, 1, 0, 16, 8, 32), bidder
    )


def test_state_shuffle_changes_only_same_file_bidder_history() -> None:
    x = np.arange(600 * 4, dtype=np.float64).reshape(600, 4, 1)
    group = np.arange(600, dtype=np.int64)
    shifted = bidder_feature(
        x, group, 32, 1, 0, 16, 0, 32, circular_shift=97
    )
    expected_current = 15 + ((32 - 15 + 97) % (600 - 15))
    np.testing.assert_array_equal(
        shifted[:16], x[expected_current - 15 : expected_current + 1, 1, 0]
    )


def test_ridge_and_q7_bid_calibration_are_deterministic_and_monotonic() -> None:
    x = np.arange(20, dtype=np.float64)[:, None]
    y = 3.0 + 2.0 * x[:, 0]
    weights = fit_ridge(x, y, ridge=1e-6)
    prediction = predict_ridge(x, weights)
    assert np.max(np.abs(prediction - y)) < 1e-5

    calibration = fit_q7_bid_calibration(prediction)
    first = quantize_bid_q7(prediction, calibration)
    second = quantize_bid_q7(prediction, calibration)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.diff(first.astype(np.int16)) >= 0)
