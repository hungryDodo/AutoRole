import numpy as np
import pytest

from autorole.models.local_forecast import (
    causal_features,
    fit_ridge_from_stats,
    hold,
    predict_float,
    predict_int,
    quantize_model,
    quantize_signal,
    requantize_signed,
)


def test_quantizer_masks_invalid_values_and_rounds_half_away():
    q, valid, counts = quantize_signal(np.array([0.0, np.nan, np.inf, 0.5, 1.5, 127.25, 127.5]))
    np.testing.assert_array_equal(q, np.array([0, 0, 0, 1, 2, 127, 127], dtype=np.int8))
    np.testing.assert_array_equal(valid, [False, False, False, True, True, True, True])
    assert counts == {
        "finite_nonzero": 4, "invalid_zero": 1, "invalid_nonfinite": 2,
        "finite_negative": 0, "above127": 2, "clipped_low": 0, "clipped_high": 1,
    }


def test_causal_features_do_not_observe_a_future_poison_value():
    q = np.array([[1], [2], [3], [4], [99]], dtype=np.int8)
    valid = np.array([[True], [False], [True], [True], [True]])
    actual = causal_features(q, valid, np.array([3]), history=3)
    np.testing.assert_array_equal(actual[0, 0], [4, 3, 2, 127, 127, 0])
    with pytest.raises(ValueError):
        causal_features(q, valid, np.array([1]), history=3)


def test_hold_uses_mask_not_quantized_zero_as_eligibility():
    features = np.array([[[0, 9, 8, 127, 127, 0], [0, 9, 8, 0, 127, 127]]], dtype=np.int8)
    np.testing.assert_array_equal(hold(features, 7), [[0, 9]])
    q, valid, _ = quantize_signal(np.array([[0.1], [0.0]], dtype=np.float64))
    qfeatures = causal_features(q, valid, np.array([0]), history=1)
    np.testing.assert_array_equal(hold(qfeatures, 7), [[0]])
    np.testing.assert_array_equal(hold(np.array([[[0, 0]]], dtype=np.int8), 7), [[7]])


def test_ridge_from_stats_matches_closed_form_with_unpenalized_intercept():
    design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    target = np.array([1.0, 3.0, 5.0])
    actual = fit_ridge_from_stats(design.T @ design, design.T @ target, 3, ridge=1.0)
    # Centered x variance=2 and x/y covariance=4: slope=4/(2+3),
    # unpenalized intercept=mean(y)-slope*mean(x).
    np.testing.assert_allclose(actual, [2.2, .8])


def test_model_rejects_an_int32_overflow_and_signed_ties_are_away_from_zero():
    with pytest.raises(ValueError):
        quantize_model(np.array([2.0e9, 0.0]))
    np.testing.assert_array_equal(
        requantize_signed(np.array([-3, -1, 1, 3], dtype=np.int32), 1),
        [-2, -1, 1, 2],
    )
    model = {"weights": np.array([-1], dtype=np.int8), "bias": np.int32(-1), "shift": 1}
    # The negative tie cases are subsequently clipped by the forecasting contract.
    np.testing.assert_array_equal(predict_int(np.array([[0], [2]], dtype=np.int8), model), [0, 0])
    assert predict_float(np.array([[127]], dtype=np.int8), np.array([0.0, 1.0]))[0] == 127.0
    unsafe = {"weights": np.full(24, 127, dtype=np.int8), "bias": np.int32(2**31 - 1), "shift": 0}
    with pytest.raises(ValueError, match="bound"):
        predict_int(np.zeros((1, 24), dtype=np.int8), unsafe)


def test_quantized_model_matches_float_prediction_rounded_to_q_units():
    theta = np.array([0.5, 0.25])
    features = np.array([[0], [2], [126]], dtype=np.int8)
    model = quantize_model(theta)
    expected = np.asarray(np.floor(predict_float(features, theta) + 0.5), dtype=np.int8)
    np.testing.assert_array_equal(predict_int(features, model), expected)
