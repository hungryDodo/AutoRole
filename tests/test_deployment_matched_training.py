"""Contract tests for the frozen integer-forward training instrument."""
from __future__ import annotations

import numpy as np
import pytest

from autorole.models.deployment_matched_training import (
    deployment_forward,
    deployment_loss_gradient,
)
from autorole.models.int8_mlp import accumulate_mlp, dequantize_mlp_logits, quantize_mlp


def _params():
    """A fixed 18-32-19 fixture with interior first-layer activations."""
    w1 = np.zeros((18, 32), dtype=np.float64)
    w1[0] = np.linspace(0.11, 0.37, 32)
    w1[1] = np.linspace(-0.07, 0.05, 32)
    b1 = np.linspace(1.7, 2.3, 32)
    w2 = np.linspace(-0.41, 0.47, 32 * 19, dtype=np.float64).reshape(32, 19)
    b2 = np.linspace(-0.13, 0.17, 19)
    return [w1, b1, w2, b2]


def _q():
    q = np.zeros((4, 18), dtype=np.int8)
    q[:, 0] = np.array([9, -7, 13, 5], dtype=np.int8)
    q[:, 1] = np.array([-4, 8, -3, 11], dtype=np.int8)
    return q


def _cross_entropy(logits, y):
    maxima = np.max(logits, axis=1)
    return maxima + np.log(np.exp(logits - maxima[:, None]).sum(axis=1)) - logits[np.arange(y.size), y]


def _frozen_surrogate(params, q):
    """Build the declared local STE independently from the implementation."""
    base = [np.asarray(value, dtype=np.float64) for value in params]
    model = quantize_mlp(base)
    accumulator, hidden_codes = accumulate_mlp(model, q, hidden_codes=True)
    integer_logits = dequantize_mlp_logits(model, accumulator)
    w1_effective = model["W1"].astype(np.float64) * model["w1_scale"]
    b1_effective = model["b1"].astype(np.float64) * (model["w1_scale"] / 127.0)
    first_pre = (q.astype(np.float64) / 127.0) @ w1_effective + b1_effective
    hidden_actual = hidden_codes.astype(np.float64) * (6.0 / 127.0)
    hidden_error = hidden_actual - np.clip(first_pre, 0.0, 6.0)
    w2_effective = model["W2"].astype(np.float64) * (model["output_scale"] / (6.0 / 127.0))
    b2_effective = model["b2"].astype(np.float64) * model["output_scale"]

    def evaluate(candidate):
        candidate = [np.asarray(value, dtype=np.float64) for value in candidate]
        pre = ((q.astype(np.float64) / 127.0) @ (candidate[0] + w1_effective - base[0])
               + candidate[1] + b1_effective - base[1])
        hidden = np.clip(pre, 0.0, 6.0) + hidden_error
        return hidden @ (candidate[2] + w2_effective - base[2]) + candidate[3] + b2_effective - base[3]

    # This is deliberately a float surrogate construction, not the bitwise
    # integer-forward oracle; its two float GEMMs may reassociate differently.
    assert np.allclose(evaluate(base), integer_logits, rtol=0.0, atol=1e-12)
    return evaluate


def _objective(candidate, surrogate, y, weights, l2):
    data = np.mean(weights * _cross_entropy(surrogate(candidate), y))
    return float(data + .5 * l2 * (np.sum(candidate[0] ** 2) + np.sum(candidate[2] ** 2)))


def test_forward_is_exact_existing_integer_kernel_on_synthetic_int8_inputs():
    params, q = _params(), _q()
    model = quantize_mlp(params)
    expected = dequantize_mlp_logits(model, accumulate_mlp(model, q))
    result = deployment_forward(params, q)
    assert result.dtype == np.float64
    assert np.array_equal(result, expected)


def test_loss_matches_actual_integer_objective_and_weighted_arithmetic_mean():
    params, q = _params(), _q()
    y = np.array([0, 5, 12, 18], dtype=np.int64)
    weights = np.array([0.0, 0.5, 2.0, 1.5])
    l2 = 0.03
    loss, gradients = deployment_loss_gradient(params, q, y, weights, l2)
    expected = np.mean(weights * _cross_entropy(deployment_forward(params, q), y))
    expected += .5 * l2 * (np.sum(params[0] ** 2) + np.sum(params[2] ** 2))
    assert loss == pytest.approx(expected, abs=1e-13)
    assert [gradient.shape for gradient in gradients] == [value.shape for value in params]


def test_gradients_are_the_declared_frozen_local_surrogate_for_every_parameter_block():
    params, q = _params(), _q()
    y = np.array([1, 7, 11, 17], dtype=np.int64)
    weights = np.array([1.0, 0.25, 1.5, 0.75])
    l2 = 0.02
    _, gradients = deployment_loss_gradient(params, q, y, weights, l2)
    surrogate = _frozen_surrogate(params, q)
    epsilon = 1e-5
    for block, gradient in enumerate(gradients):
        # All fixture preactivations are interior; include zero-feature paths,
        # where the finite difference should retain only the applicable L2 term.
        for coordinate in np.ndindex(gradient.shape):
            plus = [value.copy() for value in params]
            minus = [value.copy() for value in params]
            plus[block][coordinate] += epsilon
            minus[block][coordinate] -= epsilon
            numerical = (_objective(plus, surrogate, y, weights, l2) - _objective(minus, surrogate, y, weights, l2)) / (2.0 * epsilon)
            assert abs(gradient[coordinate] - numerical) <= 2e-6


def test_gradients_apply_l2_to_weights_only_and_zero_weight_rows_have_no_data_effect():
    params, q = _params(), _q()
    y = np.array([0, 2, 4, 6], dtype=np.int64)
    weights = np.array([0.0, 0.0, 1.0, 0.0])
    l2 = 0.1
    _, gradients = deployment_loss_gradient(params, q, y, weights, l2)
    _, no_l2 = deployment_loss_gradient(params, q, y, weights, 0.0)
    assert np.allclose(gradients[0] - no_l2[0], l2 * params[0])
    assert np.allclose(gradients[1], no_l2[1])
    assert np.allclose(gradients[2] - no_l2[2], l2 * params[2])
    assert np.allclose(gradients[3], no_l2[3])


def test_zero_scale_fallback_and_q30_clamp_boundaries_are_preserved():
    zero = [np.zeros((18, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)]
    q = np.zeros((2, 18), dtype=np.int8)
    assert np.array_equal(deployment_forward(zero, q), np.zeros((2, 19)))

    params = [np.zeros((18, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)]
    params[0][0, 0] = 8.0
    params[2][0, 0] = 1.0
    q[0, 0] = 0
    q[1, 0] = 127
    model = quantize_mlp(params)
    _, hidden = accumulate_mlp(model, q, hidden_codes=True)
    # The frozen runtime maps the lower/upper ReLU6 boundaries to codes 0/127.
    assert hidden[:, 0].tolist() == [0, 127]
    y = np.array([0, 0], dtype=np.int64)
    _, gradients = deployment_loss_gradient(params, q, y, np.ones(2), 0.0)
    assert gradients[1][0] == 0.0  # both first preactivations are at/above a clamp boundary


def test_finite_parameters_that_overflow_dequantized_logits_are_rejected():
    params = [np.full((18, 32), .1), np.zeros(32),
              np.full((32, 19), np.finfo(np.float64).max / 10.0), np.zeros(19)]
    with pytest.raises(ValueError, match="dequantized logits"):
        deployment_forward(params, np.full((1, 18), 127, dtype=np.int8))


@pytest.mark.parametrize(
    ("params", "q", "y", "weights", "l2"),
    [
        ([np.zeros((18, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)], np.full((1, 18), -128, dtype=np.int8), np.array([0]), np.ones(1), 0.0),
        ([np.full((18, 32), np.nan), np.zeros(32), np.zeros((32, 19)), np.zeros(19)], np.zeros((1, 18), dtype=np.int8), np.array([0]), np.ones(1), 0.0),
        ([np.zeros((17, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)], np.zeros((1, 18), dtype=np.int8), np.array([0]), np.ones(1), 0.0),
        ([np.zeros((18, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)], np.zeros((1, 18), dtype=np.int8), np.array([19]), np.ones(1), 0.0),
        ([np.zeros((18, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)], np.zeros((1, 18), dtype=np.int8), np.array([0]), np.zeros(1), 0.0),
        ([np.zeros((18, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)], np.zeros((1, 18), dtype=np.int8), np.array([0]), np.ones(1), np.nan),
    ],
)
def test_api_rejects_fixed_architecture_and_invalid_inputs(params, q, y, weights, l2):
    with pytest.raises(ValueError):
        deployment_loss_gradient(params, q, y, weights, l2)
