"""Source-free contracts for four-view integer-forward grouped objectives."""
from __future__ import annotations

import numpy as np
import pytest

from autorole.models.deployment_matched_training import deployment_loss_gradient
from autorole.models.int8_mlp import accumulate_mlp, dequantize_mlp_logits, quantize_mlp
from autorole.models.wear_joint_objective import grouped_loss_gradient


def _params():
    w1 = np.zeros((18, 32), dtype=np.float64)
    w1[0] = np.linspace(.11, .37, 32)
    w1[1] = np.linspace(-.07, .05, 32)
    b1 = np.linspace(1.7, 2.3, 32)
    w2 = np.linspace(-.41, .47, 32 * 19).reshape(32, 19)
    return [w1, b1, w2, np.linspace(-.13, .17, 19)]


def _q():
    q = np.zeros((2, 4, 18), dtype=np.int8)
    q[:, :, 0] = [[9, -7, 13, 5], [6, 12, -4, 8]]
    q[:, :, 1] = [[-4, 8, -3, 11], [2, -9, 7, -5]]
    return q


def _ce(logits, y):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return np.log(np.exp(shifted).sum(axis=-1)) - np.take_along_axis(
        shifted, y[..., None], axis=-1)[..., 0]


def _actual_logits(params, q):
    model = quantize_mlp(params)
    flat = q.reshape(-1, 18)
    return dequantize_mlp_logits(model, accumulate_mlp(model, flat)).reshape(q.shape[0], 4, 19)


def _frozen_surrogate(params, q):
    """Independent public expected math with errors fixed at the base point."""
    base = [np.asarray(x, dtype=np.float64) for x in params]
    model = quantize_mlp(base)
    flat = q.reshape(-1, 18)
    output, hidden_codes = accumulate_mlp(model, flat, hidden_codes=True)
    integer_logits = dequantize_mlp_logits(model, output)
    w1 = model["W1"].astype(np.float64) * model["w1_scale"]
    b1 = model["b1"].astype(np.float64) * (model["w1_scale"] / 127.0)
    pre = (flat.astype(np.float64) / 127.0) @ w1 + b1
    hidden_error = hidden_codes.astype(np.float64) * (6.0 / 127.0) - np.clip(pre, 0.0, 6.0)
    w2 = model["W2"].astype(np.float64) * (model["output_scale"] / (6.0 / 127.0))
    b2 = model["b2"].astype(np.float64) * model["output_scale"]

    def evaluate(candidate):
        candidate = [np.asarray(x, dtype=np.float64) for x in candidate]
        local_pre = ((flat.astype(np.float64) / 127.0) @ (candidate[0] + w1 - base[0])
                     + candidate[1] + b1 - base[1])
        hidden = np.clip(local_pre, 0.0, 6.0) + hidden_error
        local = hidden @ (candidate[2] + w2 - base[2]) + candidate[3] + b2 - base[3]
        return local.reshape(q.shape[0], 4, 19)

    assert np.allclose(evaluate(base).reshape(-1, 19), integer_logits, atol=1e-12, rtol=0.0)
    return evaluate


def _surrogate_loss(candidate, forward, y, weights, l2, objective):
    logits = forward(candidate)
    if objective == "INDEPENDENT":
        data = np.mean(weights[:, None] * _ce(logits, np.broadcast_to(y[:, None], (y.size, 4))))
    else:
        data = np.mean(weights * _ce(logits.mean(axis=1), y))
    return float(data + .5 * l2 * (np.sum(candidate[0] ** 2) + np.sum(candidate[2] ** 2)))


@pytest.mark.parametrize("objective", ["INDEPENDENT", "JOINT"])
def test_actual_integer_objective_matches_manual_grouped_formula(objective):
    params, q = _params(), _q()
    y, weights, l2 = np.array([2, 13]), np.array([.5, 1.5]), .03
    result, _ = grouped_loss_gradient(params, q, y, weights, l2, objective)
    logits = _actual_logits(params, q)
    if objective == "INDEPENDENT":
        data = np.mean(weights[:, None] * _ce(logits, np.broadcast_to(y[:, None], (2, 4))))
    else:
        data = np.mean(weights * _ce(logits.mean(axis=1), y))
    expected = data + .5 * l2 * (np.sum(params[0] ** 2) + np.sum(params[2] ** 2))
    assert result == pytest.approx(expected, abs=1e-13)


def test_independent_matches_existing_per_view_loss_and_gradient():
    params, q = _params(), _q()
    y, weights, l2 = np.array([1, 17]), np.array([.25, 1.75]), .02
    grouped = grouped_loss_gradient(params, q, y, weights, l2)
    flat = deployment_loss_gradient(params, q.reshape(-1, 18), np.repeat(y, 4), np.repeat(weights, 4), l2)
    assert grouped[0] == pytest.approx(flat[0], abs=1e-13)
    for actual, expected in zip(grouped[1], flat[1]):
        assert np.allclose(actual, expected, atol=1e-13, rtol=0.0)


def test_identical_views_make_objectives_and_gradients_twins():
    params, q = _params(), _q()
    q[:] = q[:, :1]
    y, weights = np.array([3, 8]), np.array([1.5, .75])
    independent = grouped_loss_gradient(params, q, y, weights, .01, "INDEPENDENT")
    joint = grouped_loss_gradient(params, q, y, weights, .01, "JOINT")
    assert independent[0] == pytest.approx(joint[0], abs=1e-13)
    for left, right in zip(independent[1], joint[1]):
        assert np.allclose(left, right, atol=1e-13, rtol=0.0)


@pytest.mark.parametrize("objective", ["INDEPENDENT", "JOINT"])
def test_all_parameters_match_frozen_error_surrogate_finite_differences(objective):
    params, q = _params(), _q()
    y, weights, l2 = np.array([4, 15]), np.array([.75, 1.25]), .02
    _, gradients = grouped_loss_gradient(params, q, y, weights, l2, objective)
    forward, epsilon = _frozen_surrogate(params, q), 1e-5
    for block, gradient in enumerate(gradients):
        for coordinate in np.ndindex(gradient.shape):
            plus, minus = [x.copy() for x in params], [x.copy() for x in params]
            plus[block][coordinate] += epsilon
            minus[block][coordinate] -= epsilon
            numerical = (_surrogate_loss(plus, forward, y, weights, l2, objective)
                         - _surrogate_loss(minus, forward, y, weights, l2, objective)) / (2.0 * epsilon)
            assert abs(gradient[coordinate] - numerical) <= 2e-6


@pytest.mark.parametrize("q,y,weights,l2,objective", [
    (np.full((1, 4, 18), -128, dtype=np.int8), np.array([0]), np.ones(1), 0., "INDEPENDENT"),
    (np.zeros((1, 3, 18), dtype=np.int8), np.array([0]), np.ones(1), 0., "INDEPENDENT"),
    (np.zeros((1, 4, 18), dtype=np.int8), np.array([19]), np.ones(1), 0., "INDEPENDENT"),
    (np.zeros((1, 4, 18), dtype=np.int8), np.array([0.]), np.ones(1), 0., "INDEPENDENT"),
    (np.zeros((1, 4, 18), dtype=np.int8), np.array([0]), np.zeros(1), 0., "INDEPENDENT"),
    (np.zeros((1, 4, 18), dtype=np.int8), np.array([0]), np.ones(1), np.nan, "INDEPENDENT"),
    (np.zeros((1, 4, 18), dtype=np.int8), np.array([0]), np.ones(1), 0., "other"),
])
def test_invalid_grouped_domain_is_rejected(q, y, weights, l2, objective):
    with pytest.raises(ValueError):
        grouped_loss_gradient(_params(), q, y, weights, l2, objective)
