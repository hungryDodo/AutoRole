"""Source-free exact-contract tests for prospective gas training helpers."""
from copy import deepcopy
import math

import numpy as np
import pytest

from autorole.models.gas_training import (
    checkpoint_metadata, deployment_forward, export, float_shadow, initialize, loss_gradient, one_epoch,
)


def _inputs(rows=5):
    values = (np.arange(rows * 32, dtype=np.int16).reshape(rows, 32) % 15) - 7
    return values.astype(np.int8)


def _weights(rows):
    return np.linspace(1.0, 2.0, rows)


def _ce(logits, y, weights, l2, weight_matrices):
    shifted = logits - logits.max(axis=1, keepdims=True)
    data = np.mean(weights * (np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]))
    return data + .5 * l2 * sum(float(np.sum(value * value)) for value in weight_matrices)


def test_integer_forward_ce_and_weighted_affine_gradient_are_exactly_declared():
    params = [np.zeros((32, 10)), np.zeros(10)]
    q, y, weights = _inputs(2), np.array([0, 9]), np.array([1.0, 2.0])
    loss, gradient = loss_gradient("cheap", params, q, y, weights, l2=0.0)
    assert loss == pytest.approx(1.5 * math.log(10.0))
    # Sum_i weight_i * (1/10 - onehot_i) / two observations.
    expected = np.full(10, .15)
    expected[0] -= .5; expected[9] -= 1.0
    assert np.allclose(gradient[1], expected)
    assert deployment_forward("cheap", params, q).shape == (2, 10)


def test_frozen_surrogate_directional_derivative_on_exact_quantizer_grid():
    q, y, weights, l2 = _inputs(3), np.array([1, 3, 5]), _weights(3), 0.03
    w = np.zeros((32, 10)); w[0, 0] = 1.27; w[1, 1] = -0.63; w[2, 2] = .31
    params = [w, np.zeros(10)]
    _, gradient = loss_gradient("cheap", params, q, y, weights, l2)
    direction = np.zeros_like(w); direction[0, 0] = .2; direction[1, 1] = -.1; direction[3, 4] = .3
    epsilon = 1e-6
    plus = [w + epsilon * direction, np.zeros(10)]
    minus = [w - epsilon * direction, np.zeros(10)]
    numeric = (_ce(float_shadow("cheap", plus, q), y, weights, l2, [plus[0]]) -
               _ce(float_shadow("cheap", minus, q), y, weights, l2, [minus[0]])) / (2 * epsilon)
    assert numeric == pytest.approx(float(np.sum(gradient[0] * direction)), rel=2e-6, abs=2e-6)


def test_initialization_epoch_resume_and_checkpoint_rng_are_deterministic():
    first, second = initialize("full", 17), initialize("full", 17)
    for a, b in zip(first["params"], second["params"]):
        assert np.array_equal(a, b)
    q, y, weights = _inputs(7), np.arange(7) % 10, _weights(7)
    resumed_a = one_epoch(deepcopy(first), q, y, weights)
    resumed_b = one_epoch(deepcopy(second), q, y, weights)
    for a, b in zip(resumed_a["params"], resumed_b["params"]):
        assert np.array_equal(a, b)
    assert resumed_a["rng_state"] == resumed_b["rng_state"]
    assert checkpoint_metadata(resumed_a["kind"], resumed_a["params"], resumed_a["rng_state"])["parameter_shapes"] == [[32, 32], [32], [32, 10], [10]]


def test_quantizer_freezes_half_codes_with_even_rounding():
    w = np.zeros((32, 10)); w[0, 0] = 1.0; w[0, 1] = .5 / 127.0; w[0, 2] = 1.5 / 127.0
    model = export("cheap", [w, np.zeros(10)])
    assert model["W"][0, :3].tolist() == [127, 0, 2]


def test_full_mlp_integer_loss_and_independently_frozen_surrogate_derivatives():
    from autorole.models.int8_mlp import accumulate_mlp, dequantize_mlp_logits, quantize_mlp
    q = _inputs(4)
    params = [np.linspace(-.03, .04, 32 * 32).reshape(32, 32), np.linspace(1.7, 2.3, 32),
              np.linspace(-.41, .47, 32 * 10).reshape(32, 10), np.linspace(-.13, .17, 10)]
    y, weights, l2 = np.array([0, 3, 5, 9]), np.array([.2, 1., 2., .8]), .03
    model = quantize_mlp(params)
    output, h = accumulate_mlp(model, q, hidden_codes=True)
    logits = dequantize_mlp_logits(model, output)
    assert np.array_equal(deployment_forward("full", params, q), logits)
    actual, gradients = loss_gradient("full", params, q, y, weights, l2)
    assert actual == pytest.approx(_ce(logits, y, weights, l2, [params[0], params[2]]))
    x = q.astype(np.float64) / 127.
    effective = [model["W1"] * model["w1_scale"], model["b1"] * (model["w1_scale"] / 127.),
                 model["W2"] * (model["output_scale"] / (6. / 127.)), model["b2"] * model["output_scale"]]
    error = [a - b for a, b in zip(effective, params)]
    hidden_error = h.astype(np.float64) * (6. / 127.) - np.clip(x @ effective[0] + effective[1], 0, 6)
    def surrogate(candidate):
        adjusted = [a + e for a, e in zip(candidate, error)]
        hidden = np.clip(x @ adjusted[0] + adjusted[1], 0, 6) + hidden_error
        result = hidden @ adjusted[2] + adjusted[3]
        return _ce(result, y, weights, l2, [candidate[0], candidate[2]])
    rng = np.random.default_rng(720)
    for _ in range(3):
        directions = [rng.normal(size=value.shape) for value in params]
        epsilon = 1e-6
        plus = [p + epsilon * d for p, d in zip(params, directions)]
        minus = [p - epsilon * d for p, d in zip(params, directions)]
        derivative = (surrogate(plus) - surrogate(minus)) / (2 * epsilon)
        analytic = sum(float(np.sum(g * d)) for g, d in zip(gradients, directions))
        assert derivative == pytest.approx(analytic, rel=2e-6, abs=2e-7)


def test_checkpoint_roundtrip_resumes_next_epoch_and_records_actual_optimizer():
    import json
    q, y, weights = _inputs(7), np.arange(7) % 10, _weights(7)
    first = one_epoch(initialize("full", 3), q, y, weights, learning_rate=.02, batch_size=3)
    assert first["metadata"]["learning_rate"] == .02
    assert first["metadata"]["batch_size"] == 3
    restored = json.loads(json.dumps(first, default=lambda value: value.tolist()))
    a = one_epoch(first, q, y, weights)
    b = one_epoch(restored, q, y, weights)
    assert a["rng_state"] == b["rng_state"]
    assert all(np.array_equal(x, y) for x, y in zip(a["params"], b["params"]))


def test_continuous_shadow_retains_subcode_input_information():
    from autorole.models.gas_training import float_feature_shadow
    parameters = [np.ones((32, 10)), np.zeros(10)]
    continuous = np.full((1, 32), .001)
    quantized = np.zeros((1, 32), dtype=np.int8)
    assert not np.any(float_shadow("cheap", parameters, quantized))
    np.testing.assert_allclose(float_feature_shadow("cheap", parameters, continuous), .032)


@pytest.mark.parametrize("kind,params", [
    ("cheap", [np.zeros((31, 10)), np.zeros(10)]),
    ("full", [np.zeros((32, 32)), np.zeros(32), np.zeros((32, 9)), np.zeros(9)]),
])
def test_invalid_parameters_and_inputs_stop(kind, params):
    with pytest.raises(ValueError):
        loss_gradient(kind, params, _inputs(), np.zeros(5, dtype=np.int64), np.ones(5))
    with pytest.raises(ValueError):
        loss_gradient("cheap", [np.zeros((32, 10)), np.zeros(10)], np.full((1, 32), -128, dtype=np.int8),
                      np.array([0]), np.ones(1))
    with pytest.raises(ValueError):
        loss_gradient("cheap", [np.zeros((32, 10)), np.zeros(10)], _inputs(1), np.array([10]), np.ones(1))
