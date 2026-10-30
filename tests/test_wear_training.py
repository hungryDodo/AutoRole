"""Contract tests for the source-free ordinary WEAR float trainer."""

import numpy as np
import pytest

from autorole.models.wear_training import (
    advance_training,
    initialize_training,
    loss_gradient,
    participant_class_weights,
    predict_float,
)


def _fit_data(n=57):
    """Small, source-free data using the required 19-class label space."""
    rng = np.random.default_rng(808)
    q = rng.integers(-127, 128, size=(n, 18), dtype=np.int16).astype(np.int8)
    y = np.arange(n, dtype=np.int64) % 19
    participant_ids = np.arange(n, dtype=np.int64) % 8
    return q.astype(np.float64) / 127.0, y, participant_ids


def _finite_difference(params, x, y, weights, l2):
    _, gradients = loss_gradient(params, x, y, weights, l2)
    for array_index, array in enumerate(params):
        for flat_index in range(array.size):
            plus = [value.copy() for value in params]
            minus = [value.copy() for value in params]
            plus[array_index].flat[flat_index] += 1e-6
            minus[array_index].flat[flat_index] -= 1e-6
            numerical = (
                loss_gradient(plus, x, y, weights, l2)[0]
                - loss_gradient(minus, x, y, weights, l2)[0]
            ) / 2e-6
            assert gradients[array_index].flat[flat_index] == pytest.approx(numerical, abs=2e-7)


def test_loss_gradient_matches_weighted_finite_difference_for_affine_and_relu6():
    x = np.array([[.2, -.4], [-.3, .5], [.6, .1]], dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.int64)
    weights = np.array([.5, 1.5, 2.], dtype=np.float64)
    affine = [np.array([[.2, -.3, .1], [.4, .1, -.2]]), np.array([.1, -.1, .2])]
    # All preactivations lie strictly within (0, 6), so ReLU6's derivative is defined.
    mlp = [
        np.array([[.2, -.1], [.3, .4]]), np.array([.3, .4]),
        np.array([[.2, -.3, .1], [.4, .1, -.2]]), np.array([.1, -.1, .2]),
    ]
    _finite_difference(affine, x, y, weights, .03)
    _finite_difference(mlp, x, y, weights, .03)


def test_relu6_boundary_is_clamped_and_biases_are_never_l2_penalized():
    x = np.array([[1.0], [-1.0]], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)
    weights = np.ones(2, dtype=np.float64)
    params = [np.array([[8.0, -8.0]]), np.array([0.0, 0.0]), np.zeros((2, 19)), np.zeros(19)]
    logits = predict_float(params, x)
    assert np.array_equal(logits, np.zeros((2, 19)))
    _, gradients = loss_gradient(params, x, y, weights, .25)
    assert np.array_equal(gradients[0], .25 * params[0])
    assert np.array_equal(gradients[1], np.zeros_like(params[1]))
    _, unregularized = loss_gradient(params, x, y, weights, 0.0)
    assert np.array_equal(gradients[1], unregularized[1])
    assert np.array_equal(gradients[3], unregularized[3])


def test_weighted_objective_is_arithmetic_batch_mean_and_extreme_logits_are_finite():
    x = np.zeros((3, 1), dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.int64)
    weights = np.array([.25, 2., 4.], dtype=np.float64)  # deliberately not mean-one
    zeros = [np.zeros((1, 3)), np.zeros(3)]
    loss, _ = loss_gradient(zeros, x, y, weights, 0.0)
    assert loss == pytest.approx(np.log(3.) * weights.mean())
    extreme = [np.array([[1000., -1000., 0.]]), np.zeros(3)]
    loss, gradients = loss_gradient(extreme, np.array([[1.]], dtype=np.float64), np.array([1]), np.array([2.]), 0.0)
    assert np.isfinite(loss) and all(np.isfinite(gradient).all() for gradient in gradients)


def test_participant_class_weights_follow_exact_product_and_do_not_use_features():
    y = np.array([0, 0, 1, 1, 1, 2], dtype=np.int64)
    participant_ids = np.array([4, 4, 9, 9, 9, 9], dtype=np.int64)
    got = participant_class_weights(y, participant_ids)
    expected = np.array([1.5, 1.5, .5, .5, .5, 1.5], dtype=np.float64)
    assert np.array_equal(got, expected)
    assert got.mean() == 1.0


@pytest.mark.parametrize("architecture, parameter_shapes", [
    ("affine18to19", [(18, 19), (19,)]),
    ("mlp18-32relu6-19", [(18, 32), (32,), (32, 19), (19,)]),
])
def test_initialization_is_float64_and_has_exact_architectures(architecture, parameter_shapes):
    x, y, participant_ids = _fit_data()
    state = initialize_training(x, y, participant_ids, architecture, seed=17)
    assert state["step"] == 0
    assert state["architecture"] == architecture
    assert set(("params", "moments", "velocity", "rng_state", "step", "weights")) <= state.keys()
    assert [value.shape for value in state["params"]] == parameter_shapes
    assert all(value.dtype == np.float64 for value in state["params"])
    assert all(np.array_equal(value, np.zeros_like(value)) for value in state["moments"] + state["velocity"])
    assert np.array_equal(state["weights"], participant_class_weights(y, participant_ids))


def test_split_resume_is_bitwise_identical_to_uninterrupted_training_for_both_architectures():
    x, y, participant_ids = _fit_data()
    for architecture in ("affine18to19", "mlp18-32relu6-19"):
        whole = initialize_training(x, y, participant_ids, architecture, seed=29)
        split = initialize_training(x, y, participant_ids, architecture, seed=29)
        advance_training(whole, x, y, participant_ids, updates=11)
        advance_training(split, x, y, participant_ids, updates=4)
        advance_training(split, x, y, participant_ids, updates=7)
        assert whole["step"] == split["step"] == 11
        for field in ("params", "moments", "velocity"):
            assert all(np.array_equal(a, b) for a, b in zip(whole[field], split[field]))
        assert whole["rng_state"] == split["rng_state"]


def test_training_guards_shape_label_id_and_fixed_budget_contract():
    x, y, participant_ids = _fit_data()
    y_missing = y.copy(); y_missing[y_missing == 18] = 17
    missing_state = initialize_training(x, y_missing, participant_ids, "affine18to19", 1)
    assert missing_state["params"][-1].shape == (19,)
    bad_y = y.copy(); bad_y[0] = 19
    with pytest.raises(ValueError, match="outside"):
        initialize_training(x, bad_y, participant_ids, "affine18to19", 1)
    with pytest.raises(ValueError, match="architecture"):
        initialize_training(x, y, participant_ids, "other", 1)
    state = initialize_training(x, y, participant_ids, "affine18to19", 1)
    with pytest.raises(ValueError, match="500"):
        advance_training(state, x, y, participant_ids, updates=501)
    near_limit = dict(state, step=3999)
    with pytest.raises(ValueError, match="4000"):
        advance_training(near_limit, x, y, participant_ids, updates=2)
    with pytest.raises(ValueError, match="participant"):
        advance_training(state, x, y, participant_ids + 1, updates=1)
    mutated = x.copy(); mutated[0, 0] += 1e-3
    with pytest.raises(ValueError, match="features"):
        advance_training(state, mutated, y, participant_ids, updates=1)
