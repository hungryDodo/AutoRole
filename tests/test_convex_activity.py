import numpy as np
import pytest

from autorole.models.convex_activity import _centers, fit_convex, loss_gradient, predict_proba


def _data(seed=40, n=45, d=2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)); y = np.arange(n) % 3
    x[:, 0] += 2 * y
    return x, y


def test_softmax_gradient_matches_finite_difference_including_bias():
    design = np.array([[.2, -.1, 1.], [-.3, .4, 1.], [.5, .2, 1.]])
    theta = np.arange(9, dtype=float).reshape(3, 3) / 10
    y = np.array([0, 1, 2])
    _, gradient = loss_gradient(theta, design, y, np.ones(3), .01)
    for index in range(theta.size):
        plus, minus = theta.copy(), theta.copy()
        plus.flat[index] += 1e-6; minus.flat[index] -= 1e-6
        numeric = (loss_gradient(plus, design, y, np.ones(3), .01)[0] - loss_gradient(minus, design, y, np.ones(3), .01)[0]) / 2e-6
        assert gradient.flat[index] == pytest.approx(numeric, abs=1e-7)


def test_weighted_objective_is_ridge_strongly_convex_for_perturbations():
    design = np.array([[.2, -.1, 1.], [-.3, .4, 1.], [.5, .2, 1.], [.1, .6, 1.]])
    y, weights, ridge = np.array([0, 1, 2, 1]), np.array([.7, 1.1, 1.4]), .03
    u = np.arange(9, dtype=float).reshape(3, 3) / 20
    objective, gradient = loss_gradient(u, design, y, weights, ridge)
    for delta in (np.eye(3), -np.eye(3) / 3, np.full((3, 3), .04)):
        v = u + delta
        lower_bound = objective + np.sum(gradient * delta) + ridge * np.sum(delta * delta) / 2
        assert loss_gradient(v, design, y, weights, ridge)[0] >= lower_bound - 1e-12


def test_gap_certificate_equals_ridge_term_for_balanced_identical_logits():
    design = np.tile(np.array([[.2, 1.]]), (6, 1))
    y, ridge = np.array([0, 1, 2, 0, 1, 2]), .04
    theta = np.repeat(np.array([[.3], [-.2]]), 3, axis=1)
    objective, gradient = loss_gradient(theta, design, y, np.ones(3), ridge)
    ridge_term = ridge * np.sum(theta * theta) / 2
    certificate = np.sum(gradient * gradient) / (2 * ridge)
    assert objective == pytest.approx(np.log(3) + ridge_term)
    assert certificate == pytest.approx(ridge_term)


def test_linear_fit_decreases_objective_and_has_gap_certificate():
    x, y = _data()
    model = fit_convex(x, y, maxiter=40, maxfun=100)
    assert model["final_objective"] <= model["initial_objective"]
    assert model["gap_upper_bound"] == pytest.approx(model["gradient_norm"] ** 2 / (2e-3))


def test_rbf_is_deterministic_and_prediction_is_batch_invariant():
    x, y = _data(n=12)
    first = fit_convex(x, y, basis="rbf", n_centers=5, maxiter=8, maxfun=30)
    second = fit_convex(x, y, basis="rbf", n_centers=5, maxiter=8, maxfun=30)
    assert np.array_equal(first["centers"], second["centers"]) and first["width"] == second["width"]
    probe = x[:2] + 20
    assert np.allclose(predict_proba(first, probe), predict_proba(first, np.vstack((probe, x[2:] + 100)))[:2])
    actual_elements = (first["theta"].size + first["mean"].size + first["std"].size
                       + first["centers"].size + np.asarray(first["width"]).size)
    assert first["cost"]["storage_elements"] == actual_elements
    assert first["cost"]["storage_bytes_float64"] == actual_elements * 8


def test_rbf_first_center_is_clipped_origin_not_clipped_mean():
    clipped = np.array([[.1, 0.], [.4, .4], [.9, .9], [.8, .7]])
    first, _ = _centers(clipped, 3)
    second, _ = _centers(clipped, 3)
    assert np.array_equal(first, second)
    assert np.array_equal(first[0], clipped[0])


def test_input_is_not_mutated_and_invalid_labels_or_centers_fail():
    x, y = _data(n=12)
    original = x.copy()
    fit_convex(x, y, maxiter=4, maxfun=10)
    assert np.array_equal(x, original)
    with pytest.raises(ValueError, match="all classes"):
        fit_convex(x, np.zeros(len(x), dtype=int))
    duplicate = np.zeros((9, 2)); labels = np.arange(9) % 3
    with pytest.raises(ValueError, match="requested"):
        fit_convex(duplicate, labels, basis="rbf", n_centers=2)
