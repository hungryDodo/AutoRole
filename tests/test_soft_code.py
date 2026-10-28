import numpy as np
import pytest

from autorole.models.soft_code import fit_soft, loss_gradient, predict_proba


def test_weighted_soft_loss_gradient_matches_finite_difference_and_hard_labels():
    rng = np.random.default_rng(3)
    design = rng.normal(size=(5, 3)); theta = rng.normal(size=(3, 3)) / 4
    targets = rng.dirichlet(np.ones(3), size=5); weights = np.array([.4, .7, 1., 1.4, 1.5])
    loss, gradient = loss_gradient(theta, design, targets, weights, .2)
    numeric = np.empty_like(theta); eps = 1e-6
    for index in np.ndindex(theta.shape):
        moved = theta.copy(); moved[index] += eps
        plus = loss_gradient(moved, design, targets, weights, .2)[0]
        moved[index] -= 2 * eps
        numeric[index] = (plus - loss_gradient(moved, design, targets, weights, .2)[0]) / (2 * eps)
    assert loss > 0 and np.allclose(gradient, numeric, rtol=2e-6, atol=2e-7)
    labels = np.array([0, 2, 1, 0, 2]); hard = np.eye(3)[labels]
    hard_loss, hard_gradient = loss_gradient(theta, design, hard, weights, .2)
    logits = design @ theta; log_probs = logits - logits.max(1, keepdims=True)
    log_probs -= np.log(np.exp(log_probs).sum(1, keepdims=True))
    residual = np.exp(log_probs); residual[np.arange(len(labels)), labels] -= 1
    assert np.allclose(hard_loss, -np.mean(weights * log_probs[np.arange(len(labels)), labels]) + .1 * np.sum(theta ** 2))
    assert np.allclose(hard_gradient, design.T @ (residual * (weights / len(labels))[:, None]) + .2 * theta)


def test_uniform_soft_labels_have_zero_optimum_and_scaler_is_frozen():
    x = np.array([[0., 2.], [1., 2.], [2., 2.], [3., 2.]])
    original = x.copy(); targets = np.full((4, 3), 1 / 3)
    model = fit_soft(x, targets, np.array([1., 2., 3., 4.]))
    assert np.allclose(model["theta"], 0., atol=2e-7)
    assert np.array_equal(x, original) and model["centers"] is None and model["width"] is None
    probe = np.array([[100., 2.]])
    alone = predict_proba(model, probe)
    assert np.allclose(alone, predict_proba(model, np.vstack((probe, x)))[:1])
    assert np.allclose(model["row_weights"].mean(), 1.) and model["std"][1] == 1e-6


@pytest.mark.parametrize("targets,weights", [
    (np.array([[.5, .4], [.2, .8]]), np.ones(2)),
    (np.array([[.5, .5], [.2, .8]]), np.array([1., 0.])),
])
def test_invalid_targets_or_weights_are_rejected(targets, weights):
    with pytest.raises(ValueError):
        fit_soft(np.ones((2, 1)), targets, weights)
