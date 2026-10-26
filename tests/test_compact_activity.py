import numpy as np
import pytest

from autorole.models.compact_activity import fit_model, loss_gradient, predict_proba


def _data(seed=4, n=60, d=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = np.arange(n) % 3
    x[:, 0] += y * 2.0
    return x, y


@pytest.mark.parametrize("params", [
    (np.array([[.2, -.3, .1], [.4, .1, -.2]]), np.array([.1, -.1, .2])),
    (np.array([[.2, .3], [.4, -.2]]), np.array([.3, .2]), np.array([[.2, -.1, .4], [.1, .3, -.2]]), np.array([.1, -.2, .2])),
])
def test_loss_gradient_matches_finite_difference(params):
    x = np.array([[.2, -.4], [-.3, .5], [.6, .1]], dtype=float)
    y, weights, l2 = np.array([0, 1, 2]), np.ones(3), .03
    _, grads = loss_gradient(params, x, y, weights, l2)
    for index, parameter in enumerate(params):
        for flat in range(parameter.size):
            plus = [p.copy() for p in params]; minus = [p.copy() for p in params]
            plus[index].flat[flat] += 1e-6; minus[index].flat[flat] -= 1e-6
            numeric = (loss_gradient(plus, x, y, weights, l2)[0] - loss_gradient(minus, x, y, weights, l2)[0]) / 2e-6
            assert grads[index].flat[flat] == pytest.approx(numeric, abs=1e-7)


def test_same_seed_is_repeatable_and_costs_are_exposed():
    x, y = _data(d=32)
    first = fit_model(x, y, hidden=16, seed=7, steps=4)
    second = fit_model(x, y, hidden=16, seed=7, steps=4)
    assert first["parameter_count"] == 579 and first["macs_forward"] == 560
    assert all(np.array_equal(a, b) for a, b in zip(first["params"], second["params"]))


def test_frozen_scaler_makes_prediction_batch_invariant():
    x, y = _data()
    model = fit_model(x, y, seed=3, steps=5)
    probe = x[:2] + 20
    alone = predict_proba(model, probe)
    together = predict_proba(model, np.vstack((probe, x[2:] + 1000)))[:2]
    assert np.allclose(alone, together)
    assert np.array_equal(model["mean"], x.mean(axis=0))
    assert np.array_equal(model["std"], np.maximum(x.std(axis=0), 1e-6))


def test_simple_three_class_fit_reduces_loss():
    x, y = _data(n=90)
    model = fit_model(x, y, hidden=6, seed=1, steps=80, learning_rate=.03)
    assert model["final_objective"] < model["initial_objective"]
    assert np.isfinite(predict_proba(model, x)).all()


def test_runtime_metadata_counts_every_fifty_step_loss_log():
    x, y = _data()
    model = fit_model(x, y, seed=9, steps=50, learning_rate=.02, l2=.002)
    assert model["runtime_counts"]["gradient_evaluations"] == 53
    assert (model["seed"], model["steps"], model["learning_rate"], model["l2"]) == (9, 50, .02, .002)
