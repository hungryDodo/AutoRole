import numpy as np

from autorole.models.compact_activity import fit_model
from autorole.models.compact_optimization import polish_model


def _data(seed=33, n=45, d=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = np.arange(n) % 3
    x[:, 0] += 2 * y
    return x, y


def test_linear_polish_reduces_objective_and_preserves_input_model():
    x, y = _data()
    model = fit_model(x, y, seed=8, steps=8)
    before_params = tuple(p.copy() for p in model["params"])
    before_mean, before_std = model["mean"].copy(), model["std"].copy()
    polished = polish_model(model, x, y, maxiter=20, maxfun=100)
    details = polished["polish"]
    assert details["final_objective"] <= details["start_objective"]
    assert details["gradient_norm"] >= 0
    assert all(np.array_equal(a, b) for a, b in zip(before_params, model["params"]))
    assert np.array_equal(model["mean"], before_mean) and np.array_equal(model["std"], before_std)


def test_mlp_polish_reports_outcome_and_consistent_call_trace():
    x, y = _data()
    model = fit_model(x, y, hidden=4, seed=2, steps=8)
    polished = polish_model(model, x, y, maxiter=4, maxfun=20)
    details = polished["polish"]
    assert details["final_objective"] <= details["start_objective"] or details["failed"]
    assert details["total_calls_including_final"] == len(details["trace"])
    assert details["total_calls_including_final"] == details["nfev"] + 1
    assert all(set(item) == {"loss", "gradient_norm"} for item in details["trace"])
