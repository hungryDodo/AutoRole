"""Pure, frozen-artifact diagnostics for the paid-lease experiment.

These helpers intentionally only apply retained models and compare retained arrays;
they do not choose a policy, refit a model, or perform artifact I/O.
"""
from __future__ import annotations

import numpy as np

from autorole.data.casas_lease_learning import predict_utility
from autorole.models.soft_code import predict_proba


WIDTH = 806


def _features(value, name):
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] != WIDTH or not len(array) or array.dtype.kind not in "fiu":
        raise ValueError(name + " must be nonempty [rows, 806] numeric features")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(name + " must be finite")
    return array


def _labels(value, rows):
    array = np.asarray(value)
    if array.shape != (rows,) or array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise ValueError("labels must be integer rows")
    if np.any(array < 0) or np.any(array >= 11):
        raise ValueError("labels must be in [0, 10]")
    return array.astype(np.intp, copy=False)


def _finite_vector(value, rows, name):
    array = np.asarray(value)
    if array.shape != (rows,) or array.dtype.kind not in "fiu":
        raise ValueError(name + " must be numeric rows")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(name + " must be finite")
    return array


def nll(model, X, y):
    """Return one full-11-class negative log likelihood per row."""
    X = _features(X, "X")
    y = _labels(y, len(X))
    probabilities = np.asarray(predict_proba(model, X), dtype=np.float64)
    if probabilities.shape != (len(X), 11) or not np.isfinite(probabilities).all():
        raise ValueError("model must expose exactly 11 finite probabilities")
    return -np.log(np.maximum(probabilities[np.arange(len(X)), y], 1e-300))


def forecast(model, X, target, loss0, loss1, onset_counts):
    """Audit saved utility predictions against two already-computed teacher losses.

    Regret is a conditional train diagnostic, not evidence for a deployable policy.
    """
    X = _features(X, "X"); rows = len(X)
    target = _finite_vector(target, rows, "target")
    loss0 = _finite_vector(loss0, rows, "loss0")
    loss1 = _finite_vector(loss1, rows, "loss1")
    counts = np.asarray(onset_counts)
    if counts.shape != (rows,) or counts.dtype.kind not in "iu" or counts.dtype.kind == "b" or np.any(counts < 0):
        raise ValueError("onset_counts must be nonnegative integer rows")
    if not np.allclose(target, loss0 - loss1, rtol=0., atol=1e-12):
        raise ValueError("target must equal loss0 - loss1")
    if np.any(loss0 < 0) or np.any(loss1 < 0) or np.any((counts == 0) & ((loss0 != 0) | (loss1 != 0))):
        raise ValueError("nonnegative NLL and zero loss for empty leases required")
    prediction = np.asarray(predict_utility(model, X), dtype=np.float64)
    if prediction.shape != (rows,) or not np.isfinite(prediction).all():
        raise ValueError("utility prediction")
    modes = (prediction > 0).astype(np.uint8)  # exact ties remain cyclic (0)
    target_modes = (target > 0).astype(np.uint8)
    chosen = np.where(modes, loss1, loss0)
    hindsight = np.minimum(loss0, loss1)
    regret = chosen - hindsight
    nonempty = counts > 0
    onsets = int(counts.sum())
    if onsets <= 0:
        raise ValueError("at least one onset is required")
    def _rate(mask):
        return None if not np.any(mask) else float(np.mean(modes[mask] != target_modes[mask]))
    return {"arrays": {"prediction": prediction, "modes": modes,
                       "target_modes": target_modes, "regret": regret},
            "stats": {"MSE_all": float(np.mean((prediction - target) ** 2)),
                      "MSE_nonempty": None if not np.any(nonempty) else float(np.mean((prediction[nonempty] - target[nonempty]) ** 2)),
                      "zero_predictor_MSE": float(np.mean(target ** 2)),
                      "zero_predictor_MSE_nonempty": None if not np.any(nonempty) else float(np.mean(target[nonempty] ** 2)),
                      "target_mean": float(np.mean(target)), "prediction_mean": float(np.mean(prediction)),
                      "target_mean_nonempty": None if not np.any(nonempty) else float(np.mean(target[nonempty])),
                      "prediction_mean_nonempty": None if not np.any(nonempty) else float(np.mean(prediction[nonempty])),
                      "mode_disagreement_all": _rate(np.ones(rows, dtype=bool)),
                      "mode_disagreement_nonempty": _rate(nonempty),
                      "empty_leases": int((~nonempty).sum()), "leases": int(rows), "onsets": onsets,
                      "selected_loss_sum": float(chosen.sum()), "always_cyclic_loss_sum": float(loss0.sum()),
                      "always_static_loss_sum": float(loss1.sum()), "hindsight_loss_sum": float(hindsight.sum()),
                      "regret_sum": float(regret.sum()), "regret_nats_per_onset": float(regret.sum() / onsets)}}


def anchor(model, cyclicX, ownX, saved_modes):
    """Compare saved-mode own context to the cyclic-context counterfactual."""
    cyclicX = _features(cyclicX, "cyclicX"); ownX = _features(ownX, "ownX")
    if cyclicX.shape != ownX.shape:
        raise ValueError("anchor feature shapes")
    saved = np.asarray(saved_modes)
    if saved.shape != (len(ownX),) or saved.dtype.kind not in "iu" or saved.dtype.kind == "b" or np.any((saved < 0) | (saved > 1)):
        raise ValueError("saved_modes must be 0/1 integer rows")
    # Match the frozen policy's one-boundary invocation, including exact sign ties.
    anchor_scores = np.asarray([predict_utility(model, row[None])[0] for row in cyclicX], dtype=np.float64)
    own_scores = np.asarray([predict_utility(model, row[None])[0] for row in ownX], dtype=np.float64)
    anchor_modes = (anchor_scores > 0).astype(np.uint8); own_modes = (own_scores > 0).astype(np.uint8)
    if not np.array_equal(own_modes, saved):
        raise ValueError("saved modes do not match saved utility model")
    disagree = anchor_modes != own_modes
    paid_columns = [7 + 26 * node for node in range(31)]
    return {"arrays": {"anchor_scores": anchor_scores, "own_scores": own_scores,
                       "anchor_modes": anchor_modes, "own_modes": own_modes, "disagree": disagree},
            "stats": {"count": int(len(ownX)), "disagreement_count": int(disagree.sum()),
                      "disagreement_rate": float(np.mean(disagree)), "staticfrac": float(np.mean(own_modes)),
                      "mean_paid_known_fraction": float(np.mean(ownX[:, paid_columns])),
                      "anchor_static_fraction": float(np.mean(anchor_modes)), "own_static_fraction": float(np.mean(own_modes)),
                      "anchor_mean_paid_known_fraction": float(np.mean(cyclicX[:, paid_columns])),
                      "own_mean_paid_known_fraction": float(np.mean(ownX[:, paid_columns]))}}


def state_support(branch_cyclic, branch_static, train_cyclic, train_static):
    """Report support alignment; mismatches are evidence, not an exception."""
    branch_cyclic = _features(branch_cyclic, "branch_cyclic")
    branch_static = _features(branch_static, "branch_static")
    train_cyclic = _features(train_cyclic, "train_cyclic")
    train_static = _features(train_static, "train_static")
    if not (branch_cyclic.shape == branch_static.shape == train_cyclic.shape == train_static.shape):
        raise ValueError("state arrays must align")
    cyclic_l1 = np.abs(branch_cyclic - train_cyclic).sum(axis=1)
    static_l1 = np.abs(branch_static - train_static).sum(axis=1)
    cyclic_exact = cyclic_l1 == 0; static_exact = static_l1 == 0
    return {"arrays": {"cyclic_exactmatches": cyclic_exact, "static_exactmatches": static_exact,
                       "cyclic_L1norms": cyclic_l1, "static_L1norms": static_l1},
            "stats": {"rows": int(len(cyclic_l1)), "cyclic_exact_count": int(cyclic_exact.sum()),
                      "static_exact_count": int(static_exact.sum()), "cyclic_exact_rate": float(np.mean(cyclic_exact)),
                      "static_exact_rate": float(np.mean(static_exact)), "cyclic_L1_mean": float(np.mean(cyclic_l1)),
                      "static_L1_mean": float(np.mean(static_l1)), "cyclic_L1_max": float(np.max(cyclic_l1)),
                      "static_L1_max": float(np.max(static_l1))}}
