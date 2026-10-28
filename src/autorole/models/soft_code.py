"""Certified convex linear soft-label decoder for train-only distillation."""
from __future__ import annotations

import numpy as np


def _classes(count: int) -> int:
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or not 2 <= count <= 32:
        raise ValueError("targets must have 2 through 32 classes")
    return int(count)


def _arrays(X, targets, row_weights):
    x = np.asarray(X, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    weights = np.asarray(row_weights, dtype=np.float64)
    if (x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0 or not np.isfinite(x).all()
            or target.ndim != 2 or target.shape[0] != len(x) or not 2 <= target.shape[1] <= 32
            or not np.isfinite(target).all() or np.any(target < 0)
            or not np.allclose(target.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
            or weights.shape != (len(x),) or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("X, soft targets, or row weights are invalid")
    # The objective uses a mean rather than a sum, so this makes its scale explicit.
    weight_mean = weights.mean()
    if not np.isfinite(weight_mean) or weight_mean <= 0:
        raise ValueError("row weights cannot be normalized safely")
    return x, target, weights / weight_mean


def _options(ridge, maxiter, maxfun, gtol, ftol):
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    if (any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
            for v in (maxiter, maxfun))
            or not np.isfinite(gtol) or gtol <= 0 or not np.isfinite(ftol) or ftol <= 0):
        raise ValueError("optimizer options are invalid")


def loss_gradient(theta, design, targets, row_weights, ridge):
    """Weighted soft-label cross entropy plus ridge on all coefficients."""
    design = np.asarray(design, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    weights = np.asarray(row_weights, dtype=np.float64)
    if (design.ndim != 2 or design.shape[0] == 0 or not np.isfinite(design).all()
            or targets.ndim != 2 or targets.shape[0] != len(design)
            or theta.shape != (design.shape[1], targets.shape[1]) or not np.isfinite(theta).all()
            or targets.shape[1] < 2 or targets.shape[1] > 32 or not np.isfinite(targets).all()
            or np.any(targets < 0) or not np.allclose(targets.sum(axis=1), 1., rtol=0., atol=1e-12)
            or weights.shape != (len(design),) or not np.isfinite(weights).all() or np.any(weights <= 0)
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("invalid objective arrays or ridge")
    logits = design @ theta
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -np.mean(weights * np.sum(targets * log_probs, axis=1)) + .5 * ridge * np.sum(theta * theta)
    residual = (np.exp(log_probs) - targets) * (weights / len(design))[:, None]
    return float(loss), design.T @ residual + ridge * theta


def _prepare(X, mean, std):
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1:] != mean.shape or not np.isfinite(x).all():
        raise ValueError("X does not match frozen scaler")
    return np.clip((x - mean) / std, -6., 6.) / 6.


def fit_soft(X, targets, row_weights, *, ridge=.001, maxiter=300, maxfun=500, gtol=1e-8, ftol=1e-14):
    """Fit the deterministic, strongly-convex linear decoder on soft labels."""
    from scipy.optimize import minimize

    _options(ridge, maxiter, maxfun, gtol, ftol)
    x, target, weights = _arrays(X, targets, row_weights)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-6)
    prepared = _prepare(x, mean, std)
    design = np.column_stack((prepared, np.ones(len(x), dtype=np.float64)))
    initial = np.zeros((design.shape[1], _classes(target.shape[1])), dtype=np.float64)
    trace = []

    def objective(flat):
        loss, gradient = loss_gradient(flat.reshape(initial.shape), design, target, weights, ridge)
        trace.append({"loss": loss, "gradient_norm": float(np.linalg.norm(gradient))})
        return loss, gradient.ravel()

    result = minimize(objective, initial.ravel(), jac=True, method="L-BFGS-B",
                      options={"maxiter": int(maxiter), "maxfun": int(maxfun), "gtol": gtol, "ftol": ftol})
    final_loss, final_gradient = objective(result.x)
    theta = result.x.reshape(initial.shape).copy()
    gradient_norm = float(np.linalg.norm(final_gradient))
    return {
        "basis": "linear", "theta": theta, "mean": mean, "std": std,
        "n_classes": int(target.shape[1]), "centers": None, "width": None,
        "row_weights": weights, "actual_row_weights": weights, "ridge": float(ridge),
        "initial_objective": trace[0]["loss"], "final_objective": final_loss,
        "gradient_norm": gradient_norm,
        "gap_upper_bound": float(gradient_norm ** 2 / (2. * ridge)),
        "success": bool(result.success), "status": int(result.status), "message": str(result.message),
        "nit": int(result.nit), "nfev": int(result.nfev), "njev": int(result.njev),
        "trace": trace, "total_calls_including_final": len(trace),
        "cost": {"storage_elements": int(theta.size + mean.size + std.size),
                 "storage_bytes_float64": int((theta.size + mean.size + std.size) * 8),
                 "classifier_macs_excluding_bias": int((design.shape[1] - 1) * target.shape[1]),
                 "bias_adds": int(target.shape[1]),
                 "excludes": "physical memory, energy, and hardware claims"},
    }


def predict_proba(model, X):
    """Apply a frozen scaler and the fitted linear softmax head."""
    if not isinstance(model, dict) or not {"basis", "theta", "mean", "std", "n_classes"} <= model.keys() or model["basis"] != "linear":
        raise ValueError("model must be returned by fit_soft")
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    n_classes = _classes(model["n_classes"])
    design = np.column_stack((_prepare(X, mean, std), np.ones(len(np.asarray(X)), dtype=np.float64)))
    theta = np.asarray(model["theta"], dtype=np.float64)
    if theta.shape != (design.shape[1], n_classes) or not np.isfinite(theta).all():
        raise ValueError("model theta shape does not match frozen features")
    logits = design @ theta
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    return probabilities / probabilities.sum(axis=1, keepdims=True)


__all__ = ["fit_soft", "loss_gradient", "predict_proba"]
