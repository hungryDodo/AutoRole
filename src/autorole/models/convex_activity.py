"""Certified convex softmax heads over frozen linear or RBF activity features."""
from __future__ import annotations

import numpy as np


_CLASSES = 3


def _class_count(n_classes):
    if not isinstance(n_classes, (int, np.integer)) or isinstance(n_classes, (bool, np.bool_)) or not 2 <= n_classes <= 32:
        raise ValueError("n_classes must be an integer in [2, 32]")
    return int(n_classes)


def _training_arrays(X, y, n_classes=_CLASSES):
    n_classes = _class_count(n_classes)
    x = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if (x.ndim != 2 or not len(x) or not np.isfinite(x).all() or y.shape != (len(x),)
            or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= n_classes))):
        raise ValueError("X must be finite [N, D] and valid labels")
    counts = np.bincount(y, minlength=n_classes)
    if np.any(counts == 0):
        raise ValueError("all classes in the configured vocabulary must be present")
    return x, y.astype(np.int64, copy=False), counts


def _prepare(X, mean, std):
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1:] != mean.shape or not np.isfinite(x).all():
        raise ValueError("X does not match frozen scaler")
    return np.clip((x - mean) / std, -6.0, 6.0) / 6.0


def _centers(x, count):
    if x.shape[1] != 2:
        raise ValueError("rbf basis requires exactly two cheap input features")
    if not isinstance(count, int) or count <= 0 or count > len(x):
        raise ValueError("n_centers must be a positive count no larger than training rows")
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(np.argmin(np.sum(x * x, axis=1)))
    minimum = np.sum((x - x[selected[0]]) ** 2, axis=1)
    for index in range(1, count):
        candidate = int(np.argmax(minimum))
        if minimum[candidate] <= 0.0:
            raise ValueError("rbf training data lacks the requested number of distinct centers")
        selected[index] = candidate
        minimum = np.minimum(minimum, np.sum((x - x[candidate]) ** 2, axis=1))
    result = x[selected].copy()
    if len(np.unique(result, axis=0)) != count:
        raise ValueError("rbf centers must be distinct")
    distances = np.sqrt(np.sum((result[:, None, :] - result[None, :, :]) ** 2, axis=2))
    nearest = np.min(np.where(distances > 0, distances, np.inf), axis=1)
    positive = nearest[np.isfinite(nearest) & (nearest > 0)]
    if not len(positive):
        raise ValueError("rbf center distances must be finite and positive")
    return result, float(np.median(positive))


def _design(prepared, basis, centers=None, width=None):
    if basis == "linear":
        features = prepared
    elif basis == "rbf":
        if centers is None or width is None or not np.isfinite(width) or width <= 0:
            raise ValueError("rbf requires finite frozen centers and width")
        if prepared.shape[1] != 2 or centers.ndim != 2 or centers.shape[1] != 2:
            raise ValueError("rbf basis requires two-dimensional inputs and centers")
        squared = np.sum((prepared[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        features = np.exp(-squared / (2.0 * width * width))
    else:
        raise ValueError("basis must be 'linear' or 'rbf'")
    return np.column_stack((features, np.ones(len(prepared), dtype=np.float64)))


def loss_gradient(theta, design, y, class_weights, ridge, *, n_classes=_CLASSES):
    """Balanced cross-entropy plus ridge on every coefficient, including bias."""
    design = np.asarray(design, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    y = np.asarray(y)
    weights = np.asarray(class_weights, dtype=np.float64)
    n_classes = _class_count(n_classes)
    if (design.ndim != 2 or theta.shape != (design.shape[1], n_classes) or y.shape != (len(design),)
            or weights.shape != (n_classes,) or ridge <= 0 or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= n_classes)) or not np.isfinite(design).all()
            or not np.isfinite(theta).all() or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("invalid objective arrays or ridge")
    logits = design @ theta
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -np.mean(weights[y] * log_probs[np.arange(len(y)), y]) + .5 * ridge * np.sum(theta * theta)
    residual = np.exp(log_probs)
    residual[np.arange(len(y)), y] -= 1.0
    residual *= weights[y, None] / len(y)
    gradient = design.T @ residual + ridge * theta
    return float(loss), gradient


def fit_convex(X, y, *, basis="linear", n_centers=190, width_factor=2., ridge=1e-3,
               maxiter=1000, maxfun=2000, gtol=1e-8, ftol=1e-14, n_classes=_CLASSES):
    """Fit a strongly convex configurable-class softmax head with a gap bound."""
    from scipy.optimize import minimize

    n_classes = _class_count(n_classes)
    x, y, counts = _training_arrays(X, y, n_classes)
    if (basis not in {"linear", "rbf"} or not np.isfinite(ridge) or ridge <= 0
            or not np.isfinite(width_factor) or width_factor <= 0):
        raise ValueError("invalid basis, ridge, or width_factor")
    if (not all(isinstance(v, int) and v > 0 for v in (maxiter, maxfun))
            or not np.isfinite(gtol) or gtol <= 0 or not np.isfinite(ftol) or ftol <= 0):
        raise ValueError("invalid optimizer options")
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    prepared = _prepare(x, mean, std)
    centers = None
    width = None
    if basis == "rbf":
        centers, nearest_median = _centers(prepared, n_centers)
        width = width_factor * nearest_median
        if not np.isfinite(width) or width <= 0:
            raise ValueError("rbf width must be finite and positive")
    design = _design(prepared, basis, centers, width)
    weights = len(y) / (n_classes * counts.astype(np.float64))
    initial = np.zeros((design.shape[1], n_classes), dtype=np.float64)
    trace = []

    def objective(flat):
        loss, gradient = loss_gradient(flat.reshape(initial.shape), design, y, weights, ridge, n_classes=n_classes)
        trace.append({"loss": loss, "gradient_norm": float(np.linalg.norm(gradient))})
        return loss, gradient.ravel()

    result = minimize(objective, initial.ravel(), jac=True, method="L-BFGS-B",
                      options={"maxiter": maxiter, "maxfun": maxfun, "gtol": gtol, "ftol": ftol})
    final_loss, final_gradient = objective(result.x)
    theta = result.x.reshape(initial.shape).copy()
    storage_elements = theta.size + mean.size + std.size + (0 if centers is None else centers.size) + (0 if width is None else 1)
    feature_count = design.shape[1] - 1
    rbf_ops = None if basis == "linear" else {
        "exponentials": n_centers, "coordinate_differences": n_centers * 2,
        "coordinate_squares": n_centers * 2, "distance_adds": n_centers, "kernel_scales": n_centers,
    }
    return {
        "basis": basis, "theta": theta, "mean": mean, "std": std, "n_classes": n_classes,
        "scaler": {"mean": mean, "std": std, "std_floor": 1e-6}, "centers": centers, "width": width,
        "class_weights": weights, "ridge": ridge, "width_factor": width_factor,
        "initial_objective": trace[0]["loss"], "final_objective": final_loss,
        "gradient_norm": float(np.linalg.norm(final_gradient)),
        "gap_upper_bound": float(np.sum(final_gradient * final_gradient) / (2.0 * ridge)),
        "success": bool(result.success), "status": int(result.status), "message": str(result.message),
        "nit": int(result.nit), "nfev": int(result.nfev), "njev": int(result.njev),
        "trace": trace, "total_calls_including_final": len(trace),
        "cost": {"storage_elements": int(storage_elements), "storage_bytes_float64": int(storage_elements * 8),
                 "classifier_macs_excluding_bias": int(feature_count * n_classes), "bias_adds": n_classes,
                 "rbf_feature_operations": rbf_ops,
                 "excludes": "physical memory, energy, and hardware claims"},
    }


def predict_proba(model, X):
    """Predict with the stored scaler, basis parameters, and softmax head only."""
    if not isinstance(model, dict) or not {"basis", "theta", "mean", "std"} <= model.keys():
        raise ValueError("model must be returned by fit_convex")
    mean, std = np.asarray(model["mean"], dtype=np.float64), np.asarray(model["std"], dtype=np.float64)
    design = _design(_prepare(X, mean, std), model["basis"], model.get("centers"), model.get("width"))
    n_classes = _class_count(model.get("n_classes", _CLASSES))
    theta = np.asarray(model["theta"], dtype=np.float64)
    if theta.shape != (design.shape[1], n_classes):
        raise ValueError("model theta shape does not match frozen features")
    logits = design @ theta
    shifted = logits - logits.max(axis=1, keepdims=True)
    probability = np.exp(shifted)
    return probability / probability.sum(axis=1, keepdims=True)


__all__ = ["fit_convex", "loss_gradient", "predict_proba"]
