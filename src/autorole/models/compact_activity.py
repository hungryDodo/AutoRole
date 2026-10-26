"""Small, deterministic float64 classifiers for local three-class activity tasks.

The reported MAC count covers dense classifier multiplies only; it excludes the
frontend, normalization, memory traffic, softmax, and any physical cost claim.
"""
from __future__ import annotations

import numpy as np


_CLASSES = 3


def _arrays(x, y=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("X must be a nonempty finite [N, D] array")
    if y is None:
        return x
    y = np.asarray(y)
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= _CLASSES)):
        raise ValueError("y must be integer labels in [0, 2]")
    counts = np.bincount(y, minlength=_CLASSES)
    if np.any(counts == 0):
        raise ValueError("all classes 0, 1, and 2 must be present")
    return x, y.astype(np.int64, copy=False), counts


def _prepared(x, mean, std):
    x = _arrays(x)
    if x.shape[1:] != mean.shape or std.shape != mean.shape:
        raise ValueError("X dimension does not match frozen scaler")
    return np.clip((x - mean) / std, -6.0, 6.0) / 6.0


def _forward(params, x):
    if len(params) == 2:
        return x @ params[0] + params[1], None
    pre = x @ params[0] + params[1]
    hidden = np.maximum(pre, 0.0)
    return hidden @ params[2] + params[3], (pre, hidden)


def loss_gradient(params, preparedX, y, class_weights, l2):
    """Return balanced cross-entropy objective and analytic parameter gradients."""
    x, y, _ = _arrays(preparedX, y)
    params = tuple(np.asarray(p, dtype=np.float64) for p in params)
    if len(params) not in (2, 4) or any(not np.isfinite(p).all() for p in params):
        raise ValueError("params must be finite linear or one-hidden-layer arrays")
    if l2 < 0:
        raise ValueError("l2 must be nonnegative")
    weights = np.asarray(class_weights, dtype=np.float64)
    if weights.shape != (_CLASSES,) or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("class_weights must be three positive finite values")
    logits, cache = _forward(params, x)
    if logits.shape != (len(x), _CLASSES):
        raise ValueError("parameter shapes do not match X and three classes")
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    objective = -np.mean(weights[y] * log_probs[np.arange(len(y)), y])
    objective += 0.5 * l2 * sum(np.sum(p * p) for p in params[::2])
    dlogits = np.exp(log_probs)
    dlogits[np.arange(len(y)), y] -= 1.0
    dlogits *= weights[y, None] / len(y)
    if cache is None:
        grads = (x.T @ dlogits + l2 * params[0], dlogits.sum(axis=0))
    else:
        pre, hidden = cache
        dhidden = (dlogits @ params[2].T) * (pre > 0.0)
        grads = (x.T @ dhidden + l2 * params[0], dhidden.sum(axis=0),
                 hidden.T @ dlogits + l2 * params[2], dlogits.sum(axis=0))
    if not np.isfinite(objective) or any(not np.isfinite(g).all() for g in grads):
        raise ValueError("nonfinite objective or gradient")
    return float(objective), grads


def _cost(params):
    parameter_count = int(sum(p.size for p in params))
    macs = int(params[0].shape[0] * params[0].shape[1])
    if len(params) == 4:
        macs += int(params[2].shape[0] * params[2].shape[1])
    return parameter_count, macs


def fit_model(X, y, *, hidden=None, seed, steps=400, learning_rate=.01, l2=1e-4):
    """Fit a shared local classifier with full-batch Adam and frozen training scaling."""
    x, y, counts = _arrays(X, y)
    if hidden is not None and (not isinstance(hidden, int) or hidden <= 0):
        raise ValueError("hidden must be a positive integer or None")
    if not isinstance(steps, int) or steps < 0 or learning_rate <= 0 or l2 < 0:
        raise ValueError("steps, learning_rate, or l2 is invalid")
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-6)
    prepared = _prepared(x, mean, std)
    weights = len(y) / (_CLASSES * counts.astype(np.float64))
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    if hidden is None:
        params = [rng.normal(0.0, 1.0 / np.sqrt(d), (d, _CLASSES)), np.zeros(_CLASSES)]
    else:
        params = [rng.normal(0.0, 1.0 / np.sqrt(d), (d, hidden)), np.zeros(hidden),
                  rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, _CLASSES)), np.zeros(_CLASSES)]
    moment = [np.zeros_like(p) for p in params]
    velocity = [np.zeros_like(p) for p in params]
    initial, _ = loss_gradient(params, prepared, y, weights, l2)
    log = [(0, initial)]
    clipped = 0
    for step in range(1, steps + 1):
        _, grads = loss_gradient(params, prepared, y, weights, l2)
        norm = float(np.sqrt(sum(np.sum(g * g) for g in grads)))
        if norm > 5.0:
            grads = tuple(g * (5.0 / norm) for g in grads)
            clipped += 1
        for i, grad in enumerate(grads):
            moment[i] = .9 * moment[i] + .1 * grad
            velocity[i] = .999 * velocity[i] + .001 * grad * grad
            params[i] -= learning_rate * (moment[i] / (1.0 - .9 ** step)) / (np.sqrt(velocity[i] / (1.0 - .999 ** step)) + 1e-8)
        if step % 50 == 0:
            log.append((step, loss_gradient(params, prepared, y, weights, l2)[0]))
    final, final_grads = loss_gradient(params, prepared, y, weights, l2)
    if not log or log[-1][0] != steps:
        log.append((steps, final))
    frozen = tuple(p.copy() for p in params)
    parameter_count, macs = _cost(frozen)
    return {
        "params": frozen, "all_params": frozen, "mean": mean, "std": std,
        "scaler": {"mean": mean, "std": std, "std_floor": 1e-6},
        "hidden": hidden, "class_weights": weights, "parameter_count": parameter_count, "macs_forward": macs,
        "cost_excludes": "frontend, normalization, memory traffic, softmax, and physical hardware claims",
        "cost": {"parameter_count": parameter_count, "macs_forward": macs},
        "seed": seed, "steps": steps, "learning_rate": learning_rate, "l2": l2,
        "runtime_counts": {"steps": steps, "gradient_evaluations": steps + 2 + steps // 50, "clipped_steps": clipped},
        "initial_objective": initial, "final_objective": final,
        "gradient_norm": float(np.sqrt(sum(np.sum(g * g) for g in final_grads))),
        "loss_log_every_50": log, "clipped_step_count": clipped,
    }


def predict_proba(model, X):
    """Compute probabilities using only the model's frozen training scaler and weights."""
    if not isinstance(model, dict) or not {"params", "mean", "std"} <= model.keys():
        raise ValueError("model must be returned by fit_model")
    prepared = _prepared(X, np.asarray(model["mean"], dtype=np.float64), np.asarray(model["std"], dtype=np.float64))
    logits, _ = _forward(tuple(model["params"]), prepared)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    return np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)


__all__ = ["fit_model", "loss_gradient", "predict_proba"]
