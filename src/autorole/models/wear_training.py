"""Deterministic float64 training for the frozen ordinary WEAR classifiers.

``predict_float`` returns unnormalised logits.  Parameters are either
``[W, b]`` (affine) or ``[W1, b1, W2, b2]`` (ReLU6 MLP).  Training state is
a plain dictionary of scalars, arrays, lists, and a JSON-safe NumPy RNG state,
so callers may checkpoint arrays separately without losing sampler continuity.
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np


_CLASSES = 19
_BATCH_SIZE = 512
_MAX_STEPS = 4000
_L2 = 1e-4
_LEARNING_RATE = 0.003
_BETA1 = 0.9
_BETA2 = 0.999
_EPSILON = 1e-8
_CLIP_NORM = 5.0
_ARCHITECTURES = {"affine18to19", "mlp18-32relu6-19"}


def _arrays(params):
    if not isinstance(params, (list, tuple)) or len(params) not in (2, 4):
        raise ValueError("params must be affine [W, b] or MLP [W1, b1, W2, b2]")
    values = [np.asarray(value, dtype=np.float64) for value in params]
    if any(value.ndim != 2 for value in values[::2]) or any(value.ndim != 1 for value in values[1::2]):
        raise ValueError("weight matrices and bias vectors have invalid dimensions")
    if len(values) == 2:
        valid = values[0].shape[1] == values[1].shape[0]
    else:
        valid = (values[0].shape[1] == values[1].shape[0]
                 and values[2].shape == (values[1].shape[0], values[3].shape[0]))
    if not valid or not all(np.isfinite(value).all() for value in values):
        raise ValueError("params have incompatible shapes or non-finite values")
    return values


def _features(x, dimension=None):
    values = np.asarray(x)
    if values.dtype != np.float64 or values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("X must be a finite float64 2D array")
    if dimension is not None and values.shape[1] != dimension:
        raise ValueError("X feature dimension does not match parameters")
    return values


def _labels(y, n_rows, n_classes=None, *, strict_19=False):
    values = np.asarray(y)
    if values.ndim != 1 or values.shape[0] != n_rows or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("y must be an integer vector aligned with X")
    if n_classes is not None and (np.any(values < 0) or np.any(values >= n_classes)):
        raise ValueError("y contains a label outside the model classes")
    if strict_19 and n_classes != _CLASSES:
        raise ValueError("the fixed head must retain all 19 output classes")
    return values.astype(np.int64, copy=False)


def _ids(participant_ids, n_rows):
    values = np.asarray(participant_ids)
    if values.ndim != 1 or values.shape[0] != n_rows:
        raise ValueError("participant_ids must be a vector aligned with X")
    if values.dtype.kind not in "iu" or not np.unique(values).size:
        raise ValueError("participant_ids must contain integer participant IDs")
    return values.copy()


def _softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _feature_sha256(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def predict_float(params, x):
    """Return finite float64 classifier logits for affine or ReLU6 parameters."""
    values = _arrays(params)
    x = _features(x, values[0].shape[0])
    if len(values) == 2:
        return x @ values[0] + values[1]
    hidden = np.clip(x @ values[0] + values[1], 0.0, 6.0)
    return hidden @ values[2] + values[3]


def loss_gradient(params, x, y, exampleweights, l2):
    """Weighted mean softmax CE plus ``.5*l2*sum(W**2)`` and its gradient."""
    values = _arrays(params)
    x = _features(x, values[0].shape[0])
    logits = predict_float(values, x)
    y = _labels(y, x.shape[0], logits.shape[1])
    weights = np.asarray(exampleweights, dtype=np.float64)
    if weights.shape != (x.shape[0],) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("exampleweights must be finite non-negative and aligned with X")
    if not np.isfinite(l2) or l2 < 0 or not float(weights.sum()) > 0:
        raise ValueError("l2 must be non-negative and exampleweights must have positive sum")
    probabilities = _softmax(logits)
    row = np.arange(x.shape[0])
    maxima = np.max(logits, axis=1)
    log_normalizer = maxima + np.log(np.exp(logits - maxima[:, None]).sum(axis=1))
    data_loss = np.mean(weights * (log_normalizer - logits[row, y]))
    residual = probabilities
    residual[row, y] -= 1.0
    residual *= (weights / x.shape[0])[:, None]
    if len(values) == 2:
        gradient_w = x.T @ residual + float(l2) * values[0]
        gradient_b = residual.sum(axis=0)
        return float(data_loss + .5 * l2 * np.sum(values[0] ** 2)), [gradient_w, gradient_b]
    preactivation = x @ values[0] + values[1]
    hidden = np.clip(preactivation, 0.0, 6.0)
    gradient_w2 = hidden.T @ residual + float(l2) * values[2]
    gradient_b2 = residual.sum(axis=0)
    hidden_gradient = (residual @ values[2].T) * ((preactivation > 0.0) & (preactivation < 6.0))
    gradient_w1 = x.T @ hidden_gradient + float(l2) * values[0]
    gradient_b1 = hidden_gradient.sum(axis=0)
    objective = data_loss + .5 * l2 * (np.sum(values[0] ** 2) + np.sum(values[2] ** 2))
    return float(objective), [gradient_w1, gradient_b1, gradient_w2, gradient_b2]


def participant_class_weights(y, participant_ids):
    """Equalize participant mass and inverse global class frequency, mean-one."""
    candidate = np.asarray(y)
    if candidate.ndim != 1:
        raise ValueError("y must be a one-dimensional vector")
    y = _labels(candidate, candidate.shape[0])
    ids = _ids(participant_ids, y.shape[0])
    _, participant_inverse, participant_counts = np.unique(ids, return_inverse=True, return_counts=True)
    _, class_inverse, class_counts = np.unique(y, return_inverse=True, return_counts=True)
    raw = 1.0 / participant_counts[participant_inverse].astype(np.float64)
    raw *= 1.0 / class_counts[class_inverse].astype(np.float64)
    return raw / raw.mean()


def _parameters(architecture, rng):
    if architecture == "affine18to19":
        return [rng.normal(0.0, 1.0 / np.sqrt(18), (18, _CLASSES)), np.zeros(_CLASSES)]
    if architecture == "mlp18-32relu6-19":
        return [rng.normal(0.0, 1.0 / np.sqrt(18), (18, 32)), np.zeros(32),
                rng.normal(0.0, 1.0 / np.sqrt(32), (32, _CLASSES)), np.zeros(_CLASSES)]
    raise ValueError("architecture must be affine18to19 or mlp18-32relu6-19")


def initialize_training(x, y, participant_ids, architecture, seed):
    """Create a fresh deterministic state for one frozen architecture and seed."""
    if architecture not in _ARCHITECTURES:
        raise ValueError("architecture must be affine18to19 or mlp18-32relu6-19")
    x = _features(x, 18)
    y = _labels(y, x.shape[0], _CLASSES, strict_19=True)
    ids = _ids(participant_ids, x.shape[0])
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    params = _parameters(architecture, rng)
    return {
        "architecture": architecture, "params": params,
        "moments": [np.zeros_like(value) for value in params],
        "velocity": [np.zeros_like(value) for value in params],
        "rng_state": copy.deepcopy(rng.bit_generator.state), "step": 0,
        "weights": participant_class_weights(y, ids),
        "participant_ids": ids, "labels": y.copy(), "n_examples": int(x.shape[0]),
        "x_sha256": _feature_sha256(x),
    }


def _state(state, x, y, participant_ids):
    if not isinstance(state, dict) or state.get("architecture") not in _ARCHITECTURES:
        raise ValueError("invalid training state")
    params = _arrays(state.get("params"))
    expected = 2 if state["architecture"] == "affine18to19" else 4
    required_shapes = ([(18, _CLASSES), (_CLASSES,)] if expected == 2
                       else [(18, 32), (32,), (32, _CLASSES), (_CLASSES,)])
    if (len(params) != expected or [value.shape for value in params] != required_shapes
            or any(np.asarray(value).dtype != np.float64 for value in state["params"])):
        raise ValueError("state parameters do not match architecture")
    x = _features(x, 18)
    y = _labels(y, x.shape[0], _CLASSES, strict_19=True)
    ids = _ids(participant_ids, x.shape[0])
    if (state.get("n_examples") != x.shape[0] or not np.array_equal(state.get("labels"), y)
            or not np.array_equal(state.get("participant_ids"), ids)
            or state.get("x_sha256") != _feature_sha256(x)):
        raise ValueError("features, participant IDs, and labels must match initialized training data")
    weights = np.asarray(state.get("weights"), dtype=np.float64)
    moments, velocity = state.get("moments"), state.get("velocity")
    if (weights.shape != (x.shape[0],) or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.array_equal(weights, participant_class_weights(y, ids))
            or not isinstance(moments, list) or not isinstance(velocity, list)
            or len(moments) != len(params) or len(velocity) != len(params)
            or any(np.asarray(a).dtype != np.float64 or np.asarray(a).shape != p.shape or not np.isfinite(a).all() for a, p in zip(moments, params))
            or any(np.asarray(a).dtype != np.float64 or np.asarray(a).shape != p.shape or not np.isfinite(a).all() or np.any(a < 0) for a, p in zip(velocity, params))):
        raise ValueError("invalid training state arrays")
    step = state.get("step")
    if not isinstance(step, (int, np.integer)) or isinstance(step, (bool, np.bool_)) or not 0 <= step <= _MAX_STEPS:
        raise ValueError("state step is invalid")
    return params, x, y, ids, weights


def advance_training(state, x, y, participant_ids, updates):
    """Mutate and return ``state`` after at most 500 exact Adam updates."""
    if not isinstance(updates, (int, np.integer)) or isinstance(updates, (bool, np.bool_)) or not 0 <= updates <= 500:
        raise ValueError("updates must be an integer in [0, 500]")
    params, x, y, _, weights = _state(state, x, y, participant_ids)
    if state["step"] + int(updates) > _MAX_STEPS:
        raise ValueError("updates exceed the fixed 4000-step budget")
    rng = np.random.default_rng()
    try:
        rng.bit_generator.state = copy.deepcopy(state["rng_state"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("state rng_state is invalid") from error
    for _ in range(int(updates)):
        batch = rng.integers(x.shape[0], size=_BATCH_SIZE)
        _, gradients = loss_gradient([value for value in params], x[batch], y[batch], weights[batch], _L2)
        norm = float(np.sqrt(sum(np.sum(gradient ** 2) for gradient in gradients)))
        if norm > _CLIP_NORM:
            gradients = [gradient * (_CLIP_NORM / norm) for gradient in gradients]
        state["step"] += 1
        correction1 = 1.0 - _BETA1 ** state["step"]
        correction2 = 1.0 - _BETA2 ** state["step"]
        for index, gradient in enumerate(gradients):
            state["moments"][index] = _BETA1 * state["moments"][index] + (1.0 - _BETA1) * gradient
            state["velocity"][index] = _BETA2 * state["velocity"][index] + (1.0 - _BETA2) * gradient ** 2
            mean = state["moments"][index] / correction1
            variance = state["velocity"][index] / correction2
            state["params"][index] -= _LEARNING_RATE * mean / (np.sqrt(variance) + _EPSILON)
    state["rng_state"] = copy.deepcopy(rng.bit_generator.state)
    return state


__all__ = ["advance_training", "initialize_training", "loss_gradient", "participant_class_weights", "predict_float"]
