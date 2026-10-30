"""Deterministic float64 trainer for the fixed 34-feature temporal WEAR head."""
from __future__ import annotations

import copy
import hashlib

import numpy as np

from autorole.models.wear_training import (
    loss_gradient,
    participant_class_weights,
    predict_float,
)


_ARCHITECTURE = "mlp34-32relu6-19"
_CLASSES = 19
_DIMENSION = 34
_HIDDEN = 32
_BATCH_SIZE = 512
_MAX_STEPS = 4000
_L2 = 1e-4
_LEARNING_RATE = 0.003
_BETA1 = 0.9
_BETA2 = 0.999
_EPSILON = 1e-8
_CLIP_NORM = 5.0
_SHAPES = [(_DIMENSION, _HIDDEN), (_HIDDEN,), (_HIDDEN, _CLASSES), (_CLASSES,)]


def _features(x):
    values = np.asarray(x)
    if (values.dtype != np.float64 or values.ndim != 2 or values.shape[0] == 0
            or values.shape[1] != _DIMENSION or not np.isfinite(values).all()):
        raise ValueError("X must be a nonempty finite float64 array with 34 features")
    return values


def _labels(y, n_rows):
    values = np.asarray(y)
    if (values.ndim != 1 or values.shape[0] != n_rows
            or not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0) or np.any(values >= _CLASSES)):
        raise ValueError("y must be an aligned integer vector with labels in [0, 18]")
    return values.astype(np.int64, copy=False)


def _ids(participant_ids, n_rows):
    values = np.asarray(participant_ids)
    if values.ndim != 1 or values.shape[0] != n_rows or values.dtype.kind not in "iu":
        raise ValueError("participant_ids must be an aligned integer vector")
    return values.copy()


def _feature_sha256(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def _parameters(rng):
    return [
        rng.normal(0.0, 1.0 / np.sqrt(_DIMENSION), (_DIMENSION, _HIDDEN)),
        np.zeros(_HIDDEN),
        rng.normal(0.0, 1.0 / np.sqrt(_HIDDEN), (_HIDDEN, _CLASSES)),
        np.zeros(_CLASSES),
    ]


def initialize_training(x, y, participant_ids, seed):
    """Create a deterministic fixed ``34 -> 32 ReLU6 -> 19`` training state."""
    x = _features(x)
    y = _labels(y, x.shape[0])
    ids = _ids(participant_ids, x.shape[0])
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    params = _parameters(rng)
    return {
        "architecture": _ARCHITECTURE,
        "params": params,
        "moments": [np.zeros_like(value) for value in params],
        "velocity": [np.zeros_like(value) for value in params],
        "rng_state": copy.deepcopy(rng.bit_generator.state),
        "step": 0,
        "weights": participant_class_weights(y, ids),
        "participant_ids": ids,
        "labels": y.copy(),
        "n_examples": int(x.shape[0]),
        "x_sha256": _feature_sha256(x),
    }


def _finite_float64_arrays(values, shapes):
    return (isinstance(values, list) and len(values) == len(shapes)
            and all(isinstance(value, np.ndarray) and value.dtype == np.float64
                    and value.shape == shape and np.isfinite(value).all()
                    for value, shape in zip(values, shapes)))


def _state(state, x, y, participant_ids):
    if not isinstance(state, dict) or state.get("architecture") != _ARCHITECTURE:
        raise ValueError("invalid fixed34 training state")
    params = state.get("params")
    if not _finite_float64_arrays(params, _SHAPES):
        raise ValueError("state parameters do not match fixed34 architecture")
    x = _features(x)
    y = _labels(y, x.shape[0])
    ids = _ids(participant_ids, x.shape[0])
    if (state.get("n_examples") != x.shape[0]
            or not np.array_equal(state.get("labels"), y)
            or not np.array_equal(state.get("participant_ids"), ids)
            or state.get("x_sha256") != _feature_sha256(x)):
        raise ValueError("features, participant IDs, and labels must match initialized training data")
    weights = state.get("weights")
    moments = state.get("moments")
    velocity = state.get("velocity")
    if (not isinstance(weights, np.ndarray) or weights.dtype != np.float64
            or weights.shape != (x.shape[0],) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.array_equal(weights, participant_class_weights(y, ids))
            or not _finite_float64_arrays(moments, _SHAPES)
            or not _finite_float64_arrays(velocity, _SHAPES)
            or any(np.any(value < 0) for value in velocity)):
        raise ValueError("invalid fixed34 training state arrays")
    step = state.get("step")
    if (not isinstance(step, (int, np.integer)) or isinstance(step, (bool, np.bool_))
            or not 0 <= step <= _MAX_STEPS):
        raise ValueError("state step is invalid")
    rng = np.random.default_rng()
    try:
        rng.bit_generator.state = copy.deepcopy(state["rng_state"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("state rng_state is invalid") from error
    return params, x, y, weights, rng


def advance_training(state, x, y, participant_ids, updates):
    """Mutate and return ``state`` after up to 500 exact Adam updates."""
    if (not isinstance(updates, (int, np.integer)) or isinstance(updates, (bool, np.bool_))
            or not 0 <= updates <= 500):
        raise ValueError("updates must be an integer in [0, 500]")
    params, x, y, weights, rng = _state(state, x, y, participant_ids)
    if state["step"] + int(updates) > _MAX_STEPS:
        raise ValueError("updates exceed the fixed 4000-step budget")
    for _ in range(int(updates)):
        batch = rng.integers(x.shape[0], size=_BATCH_SIZE)
        loss, gradients = loss_gradient(params, x[batch], y[batch], weights[batch], _L2)
        if not np.isfinite(loss) or any(not np.isfinite(gradient).all() for gradient in gradients):
            raise ValueError("non-finite training loss or gradient")
        norm = float(np.sqrt(sum(np.sum(gradient ** 2) for gradient in gradients)))
        if not np.isfinite(norm):
            raise ValueError("non-finite training gradient norm")
        if norm > _CLIP_NORM:
            gradients = [gradient * (_CLIP_NORM / norm) for gradient in gradients]
        next_step = state["step"] + 1
        correction1 = 1.0 - _BETA1 ** next_step
        correction2 = 1.0 - _BETA2 ** next_step
        new_moments = []
        new_velocity = []
        new_params = []
        for moment, velocity, parameter, gradient in zip(
                state["moments"], state["velocity"], params, gradients):
            updated_moment = _BETA1 * moment + (1.0 - _BETA1) * gradient
            updated_velocity = _BETA2 * velocity + (1.0 - _BETA2) * gradient ** 2
            updated_parameter = parameter - _LEARNING_RATE * (
                updated_moment / correction1) / (np.sqrt(updated_velocity / correction2) + _EPSILON)
            if (not np.isfinite(updated_moment).all() or not np.isfinite(updated_velocity).all()
                    or not np.isfinite(updated_parameter).all() or np.any(updated_velocity < 0)):
                raise ValueError("non-finite training update")
            new_moments.append(updated_moment)
            new_velocity.append(updated_velocity)
            new_params.append(updated_parameter)
        state["moments"] = new_moments
        state["velocity"] = new_velocity
        state["params"] = new_params
        state["step"] = next_step
        state["rng_state"] = copy.deepcopy(rng.bit_generator.state)
        params = new_params
    return state


__all__ = ["advance_training", "initialize_training", "loss_gradient", "participant_class_weights", "predict_float"]
