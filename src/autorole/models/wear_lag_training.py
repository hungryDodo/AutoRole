"""Sealed float64 training for the fixed source-free 25-code lag MLP."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np

from autorole.models.wear_training import loss_gradient, participant_class_weights, predict_float


_ARCHITECTURE = "mlp25-32relu6-19"
_CONFIG = {
    "learning_rate": .003, "beta1": .9, "beta2": .999, "epsilon": 1e-8,
    "clip_norm": 5., "l2": 1e-4, "max_steps": 4000, "batch_size": 32,
}
_SHAPES = ((25, 32), (32,), (32, 19), (19,))


def _features(q):
    values = np.asarray(q)
    if (values.dtype != np.int8 or values.ndim != 2 or values.shape[0] == 0
            or values.shape[1] != 25 or np.any(values == -128)):
        raise ValueError("q must be a nonempty [N,25] int8 code array without -128")
    return values


def _labels(y, n):
    values = np.asarray(y)
    if (values.shape != (n,) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values >= 19)):
        raise ValueError("labels must be aligned integers in [0,18]")
    return values.astype(np.int64, copy=False)


def _ids(ids, n):
    values = np.asarray(ids)
    if (values.shape != (n,) or values.dtype.kind not in "iu"
            or np.any(values > np.iinfo(np.int64).max)):
        raise ValueError("IDs must be aligned int64-safe integers")
    return values.astype(np.int64, copy=False)


def _sha(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256(array.dtype.str.encode() + repr(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _seal(state):
    metadata = {key: state[key] for key in (
        "architecture", "config", "seed", "step", "rng_state", "n_examples",
        "q_sha256", "labels_sha256", "ids_sha256", "weights_sha256")}
    digest = hashlib.sha256(json.dumps(
        metadata, sort_keys=True, separators=(",", ":")).encode())
    for group in ("params", "moments", "velocity"):
        for value in state[group]:
            digest.update(_sha(value).encode())
    for name in ("weights", "labels", "participant_ids"):
        digest.update(_sha(state[name]).encode())
    return digest.hexdigest()


def _parameters(rng):
    return [
        rng.normal(0., 1. / np.sqrt(25), _SHAPES[0]), np.zeros(_SHAPES[1]),
        rng.normal(0., 1. / np.sqrt(32), _SHAPES[2]), np.zeros(_SHAPES[3]),
    ]


def initialize_training(q, y, participant_ids, seed):
    """Bind int8 lag codes and create a deterministic PCG64 Adam checkpoint."""
    q = _features(q)
    y = _labels(y, len(q))
    ids = _ids(participant_ids, len(q))
    if (not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_))
            or int(seed) < 0):
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    params = _parameters(rng)
    weights = participant_class_weights(y, ids)
    state = {
        "architecture": _ARCHITECTURE, "config": dict(_CONFIG), "seed": int(seed),
        "step": 0, "rng_state": copy.deepcopy(rng.bit_generator.state), "n_examples": len(q),
        "q_sha256": _sha(q), "labels_sha256": _sha(y), "ids_sha256": _sha(ids),
        "weights_sha256": _sha(weights), "weights": weights, "labels": y.copy(),
        "participant_ids": ids.copy(), "params": params,
        "moments": [np.zeros_like(value) for value in params],
        "velocity": [np.zeros_like(value) for value in params],
    }
    state["state_sha256"] = _seal(state)
    return state


def _arrays(values):
    return (isinstance(values, list) and len(values) == len(_SHAPES)
            and all(isinstance(value, np.ndarray) and value.dtype == np.float64
                    and value.shape == shape and np.isfinite(value).all()
                    for value, shape in zip(values, _SHAPES)))


def _state(state, q, y, ids):
    required = {
        "architecture", "config", "seed", "step", "rng_state", "n_examples",
        "q_sha256", "labels_sha256", "ids_sha256", "weights_sha256", "weights", "labels",
        "participant_ids", "params", "moments", "velocity", "state_sha256",
    }
    if (not isinstance(state, dict) or state.get("architecture") != _ARCHITECTURE
            or set(state) != required):
        raise ValueError("checkpoint fields are incomplete or contain unsealed extras")
    if state.get("config") != _CONFIG:
        raise ValueError("training configuration differs")
    if (not all(_arrays(state.get(group)) for group in ("params", "moments", "velocity"))
            or any(np.any(value < 0) for value in state["velocity"])):
        raise ValueError("checkpoint arrays must be finite strict float64 fixed shapes")
    step = state.get("step")
    if (not isinstance(step, int) or isinstance(step, bool)
            or not 0 <= step <= _CONFIG["max_steps"]):
        raise ValueError("invalid optimizer step")
    try:
        if state.get("state_sha256") != _seal(state):
            raise ValueError("checkpoint state hash differs")
        rng = np.random.Generator(np.random.PCG64())
        rng.bit_generator.state = copy.deepcopy(state["rng_state"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid or modified checkpoint/RNG binding") from error
    q = _features(q)
    y = _labels(y, len(q))
    ids = _ids(ids, len(q))
    weights = state["weights"]
    if (state["n_examples"] != len(q) or state["q_sha256"] != _sha(q)
            or state["labels_sha256"] != _sha(y) or state["ids_sha256"] != _sha(ids)
            or not np.array_equal(state["labels"], y)
            or not np.array_equal(state["participant_ids"], ids)
            or not isinstance(weights, np.ndarray) or weights.dtype != np.float64
            or weights.shape != (len(q),) or not np.isfinite(weights).all() or np.any(weights < 0)
            or state["weights_sha256"] != _sha(weights)
            or not np.array_equal(weights, participant_class_weights(y, ids))):
        raise ValueError("input, labels, IDs or class/recording weights differ")
    return q, y, weights, rng


def advance_training(state, q, y, participant_ids, updates):
    """Mutate a valid sealed checkpoint by at most 500 fixed batch-32 updates."""
    if (not isinstance(updates, (int, np.integer)) or isinstance(updates, (bool, np.bool_))
            or not 0 <= updates <= 500):
        raise ValueError("updates must be an integer in [0,500]")
    q, y, weights, rng = _state(state, q, y, participant_ids)
    if state["step"] + updates > _CONFIG["max_steps"]:
        raise ValueError("fixed optimizer step bound exceeded")
    for _ in range(int(updates)):
        batch = rng.integers(len(q), size=_CONFIG["batch_size"])
        x = q[batch].astype(np.float64) / 127.0
        loss, gradients = loss_gradient(state["params"], x, y[batch], weights[batch], _CONFIG["l2"])
        if not np.isfinite(loss) or not _arrays(list(gradients)):
            raise ValueError("nonfinite objective or gradient")
        norm = float(np.sqrt(sum(np.sum(gradient ** 2) for gradient in gradients)))
        if not np.isfinite(norm):
            raise ValueError("nonfinite gradient norm")
        if norm > _CONFIG["clip_norm"]:
            gradients = [g * (_CONFIG["clip_norm"] / norm) for g in gradients]
        next_step = state["step"] + 1
        correction1 = 1. - _CONFIG["beta1"] ** next_step
        correction2 = 1. - _CONFIG["beta2"] ** next_step
        params, moments, velocity = [], [], []
        for parameter, moment, variance, gradient in zip(
                state["params"], state["moments"], state["velocity"], gradients):
            updated_moment = _CONFIG["beta1"] * moment + (1. - _CONFIG["beta1"]) * gradient
            updated_velocity = _CONFIG["beta2"] * variance + (1. - _CONFIG["beta2"]) * gradient ** 2
            updated_parameter = parameter - _CONFIG["learning_rate"] * (updated_moment / correction1) / (
                np.sqrt(updated_velocity / correction2) + _CONFIG["epsilon"])
            if (not all(np.isfinite(value).all() for value in
                        (updated_moment, updated_velocity, updated_parameter))
                    or np.any(updated_velocity < 0)):
                raise ValueError("nonfinite optimizer update")
            params.append(updated_parameter)
            moments.append(updated_moment)
            velocity.append(updated_velocity)
        state.update(params=params, moments=moments, velocity=velocity, step=next_step,
                     rng_state=copy.deepcopy(rng.bit_generator.state))
        state["state_sha256"] = _seal(state)
    return state


__all__ = ["initialize_training", "advance_training"]
