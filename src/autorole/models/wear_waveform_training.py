"""Deterministic, sealed float64 training of the fixed paid-window waveform CNN."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np

from autorole.models.wear_training import participant_class_weights
from autorole.models.wear_waveform_conv import PARAM_SHAPES, initialize_parameters, loss_gradient

_ARCHITECTURE = "waveform100x4-5s5c8-5s5c8-4s4c8-relu6-19"
_CONFIG = dict(learning_rate=.003, beta1=.9, beta2=.999, epsilon=1e-8,
               clip_norm=5., l2=1e-4, max_steps=4000, batch_size=32)


def _features(q):
    values = np.asarray(q)
    if (values.dtype != np.int8 or values.ndim != 3 or values.shape[0] == 0
            or values.shape[1:] != (100, 4) or np.any(values == -128)
            or np.any((values[..., 3] != 0) & (values[..., 3] != 127))
            or np.any(values[..., :3][values[..., 3] == 0] != 0)):
        raise ValueError("q must be nonempty [N,100,4] int8 XYZ/validity waveform views")
    return values


def _labels(y, n):
    values = np.asarray(y)
    if (values.shape != (n,) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values >= 19)):
        raise ValueError("labels must be aligned integers in [0,18]")
    return values.astype(np.int64, copy=False)


def _ids(ids, n):
    values = np.asarray(ids)
    if values.shape != (n,) or values.dtype.kind not in "iu":
        raise ValueError("IDs must be an aligned integer vector")
    if np.any(values > np.iinfo(np.int64).max):
        raise ValueError("IDs exceed int64")
    return values.astype(np.int64, copy=False)


def _sha(values):
    a = np.ascontiguousarray(values)
    h = hashlib.sha256(a.dtype.str.encode() + repr(a.shape).encode())
    h.update(a.view(np.uint8))
    return h.hexdigest()


def _seal(state):
    metadata = {key: state[key] for key in (
        "architecture", "config", "seed", "step", "rng_state", "n_examples",
        "q_sha256", "labels_sha256", "ids_sha256", "weights_sha256")}
    h = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    for group in ("params", "moments", "velocity"):
        for value in state[group]:
            h.update(_sha(value).encode())
    return h.hexdigest()


def initialize_training(q, y, participant_ids, seed):
    """Bind int8 inputs without creating a whole-population floating master copy.

    This instrument has the frozen source-free batch size32. Any later recipe
    change requires its own specification and fresh qualification.
    """
    q = _features(q)
    y = _labels(y, len(q))
    ids = _ids(participant_ids, len(q))
    if (not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_))
            or int(seed) < 0):
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    params = list(initialize_parameters(rng))
    weights = participant_class_weights(y, ids)
    state = dict(architecture=_ARCHITECTURE, config=dict(_CONFIG),
                 seed=int(seed), params=params, moments=[np.zeros_like(v) for v in params],
                 velocity=[np.zeros_like(v) for v in params], step=0,
                 rng_state=copy.deepcopy(rng.bit_generator.state), n_examples=len(q),
                 weights=weights, labels=y.copy(), participant_ids=ids.copy(),
                 q_sha256=_sha(q), labels_sha256=_sha(y), ids_sha256=_sha(ids),
                 weights_sha256=_sha(weights))
    state["state_sha256"] = _seal(state)
    return state


def _arrays(values):
    return (isinstance(values, list) and len(values) == 8
            and all(isinstance(v, np.ndarray) and v.dtype == np.float64
                    and v.shape == tuple(shape) and np.isfinite(v).all()
                    for v, shape in zip(values, PARAM_SHAPES)))


def _state(state, q, y, ids):
    if not isinstance(state, dict) or state.get("architecture") != _ARCHITECTURE:
        raise ValueError("invalid waveform training architecture")
    required = {"architecture", "config", "seed", "params", "moments", "velocity", "step",
                "rng_state", "n_examples", "weights", "labels", "participant_ids",
                "q_sha256", "labels_sha256", "ids_sha256", "weights_sha256", "state_sha256"}
    if set(state) != required:
        raise ValueError("checkpoint fields are incomplete or contain unsealed extras")
    cfg = state.get("config")
    if not isinstance(cfg, dict) or cfg != _CONFIG:
        raise ValueError("training configuration differs")
    if (not all(_arrays(state.get(k)) for k in ("params", "moments", "velocity"))
            or any(np.any(v < 0) for v in state["velocity"])):
        raise ValueError("checkpoint arrays must match all eight strict float64 shapes")
    step = state.get("step")
    if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= cfg["max_steps"]:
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
    weights = state.get("weights")
    if (state.get("n_examples") != len(q) or state.get("q_sha256") != _sha(q)
            or state.get("labels_sha256") != _sha(y) or state.get("ids_sha256") != _sha(ids)
            or not np.array_equal(state.get("labels"), y)
            or not np.array_equal(state.get("participant_ids"), ids)
            or not isinstance(weights, np.ndarray) or weights.dtype != np.float64
            or weights.shape != (len(q),) or not np.isfinite(weights).all()
            or np.any(weights < 0) or state.get("weights_sha256") != _sha(weights)
            or not np.array_equal(weights, participant_class_weights(y, ids))):
        raise ValueError("input, labels, IDs or class/recording weights differ")
    return q, y, weights, rng, cfg


def advance_training(state, q, y, participant_ids, updates):
    """Mutate a sealed checkpoint after at most500 Adam updates, sampling int8 rows."""
    if (not isinstance(updates, (int, np.integer)) or isinstance(updates, (bool, np.bool_))
            or not 0 <= updates <= 500):
        raise ValueError("updates must be an integer in [0,500]")
    q, y, weights, rng, cfg = _state(state, q, y, participant_ids)
    if state["step"] + updates > cfg["max_steps"]:
        raise ValueError("fixed optimizer step bound exceeded")
    for _ in range(int(updates)):
        batch = rng.integers(len(q), size=cfg["batch_size"])
        x = q[batch].astype(np.float64) / 127.0
        loss, gradients = loss_gradient(state["params"], x, y[batch], weights[batch], cfg["l2"])
        if not np.isfinite(loss) or not _arrays(list(gradients)):
            raise ValueError("nonfinite objective or gradient")
        norm = float(np.sqrt(sum(np.sum(g ** 2) for g in gradients)))
        if not np.isfinite(norm):
            raise ValueError("nonfinite gradient norm")
        if norm > cfg["clip_norm"]:
            gradients = [g * (cfg["clip_norm"] / norm) for g in gradients]
        step = state["step"] + 1
        c1, c2 = 1.0 - cfg["beta1"] ** step, 1.0 - cfg["beta2"] ** step
        params, moments, velocity = [], [], []
        for p, m, v, g in zip(state["params"], state["moments"], state["velocity"], gradients):
            mm = cfg["beta1"] * m + (1.0 - cfg["beta1"]) * g
            vv = cfg["beta2"] * v + (1.0 - cfg["beta2"]) * g ** 2
            pp = p - cfg["learning_rate"] * (mm / c1) / (np.sqrt(vv / c2) + cfg["epsilon"])
            if not all(np.isfinite(a).all() for a in (mm, vv, pp)) or np.any(vv < 0):
                raise ValueError("nonfinite optimizer update")
            params.append(pp); moments.append(mm); velocity.append(vv)
        state.update(params=params, moments=moments, velocity=velocity, step=step,
                     rng_state=copy.deepcopy(rng.bit_generator.state))
        state["state_sha256"] = _seal(state)
    return state


__all__ = ["initialize_training", "advance_training"]
