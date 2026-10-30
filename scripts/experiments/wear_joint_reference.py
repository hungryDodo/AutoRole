"""Independent NumPy reference for the frozen WEAR joint-loss optimizer.

This module deliberately has no ``autorole`` imports: it is the source-free
replay counterpart of the production optimizer, not a wrapper around it.
"""
from __future__ import annotations

import copy

import numpy as np


_D, _H, _C = 18, 32, 19
_Q30 = 1 << 30
_I32 = np.iinfo(np.int32)
_INPUT_SCALE = 1.0 / 127.0
_HIDDEN_SCALE = 6.0 / 127.0
_L2, _LR, _BETA1, _BETA2, _EPS = 1e-4, .003, .9, .999, 1e-8


def _params(params):
    if not isinstance(params, (list, tuple)) or len(params) != 4:
        raise ValueError("params must be four arrays")
    result = [np.asarray(value, dtype=np.float64) for value in params]
    if ([value.shape for value in result] != [(_D, _H), (_H,), (_H, _C), (_C,)]
            or not all(np.isfinite(value).all() for value in result)):
        raise ValueError("params must be finite 18-32-19 float64 arrays")
    return result


def _q(q, *, groups=False):
    value = np.asarray(q)
    shape = (None, 4, _D) if groups else (None, _D)
    if (value.dtype != np.int8 or value.ndim != len(shape) or value.shape[-1] != _D
            or (groups and value.shape[1] != 4) or np.any(value == -128)):
        suffix = "[B, 4, 18]" if groups else "[N, 18]"
        raise ValueError(f"q must be {suffix} int8 without -128")
    return value


def _labels(y, n):
    value = np.asarray(y)
    if (value.ndim != 1 or value.shape != (n,) or not np.issubdtype(value.dtype, np.integer)
            or np.any(value < 0) or np.any(value >= _C)):
        raise ValueError("y must be aligned labels in [0, 18]")
    return value.astype(np.int64, copy=False)


def _objective(objective):
    if objective not in {"INDEPENDENT", "JOINT"}:
        raise ValueError("objective must be INDEPENDENT or JOINT")
    return objective


def weights(y, ids):
    """Inverse recording-group count times inverse global class count, mean one."""
    label = np.asarray(y)
    participant = np.asarray(ids)
    if (label.ndim != 1 or participant.ndim != 1 or label.shape != participant.shape
            or not np.issubdtype(label.dtype, np.integer) or not np.issubdtype(participant.dtype, np.integer)
            or not label.size):
        raise ValueError("y and ids must be nonempty aligned integer vectors")
    _, inverse_id, count_id = np.unique(participant, return_inverse=True, return_counts=True)
    _, inverse_class, count_class = np.unique(label, return_inverse=True, return_counts=True)
    raw = 1.0 / count_id[inverse_id].astype(np.float64)
    raw *= 1.0 / count_class[inverse_class].astype(np.float64)
    return raw / raw.mean()


def initialize(seed):
    """Build a post-initializer PCG64 state and the four frozen parameter arrays."""
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    params = [rng.normal(0.0, 1.0 / np.sqrt(_D), (_D, _H)), np.zeros(_H),
              rng.normal(0.0, 1.0 / np.sqrt(_H), (_H, _C)), np.zeros(_C)]
    return {"params": params, "m": [np.zeros_like(value) for value in params],
            "v": [np.zeros_like(value) for value in params], "step": 0,
            "rng_state": copy.deepcopy(rng.bit_generator.state)}


def _quantize(params):
    w1, b1, w2, b2 = _params(params)
    maximum1 = float(np.abs(w1).max())
    w1_scale = maximum1 / 127.0 if maximum1 else 1.0 / 127.0
    product1 = w1_scale / 127.0
    q_w1 = np.clip(np.rint(w1 / w1_scale), -127, 127).astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q_b1_float = b1 / product1
    if (not np.isfinite(q_b1_float).all() or np.any(q_b1_float < _I32.min)
            or np.any(q_b1_float > _I32.max)):
        raise ValueError("bias cannot be represented as int32")
    q_b1 = np.rint(q_b1_float)
    if np.any(q_b1 < _I32.min) or np.any(q_b1 > _I32.max):
        raise ValueError("bias cannot be represented as int32")
    multiplier = int(np.rint(w1_scale / 6.0 * _Q30))
    if not 0 < multiplier <= _I32.max:
        raise ValueError("layer-1 Q30 multiplier must be positive int32")

    maximum2 = float(np.abs(6.0 * w2).max())
    head_scale = maximum2 / 127.0 if maximum2 else 1.0 / 127.0
    # This is exactly quantize_head(vstack((6 * W2, b2))).  Retaining the
    # scaled form also preserves its defined all-zero-W2 fallback scale.
    output_scale = _INPUT_SCALE * head_scale
    q_w2 = np.clip(np.rint((6.0 * w2) / head_scale), -127, 127).astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q_b2_float = b2 / output_scale
    if (not np.isfinite(q_b2_float).all() or np.any(q_b2_float < _I32.min)
            or np.any(q_b2_float > _I32.max)):
        raise ValueError("bias cannot be represented as int32")
    q_b2 = np.rint(q_b2_float)
    if np.any(q_b2 < _I32.min) or np.any(q_b2 > _I32.max):
        raise ValueError("bias cannot be represented as int32")
    if (np.any(np.abs(q_b1.astype(np.int64)) + 127 * np.abs(q_w1.astype(np.int64)).sum(0) > _I32.max)
            or np.any(np.abs(q_b2.astype(np.int64)) + 127 * np.abs(q_w2.astype(np.int64)).sum(0) > _I32.max)):
        raise ValueError("int32 accumulator bound exceeded")
    return {"W1": q_w1, "b1": q_b1.astype(np.int32), "W2": q_w2,
            "b2": q_b2.astype(np.int32), "w1_scale": w1_scale,
            "output_scale": output_scale, "hidden_multiplier_q30": multiplier}


def quantized(params, qflat):
    """Exact int32 accumulator and ReLU6 codes, plus the seven export fields."""
    qflat, model = _q(qflat), _quantize(params)
    first = qflat.astype(np.int64) @ model["W1"].astype(np.int64) + model["b1"].astype(np.int64)
    hidden = np.clip((np.maximum(first, 0) * np.int64(model["hidden_multiplier_q30"]) + (1 << 29)) >> 30,
                     0, 127).astype(np.int8)
    output = hidden.astype(np.int64) @ model["W2"].astype(np.int64) + model["b2"].astype(np.int64)
    if np.any(output < _I32.min) or np.any(output > _I32.max):
        raise ValueError("int32 accumulator bound exceeded")
    return output.astype(np.int32), hidden, model


def scalar_forward(model, qflat):
    """Independent scalar-Python-integer oracle for the frozen integer graph."""
    qflat = _q(qflat)
    required = {"W1", "b1", "W2", "b2", "w1_scale", "output_scale", "hidden_multiplier_q30"}
    if not isinstance(model, dict) or not required <= model.keys():
        raise ValueError("model must contain the seven quantized fields")
    w1, b1 = np.asarray(model["W1"]), np.asarray(model["b1"])
    w2, b2 = np.asarray(model["W2"]), np.asarray(model["b2"])
    multiplier = model["hidden_multiplier_q30"]
    if (w1.shape != (_D, _H) or w1.dtype != np.int8 or b1.shape != (_H,) or b1.dtype != np.int32
            or w2.shape != (_H, _C) or w2.dtype != np.int8 or b2.shape != (_C,) or b2.dtype != np.int32
            or np.any(w1 == -128) or np.any(w2 == -128)
            or not isinstance(multiplier, (int, np.integer)) or isinstance(multiplier, (bool, np.bool_))
            or not 0 < int(multiplier) <= _I32.max
            or not np.isfinite(model["w1_scale"]) or model["w1_scale"] <= 0
            or not np.isfinite(model["output_scale"]) or model["output_scale"] <= 0):
        raise ValueError("invalid quantized model")
    if int(multiplier) != int(np.rint(float(model["w1_scale"]) / 6.0 * _Q30)):
        raise ValueError("layer-1 Q30 multiplier disagrees with scale")
    output = np.empty((qflat.shape[0], _C), dtype=np.int32)
    hidden = np.empty((qflat.shape[0], _H), dtype=np.int8)
    for row_index, row in enumerate(qflat):
        codes = []
        for hidden_index in range(_H):
            accumulator = int(b1[hidden_index])
            for feature_index in range(_D):
                accumulator += int(row[feature_index]) * int(w1[feature_index, hidden_index])
            code = max(0, accumulator) * int(multiplier)
            code = min(127, (code + (1 << 29)) >> 30)
            codes.append(code)
            hidden[row_index, hidden_index] = code
        for class_index in range(_C):
            accumulator = int(b2[class_index])
            for hidden_index in range(_H):
                accumulator += codes[hidden_index] * int(w2[hidden_index, class_index])
            if accumulator < _I32.min or accumulator > _I32.max:
                raise ValueError("int32 accumulator bound exceeded")
            output[row_index, class_index] = accumulator
    return output, hidden


def rawFP(params, qflat):
    """Unmodified float64 shadow model on integer frontend codes."""
    w1, b1, w2, b2 = _params(params)
    qflat = _q(qflat)
    features = qflat.astype(np.float64) * _INPUT_SCALE
    return np.clip(features @ w1 + b1, 0.0, 6.0) @ w2 + b2


def _softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def grouped_gradient(params, q, y, w, objective, l2=_L2):
    """Integer-forward CE and frozen-error STE gradient for one group batch."""
    params, q, objective = _params(params), _q(q, groups=True), _objective(objective)
    batch, label = q.shape[0], _labels(y, q.shape[0])
    weight = np.asarray(w, dtype=np.float64)
    if weight.shape != (batch,) or not np.isfinite(weight).all() or np.any(weight < 0) or not weight.sum() > 0:
        raise ValueError("w must be finite nonnegative aligned weights with positive sum")
    if not np.isscalar(l2) or not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be a finite nonnegative scalar")
    flat = q.reshape(-1, _D)
    accumulator, hidden_codes, model = quantized(params, flat)
    logits = accumulator.astype(np.float64).reshape(batch, 4, _C) * model["output_scale"]
    rows = np.arange(batch)
    if objective == "INDEPENDENT":
        probability = _softmax(logits)
        shifted = logits - logits.max(axis=2, keepdims=True)
        ce = np.log(np.exp(shifted).sum(axis=2)) - shifted[rows, :, label]
        data_loss = np.mean(weight * ce.mean(axis=1))
        residual = probability
        residual[rows, :, label] -= 1.0
        residual *= (weight / (batch * 4.0))[:, None, None]
    else:
        pooled = logits.mean(axis=1)
        probability = _softmax(pooled)
        shifted = pooled - pooled.max(axis=1, keepdims=True)
        ce = np.log(np.exp(shifted).sum(axis=1)) - shifted[rows, label]
        data_loss = np.mean(weight * ce)
        residual = np.repeat((probability - np.eye(_C)[label])[:, None, :], 4, axis=1)
        residual *= (weight / (batch * 4.0))[:, None, None]
    residual = residual.reshape(-1, _C)
    first = flat.astype(np.int64) @ model["W1"].astype(np.int64) + model["b1"].astype(np.int64)
    first_pre = first.astype(np.float64) * (model["w1_scale"] / 127.0)
    hidden = hidden_codes.astype(np.float64) * _HIDDEN_SCALE
    w2_effective = model["W2"].astype(np.float64) * (model["output_scale"] / _HIDDEN_SCALE)
    grad_w2 = hidden.T @ residual + l2 * params[2]
    grad_b2 = residual.sum(0)
    back = (residual @ w2_effective.T) * ((first_pre > 0.0) & (first_pre < 6.0))
    grad_w1 = (flat.astype(np.float64) * _INPUT_SCALE).T @ back + l2 * params[0]
    grad_b1 = back.sum(0)
    loss = data_loss + .5 * l2 * (np.sum(params[0] ** 2) + np.sum(params[2] ** 2))
    return float(loss), [grad_w1, grad_b1, grad_w2, grad_b2]


def advance(state, q, y, w, tape, objective):
    """Mutate ``state`` through every explicit [updates,128] tape row."""
    if not isinstance(state, dict) or set(("params", "m", "v", "step", "rng_state")) - set(state):
        raise ValueError("invalid optimizer state")
    params = _params(state["params"])
    moments, velocity = state["m"], state["v"]
    if (not isinstance(moments, list) or not isinstance(velocity, list) or len(moments) != 4 or len(velocity) != 4
            or any(np.asarray(x).shape != p.shape or np.asarray(x).dtype != np.float64
                   for x, p in zip(moments + velocity, params + params))):
        raise ValueError("invalid Adam moments")
    q, label, objective = _q(q, groups=True), _labels(y, q.shape[0]), _objective(objective)
    weight = np.asarray(w, dtype=np.float64)
    if weight.shape != (q.shape[0],) or not np.isfinite(weight).all() or np.any(weight < 0) or not weight.sum() > 0:
        raise ValueError("w must be valid group weights")
    tape = np.asarray(tape)
    if (tape.ndim != 2 or tape.shape[1] != 128 or not np.issubdtype(tape.dtype, np.integer)
            or np.any(tape < 0) or np.any(tape >= q.shape[0])):
        raise ValueError("tape must be [updates,128] valid group indices")
    if not isinstance(state["step"], (int, np.integer)) or isinstance(state["step"], (bool, np.bool_)) or state["step"] < 0 or state["step"] + len(tape) > 4000:
        raise ValueError("invalid fixed optimizer step budget")
    try:
        tape_rng = np.random.Generator(np.random.PCG64())
        tape_rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        if state["step"]:
            tape_rng.integers(q.shape[0], size=(int(state["step"]), 128))
        expected_tape = tape_rng.integers(q.shape[0], size=tape.shape)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("state rng_state is invalid") from error
    if not np.array_equal(tape, expected_tape):
        raise ValueError("tape disagrees with post-initializer PCG64 sampling")
    last_loss = float("nan")
    for indices in tape:
        last_loss, gradients = grouped_gradient(params, q[indices], label[indices], weight[indices], objective)
        norm = float(np.sqrt(sum(np.sum(gradient ** 2) for gradient in gradients)))
        if norm > 5.0:
            gradients = [gradient * (5.0 / norm) for gradient in gradients]
        state["step"] += 1
        fix1, fix2 = 1.0 - _BETA1 ** state["step"], 1.0 - _BETA2 ** state["step"]
        for index, gradient in enumerate(gradients):
            state["m"][index] = _BETA1 * state["m"][index] + (1.0 - _BETA1) * gradient
            state["v"][index] = _BETA2 * state["v"][index] + (1.0 - _BETA2) * gradient ** 2
            params[index] -= _LR * (state["m"][index] / fix1) / (np.sqrt(state["v"][index] / fix2) + _EPS)
    calls = {"updates": int(len(tape)), "group_samples": int(tape.size),
             "local_encoder_rows": int(tape.size * 4), "quantizer_calls": int(len(tape)),
             "integer_forwards": int(len(tape)), "softmax_groups": int(tape.size),
             "gradient_calls": int(len(tape))}
    return state, {"operation_calls": calls, "lastloss": last_loss,
                   "sampler_state_after": copy.deepcopy(tape_rng.bit_generator.state)}


floatshadow = rawFP
__all__ = ["advance", "floatshadow", "grouped_gradient", "initialize", "quantized", "rawFP",
           "scalar_forward", "weights"]
