"""Source-agnostic deployment-matched trainers for the prospective gas pilot.

This module has no row parser, split construction, or file I/O.  Callers own
the trial/readout/module weighting and pass already-quantized 32-code inputs.
Weights multiply a row-count mean; use mean-one weights for the frozen objective.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from .int8_linear import accumulate, dequantize_logits, quantize_head
from .int8_mlp import accumulate_mlp, dequantize_mlp_logits, quantize_mlp


DIMENSION = 32
HIDDEN = 32
CLASSES = 10
INPUT_SCALE = 1.0 / 127.0
HIDDEN_SCALE = 6.0 / 127.0


def _kind(kind):
    if kind not in ("cheap", "full"):
        raise ValueError("kind must be 'cheap' or 'full'")
    return kind


def _params(kind, params):
    kind = _kind(kind)
    if not isinstance(params, (tuple, list)) or len(params) != (2 if kind == "cheap" else 4):
        raise ValueError("parameter tuple does not match model kind")
    try:
        values = [np.asarray(value, dtype=np.float64) for value in params]
    except (TypeError, ValueError) as exc:
        raise ValueError("parameters must be finite float arrays") from exc
    expected = ([(DIMENSION, CLASSES), (CLASSES,)] if kind == "cheap" else
                [(DIMENSION, HIDDEN), (HIDDEN,), (HIDDEN, CLASSES), (CLASSES,)])
    if [value.shape for value in values] != expected or not all(np.isfinite(value).all() for value in values):
        raise ValueError("parameters have wrong shape or non-finite values")
    return values


def _inputs(q):
    q = np.asarray(q)
    if q.dtype != np.int8 or q.ndim != 2 or q.shape[1] != DIMENSION or np.any(q == -128):
        raise ValueError("q must be [N,32] int8 without -128")
    if q.shape[0] == 0:
        raise ValueError("q must have at least one row")
    return q


def _labels(y, rows):
    y = np.asarray(y)
    if y.ndim != 1 or y.shape != (rows,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y must be aligned integer labels")
    if np.any(y < 0) or np.any(y >= CLASSES):
        raise ValueError("labels must be in [0,9]")
    return y.astype(np.int64, copy=False)


def _weights(weights, rows):
    try:
        weights = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be finite non-negative") from exc
    if weights.shape != (rows,) or not np.isfinite(weights).all() or np.any(weights < 0) or not float(weights.sum()) > 0:
        raise ValueError("weights must be finite non-negative with positive mass")
    return weights


def _scalar(value, name, lower, upper):
    value = np.asarray(value)
    if value.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(result) or not lower <= result <= upper:
        raise ValueError(f"{name} is outside declared bounds")
    return result


def _softmax_loss(logits, y, weights):
    maxima = logits.max(axis=1, keepdims=True)
    shifted = logits - maxima
    exp = np.exp(shifted)
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    ce = np.log(exp.sum(axis=1)) - shifted[np.arange(len(y)), y]
    residual = probabilities
    residual[np.arange(len(y)), y] -= 1.0
    residual *= (weights / len(y))[:, None]
    return float(np.mean(weights * ce)), residual


def initialize(kind, seed):
    """Create deterministic float64 parameters and PCG64 post-draw state."""
    kind = _kind(kind)
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    if kind == "cheap":
        params = [rng.normal(0.0, 1.0 / math.sqrt(DIMENSION), (DIMENSION, CLASSES)),
                  np.zeros(CLASSES, dtype=np.float64)]
    else:
        scale = math.sqrt(2.0 / DIMENSION)
        params = [rng.normal(0.0, scale, (DIMENSION, HIDDEN)), np.zeros(HIDDEN, dtype=np.float64),
                  rng.normal(0.0, scale, (HIDDEN, CLASSES)), np.zeros(CLASSES, dtype=np.float64)]
    return {"kind": kind, "params": params, "rng_state": deepcopy(rng.bit_generator.state),
            "metadata": checkpoint_metadata(kind, params, rng.bit_generator.state)}


def checkpoint_metadata(kind, params, rng_state):
    """Return serializable checkpoint metadata without writing any files."""
    values = _params(kind, params)
    if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
        raise ValueError("rng_state must be a PCG64 state dictionary")
    return {"kind": _kind(kind), "parameter_shapes": [list(value.shape) for value in values],
            "optimizer": "SGD", "learning_rate": 0.01, "batch_size": 256,
            "rng_state": deepcopy(rng_state)}


def export(kind, params):
    """Export through the existing generic integer quantizers."""
    values = _params(kind, params)
    if kind == "cheap":
        return quantize_head(np.vstack((values[0], values[1])), n_classes=CLASSES)
    return quantize_mlp(values)


def deployment_forward(kind, params, q):
    """Return exact dequantized logits from the deployment integer graph."""
    q = _inputs(q)
    model = export(kind, params)
    logits = (dequantize_logits(model, accumulate(model, q)) if kind == "cheap" else
              dequantize_mlp_logits(model, accumulate_mlp(model, q)))
    if not np.isfinite(logits).all():
        raise ValueError("integer deployment logits are not finite")
    return logits


def float_shadow(kind, params, q):
    """Model-quantization shadow retaining quantized inputs, not frontend loss."""
    q = _inputs(q)
    return float_feature_shadow(kind, params, q.astype(np.float64) * INPUT_SCALE)


def float_feature_shadow(kind, params, features):
    """Continuous clipped-input shadow for input-rounding plus model fidelity."""
    values = _params(kind, params)
    x = np.asarray(features, dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != DIMENSION or x.shape[0] == 0
            or not np.isfinite(x).all() or np.any(np.abs(x) > 1)):
        raise ValueError("continuous features must be finite clipped [N,32] in [-1,1]")
    if kind == "cheap":
        return x @ values[0] + values[1]
    return np.minimum(6.0, np.maximum(0.0, x @ values[0] + values[1])) @ values[2] + values[3]


def loss_gradient(kind, params, q, y, weights, l2=1e-4):
    """Exact integer-forward weighted CE with frozen-error STE gradients."""
    values, q = _params(kind, params), _inputs(q)
    y, weights = _labels(y, len(q)), _weights(weights, len(q))
    l2 = _scalar(l2, "l2", 0.0, 1.0)
    model = export(kind, values)
    if kind == "cheap":
        logits = dequantize_logits(model, accumulate(model, q))
        data, residual = _softmax_loss(logits, y, weights)
        gradients = [(q.astype(np.float64) * INPUT_SCALE).T @ residual + l2 * values[0], residual.sum(axis=0)]
        return data + .5 * l2 * float(np.sum(values[0] ** 2)), gradients

    accumulator, hidden_codes = accumulate_mlp(model, q, hidden_codes=True)
    logits = dequantize_mlp_logits(model, accumulator)
    data, residual = _softmax_loss(logits, y, weights)
    first = q.astype(np.int64) @ model["W1"].astype(np.int64) + model["b1"].astype(np.int64)
    first_pre = first.astype(np.float64) * (model["w1_scale"] / 127.0)
    hidden = hidden_codes.astype(np.float64) * HIDDEN_SCALE
    effective_w2 = model["W2"].astype(np.float64) * (model["output_scale"] / HIDDEN_SCALE)
    hidden_gradient = (residual @ effective_w2.T) * ((first_pre > 0.0) & (first_pre < 6.0))
    gradients = [(q.astype(np.float64) * INPUT_SCALE).T @ hidden_gradient + l2 * values[0],
                 hidden_gradient.sum(axis=0), hidden.T @ residual + l2 * values[2], residual.sum(axis=0)]
    objective = data + .5 * l2 * float(np.sum(values[0] ** 2) + np.sum(values[2] ** 2))
    return objective, gradients


def one_epoch(state, q, y, weights, l2=1e-4, learning_rate=0.01, batch_size=256):
    """Run one deterministic shuffled SGD epoch and return a safe checkpoint."""
    if not isinstance(state, dict) or set(("kind", "params", "rng_state")) - set(state):
        raise ValueError("state must contain kind, params, and rng_state")
    kind, params = _kind(state["kind"]), _params(state["kind"], state["params"])
    q = _inputs(q); y = _labels(y, len(q)); weights = _weights(weights, len(q))
    l2 = _scalar(l2, "l2", 0.0, 1.0)
    learning_rate = _scalar(learning_rate, "learning_rate", np.finfo(np.float64).tiny, 1.0)
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, (bool, np.bool_)) or not 1 <= batch_size <= 256:
        raise ValueError("batch_size must be an integer in [1,256]")
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = deepcopy(state["rng_state"])
    order = rng.permutation(len(q))
    for start in range(0, len(q), int(batch_size)):
        batch = order[start:start + int(batch_size)]
        _, gradients = loss_gradient(kind, params, q[batch], y[batch], weights[batch], l2)
        params = [value - learning_rate * gradient for value, gradient in zip(params, gradients)]
    next_state = {"kind": kind, "params": params, "rng_state": deepcopy(rng.bit_generator.state)}
    next_state["metadata"] = checkpoint_metadata(kind, params, rng.bit_generator.state)
    next_state["metadata"].update(learning_rate=learning_rate, batch_size=int(batch_size), l2=l2)
    return next_state


__all__ = ["CLASSES", "DIMENSION", "HIDDEN", "checkpoint_metadata", "deployment_forward", "export",
           "float_shadow", "float_feature_shadow", "initialize", "loss_gradient", "one_epoch"]
