"""Exact INT8-forward loss with a declared, local float surrogate gradient.

This is a host-side training instrument.  It deliberately reuses the production
quantizer and integer kernel; it is neither an integer optimizer nor on-device
training.
"""
from __future__ import annotations

import numpy as np

from .int8_mlp import accumulate_mlp, dequantize_mlp_logits, quantize_mlp


_DIMENSION = 18
_HIDDEN = 32
_CLASSES = 19
_INPUT_SCALE = 1.0 / 127.0
_HIDDEN_SCALE = 6.0 / 127.0


def _params(params):
    """Validate the fixed float64 MLP architecture without repairing inputs."""
    if not isinstance(params, (tuple, list)) or len(params) != 4:
        raise ValueError("params must be (W1, b1, W2, b2)")
    try:
        values = [np.asarray(value, dtype=np.float64) for value in params]
    except (TypeError, ValueError) as error:
        raise ValueError("params must be finite float arrays") from error
    expected = [(_DIMENSION, _HIDDEN), (_HIDDEN,), (_HIDDEN, _CLASSES), (_CLASSES,)]
    if ([value.shape for value in values] != expected
            or not all(np.isfinite(value).all() for value in values)):
        raise ValueError("params must be finite fixed 18-32-19 MLP arrays")
    return values


def _input(q):
    values = np.asarray(q)
    if (values.dtype != np.int8 or values.ndim != 2 or values.shape[1] != _DIMENSION
            or np.any(values == -128)):
        raise ValueError("q must be [N, 18] int8 without -128")
    return values


def _targets(y, n_rows):
    values = np.asarray(y)
    if (values.ndim != 1 or values.shape != (n_rows,) or not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0) or np.any(values >= _CLASSES)):
        raise ValueError("y must be aligned integer labels in [0, 18]")
    return values.astype(np.int64, copy=False)


def _weights(exampleweights, n_rows):
    try:
        values = np.asarray(exampleweights, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("exampleweights must be finite non-negative") from error
    if (values.shape != (n_rows,) or not np.isfinite(values).all() or np.any(values < 0)
            or not float(values.sum()) > 0.0):
        raise ValueError("exampleweights must be finite non-negative with positive sum")
    return values


def _l2(value):
    values = np.asarray(value)
    if values.ndim != 0:
        raise ValueError("l2 must be a finite non-negative scalar")
    try:
        result = float(values)
    except (TypeError, ValueError) as error:
        raise ValueError("l2 must be a finite non-negative scalar") from error
    if not np.isfinite(result) or result < 0.0:
        raise ValueError("l2 must be a finite non-negative scalar")
    return result


def _model(params, q):
    """Use the existing quantizer/kernel guards before exposing any result."""
    model = quantize_mlp(params)
    accumulator, hidden_codes = accumulate_mlp(model, q, hidden_codes=True)
    return model, accumulator, hidden_codes


def _finite_logits(model, accumulator):
    with np.errstate(over="ignore", invalid="ignore"):
        logits = dequantize_mlp_logits(model, accumulator)
    if not np.isfinite(logits).all():
        raise ValueError("dequantized logits must be finite")
    return logits


def deployment_forward(params, q):
    """Return float64 logits from the frozen production INT8 MLP graph."""
    values, q = _params(params), _input(q)
    model, accumulator, _ = _model(values, q)
    return _finite_logits(model, accumulator)


def deployment_loss_gradient(params, q, y, exampleweights, l2):
    """Return actual integer-forward CE/L2 and its frozen-error STE gradient.

    The loss uses exact dequantized integer logits.  Its gradient differentiates
    a local affine-ReLU6-affine surrogate with this step's weight/bias code
    errors, scales, and hidden rounding error held constant.
    """
    values, q = _params(params), _input(q)
    y = _targets(y, q.shape[0])
    weights, l2 = _weights(exampleweights, q.shape[0]), _l2(l2)
    model, accumulator, hidden_codes = _model(values, q)
    logits = _finite_logits(model, accumulator)

    maxima = np.max(logits, axis=1, keepdims=True)
    shifted = logits - maxima
    exp = np.exp(shifted)
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    row = np.arange(q.shape[0])
    cross_entropy = np.log(exp.sum(axis=1)) - shifted[row, y]
    data_loss = np.mean(weights * cross_entropy)
    objective = data_loss + .5 * l2 * (np.sum(values[0] ** 2) + np.sum(values[2] ** 2))

    residual = probabilities
    residual[row, y] -= 1.0
    residual *= (weights / q.shape[0])[:, None]

    # This preactivation is formed from the exact integer first accumulator,
    # rather than a floating GEMM, so its clipping mask matches the contract.
    first_accumulator = q.astype(np.int64) @ model["W1"].astype(np.int64) + model["b1"].astype(np.int64)
    first_pre = first_accumulator.astype(np.float64) * (model["w1_scale"] / 127.0)
    hidden = hidden_codes.astype(np.float64) * _HIDDEN_SCALE
    w2_effective = model["W2"].astype(np.float64) * (model["output_scale"] / _HIDDEN_SCALE)

    gradient_w2 = hidden.T @ residual + l2 * values[2]
    gradient_b2 = residual.sum(axis=0)
    hidden_gradient = (residual @ w2_effective.T) * ((first_pre > 0.0) & (first_pre < 6.0))
    gradient_w1 = (q.astype(np.float64) * _INPUT_SCALE).T @ hidden_gradient + l2 * values[0]
    gradient_b1 = hidden_gradient.sum(axis=0)
    return float(objective), [gradient_w1, gradient_b1, gradient_w2, gradient_b2]


__all__ = ["deployment_forward", "deployment_loss_gradient"]
