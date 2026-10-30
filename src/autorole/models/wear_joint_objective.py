"""Grouped four-view losses over the frozen deployment INT8 MLP graph.

The returned objective is evaluated on exact dequantized integer logits.  Its
gradient is the same stopped-quantization-error local surrogate used by
``deployment_matched_training``; this module changes only the grouping loss.
"""
from __future__ import annotations

import numpy as np

from .deployment_matched_training import (
    _HIDDEN_SCALE,
    _INPUT_SCALE,
    _finite_logits,
    _l2,
    _model,
    _params,
    _targets,
    _weights,
)


_VIEWS = 4
_DIMENSION = 18
_CLASSES = 19
_OBJECTIVES = {"INDEPENDENT", "JOINT"}


def _grouped_input(q):
    values = np.asarray(q)
    if (values.dtype != np.int8 or values.ndim != 3
            or values.shape[1:] != (_VIEWS, _DIMENSION)
            or values.shape[0] == 0 or np.any(values == -128)):
        raise ValueError("q must be nonempty [B, 4, 18] int8 without -128")
    return values


def _objective_name(objective):
    if not isinstance(objective, str) or objective not in _OBJECTIVES:
        raise ValueError("objective must be 'INDEPENDENT' or 'JOINT'")
    return objective


def _cross_entropy(logits, targets):
    maxima = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - maxima
    return np.log(np.exp(shifted).sum(axis=-1)) - np.take_along_axis(
        shifted, targets[..., None], axis=-1)[..., 0]


def grouped_loss_gradient(params, q, y, weights, l2, objective="INDEPENDENT"):
    """Return grouped exact-INT8 CE/L2 and stopped-error STE gradients.

    ``q`` contains four local views per group.  ``INDEPENDENT`` averages the
    four per-view CEs, while ``JOINT`` applies CE to their mean logits.  The
    four returned arrays align with ``(W1, b1, W2, b2)``.  L2 applies once to
    the two weight arrays, irrespective of view count.
    """
    values, q = _params(params), _grouped_input(q)
    batch = q.shape[0]
    y = _targets(y, batch)
    weights, l2 = _weights(weights, batch), _l2(l2)
    objective = _objective_name(objective)

    flat_q = q.reshape(batch * _VIEWS, _DIMENSION)
    model, accumulator, hidden_codes = _model(values, flat_q)
    logits = _finite_logits(model, accumulator).reshape(batch, _VIEWS, _CLASSES)
    if objective == "INDEPENDENT":
        labels = np.broadcast_to(y[:, None], (batch, _VIEWS))
        data_loss = np.mean(weights[:, None] * _cross_entropy(logits, labels))
        score_logits = logits
        residual = np.exp(score_logits - np.max(score_logits, axis=-1, keepdims=True))
        residual /= residual.sum(axis=-1, keepdims=True)
        residual[np.arange(batch)[:, None], np.arange(_VIEWS), labels] -= 1.0
    else:
        score_logits = logits.mean(axis=1)
        data_loss = np.mean(weights * _cross_entropy(score_logits, y))
        residual = np.exp(score_logits - np.max(score_logits, axis=-1, keepdims=True))
        residual /= residual.sum(axis=-1, keepdims=True)
        residual[np.arange(batch), y] -= 1.0
        residual = np.broadcast_to(residual[:, None, :], logits.shape).copy()
    residual *= (weights / (batch * _VIEWS))[:, None, None]
    residual = residual.reshape(batch * _VIEWS, _CLASSES)
    loss = data_loss + .5 * l2 * (np.sum(values[0] ** 2) + np.sum(values[2] ** 2))

    first_accumulator = (flat_q.astype(np.int64) @ model["W1"].astype(np.int64)
                         + model["b1"].astype(np.int64))
    first_pre = first_accumulator.astype(np.float64) * (model["w1_scale"] / 127.0)
    hidden = hidden_codes.astype(np.float64) * _HIDDEN_SCALE
    w2_effective = model["W2"].astype(np.float64) * (model["output_scale"] / _HIDDEN_SCALE)
    gradient_w2 = hidden.T @ residual + l2 * values[2]
    gradient_b2 = residual.sum(axis=0)
    hidden_gradient = (residual @ w2_effective.T) * ((first_pre > 0.0) & (first_pre < 6.0))
    gradient_w1 = (flat_q.astype(np.float64) * _INPUT_SCALE).T @ hidden_gradient + l2 * values[0]
    gradient_b1 = hidden_gradient.sum(axis=0)
    return float(loss), [gradient_w1, gradient_b1, gradient_w2, gradient_b2]


__all__ = ["grouped_loss_gradient"]
