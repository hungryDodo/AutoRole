"""Small causal, local forecasting primitives for the Metr-LA baseline.

The functions in this module intentionally operate only on arrays supplied by
the caller.  In particular, they do not open a trace or infer a scale from one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from autorole.utils.q7 import round_half_away_from_zero


_I32 = np.iinfo(np.int32)


def _integer_scalar(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _q_array(value: object, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.int8:
        raise ValueError(f"{name} must have dtype int8")
    if np.any(array < 0):
        raise ValueError(f"{name} must be in [0, 127]")
    return array


def _weights_array(value: object) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.int8 or array.ndim != 1 or np.any(array == -128):
        raise ValueError("model weights must be one-dimensional signed int8 excluding -128")
    return array


def quantize_signal(raw: object) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Encode finite nonzero raw values as unsigned-in-int8 q values.

    Eligibility deliberately mirrors the supplied benchmark mask convention:
    every finite nonzero value is valid, including a negative one.  The caller
    can use ``finite_negative`` to apply the protocol's pre-fit stop gate.
    """

    values = np.asarray(raw)
    if values.dtype.kind not in "fiu":
        raise ValueError("raw must be a numeric array")
    values = values.astype(np.float64, copy=False)
    finite = np.isfinite(values)
    valid = finite & (values != 0.0)
    rounded = round_half_away_from_zero(np.where(finite, values, 0.0))
    clipped = np.where(valid, np.clip(rounded, 0, 127), 0).astype(np.int8)
    diagnostics = {
        "finite_nonzero": int(np.count_nonzero(valid)),
        "invalid_zero": int(np.count_nonzero(finite & (values == 0.0))),
        "invalid_nonfinite": int(np.count_nonzero(~finite)),
        "finite_negative": int(np.count_nonzero(finite & (values < 0.0))),
        "above127": int(np.count_nonzero(valid & (values > 127.0))),
        "clipped_low": int(np.count_nonzero(valid & (rounded < 0.0))),
        "clipped_high": int(np.count_nonzero(valid & (rounded > 127.0))),
    }
    return clipped, valid.astype(bool, copy=False), diagnostics


def causal_features(
    q: object, valid: object, anchors: object, *, history: int = 12
) -> np.ndarray:
    """Return newest-to-oldest local values followed by 0/127 validity masks."""

    values = _q_array(q, "q")
    mask = np.asarray(valid)
    if values.ndim != 2 or mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError("q and valid must be matching [ticks, nodes] int8/bool arrays")
    ticks, nodes = values.shape
    history = _integer_scalar(history, "history")
    if history <= 0:
        raise ValueError("history must be positive")
    anchor_array = np.asarray(anchors)
    if anchor_array.ndim != 1 or anchor_array.dtype.kind not in "iu":
        raise ValueError("anchors must be a one-dimensional integer array")
    if np.any(anchor_array < history - 1) or np.any(anchor_array >= ticks):
        raise ValueError("anchors do not have a complete causal history")
    anchor_array = anchor_array.astype(np.intp, copy=False)
    offsets = np.arange(history, dtype=np.intp)
    indices = anchor_array[:, None] - offsets[None, :]
    history_values = values[indices].transpose(0, 2, 1)
    history_masks = np.where(mask[indices], 127, 0).astype(np.int8).transpose(0, 2, 1)
    return np.concatenate((history_values, history_masks), axis=2).reshape(
        len(anchor_array), nodes, 2 * history
    )


def hold(qfeatures: object, fallback: object) -> np.ndarray:
    """Use the newest valid local value, or the shared fallback q value."""

    features = _q_array(qfeatures, "qfeatures")
    if features.ndim < 1 or features.shape[-1] == 0 or features.shape[-1] % 2:
        raise ValueError("qfeatures must have an even, nonempty final dimension")
    history = features.shape[-1] // 2
    values, masks = features[..., :history], features[..., history:]
    if np.any((masks != 0) & (masks != 127)):
        raise ValueError("qfeature masks must be encoded as 0 or 127")
    fallback = _integer_scalar(fallback, "fallback")
    if not 0 <= fallback <= 127:
        raise ValueError("fallback must be in [0, 127]")
    eligible = masks == 127
    first = np.argmax(eligible, axis=-1)
    picked = np.take_along_axis(values, first[..., None], axis=-1)[..., 0]
    return np.where(np.any(eligible, axis=-1), picked, fallback).astype(np.int8)


def fit_ridge_from_stats(G: object, g: object, N: object, ridge: object = 0.001) -> np.ndarray:
    """Fit an intercept-first affine ridge model from streamed sufficient stats.

    ``G`` and ``g`` are respectively ``sum(design.T @ design)`` and
    ``sum(design.T @ target)`` for a design whose first column is one.  The
    objective is mean squared error plus ridge times non-intercept weight norm.
    """

    gram = np.asarray(G, dtype=np.float64)
    cross = np.asarray(g, dtype=np.float64)
    count = _integer_scalar(N, "N")
    if (
        gram.ndim != 2
        or gram.shape[0] != gram.shape[1]
        or cross.shape != (gram.shape[0],)
        or count <= 0
        or not np.isfinite(gram).all()
        or not np.isfinite(cross).all()
        or not np.isfinite(ridge)
        or float(ridge) < 0.0
    ):
        raise ValueError("invalid ridge sufficient statistics")
    penalty = np.eye(gram.shape[0], dtype=np.float64)
    penalty[0, 0] = 0.0
    system = gram + count * float(ridge) * penalty
    try:
        theta = np.linalg.solve(system, cross)
    except np.linalg.LinAlgError as exc:
        raise ValueError("ridge system is singular") from exc
    if not np.isfinite(theta).all():
        raise ValueError("ridge fit is not finite")
    return theta


def quantize_model(theta: object) -> dict[str, Any]:
    """Quantize intercept-first normalized affine weights for exact int inference."""

    coefficients = np.asarray(theta, dtype=np.float64)
    if coefficients.ndim != 1 or coefficients.size < 2 or not np.isfinite(coefficients).all():
        raise ValueError("theta must be a finite intercept-first vector")
    bias_float, weights_float = coefficients[0], coefficients[1:]
    for shift in range(14, -1, -1):
        weights = round_half_away_from_zero(weights_float * (1 << shift))
        bias = round_half_away_from_zero(127.0 * bias_float * (1 << shift))
        if (
            np.any(weights < -127)
            or np.any(weights > 127)
            or bias < _I32.min
            or bias > _I32.max
        ):
            continue
        bound = int(abs(int(bias))) + int(np.sum(np.abs(weights.astype(np.int64)) * 127))
        if bound <= _I32.max:
            return {
                "weights": weights.astype(np.int8),
                "bias": np.int32(bias),
                "shift": shift,
                "accumulator_bound": bound,
            }
    raise ValueError("theta cannot be represented safely as an int8/int32 model")


def _validated_model(model: Mapping[str, object], feature_dim: int) -> tuple[np.ndarray, np.int32, int]:
    try:
        weights = _weights_array(model["weights"])
        bias = np.asarray(model["bias"])
        shift = _integer_scalar(model["shift"], "model shift")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid integer model") from exc
    if weights.shape[0] != feature_dim or bias.shape != () or bias.dtype != np.int32:
        raise ValueError("integer model shape or dtype mismatch")
    if shift < 0 or shift > 14:
        raise ValueError("model shift must be in [0, 14]")
    bound = int(abs(int(bias))) + int(np.sum(np.abs(weights.astype(np.int64)) * 127))
    if bound > _I32.max:
        raise ValueError("int32 accumulator bound exceeded")
    return weights, np.int32(bias), shift


def requantize_signed(accumulator: object, shift: object) -> np.ndarray:
    """Apply the kernel's signed, half-away power-of-two requantization."""

    values = np.asarray(accumulator)
    shift = _integer_scalar(shift, "shift")
    if values.dtype != np.int32 or shift < 0 or shift > 14:
        raise ValueError("accumulator must be int32 and shift must be in [0, 14]")
    if not shift:
        return values.copy()
    divisor = 1 << shift
    magnitude = np.abs(values.astype(np.int64))
    return (np.sign(values).astype(np.int64) * ((magnitude + divisor // 2) // divisor)).astype(np.int32)


def predict_int(qfeatures: object, model: Mapping[str, object]) -> np.ndarray:
    """Run the exact int32 affine dot and signed half-away requantization."""

    features = _q_array(qfeatures, "qfeatures")
    if features.ndim < 1:
        raise ValueError("qfeatures must have a feature dimension")
    weights, bias, shift = _validated_model(model, features.shape[-1])
    # _validated_model proves this affine expression cannot overflow for the
    # unsigned q feature domain, so this is the actual int32 kernel operation.
    accumulator = features.astype(np.int32) @ weights.astype(np.int32) + bias
    requantized = requantize_signed(accumulator, shift)
    return np.clip(requantized, 0, 127).astype(np.int8)


def predict_float(qfeatures: object, theta: object) -> np.ndarray:
    """Predict raw q units from normalized inputs, clipping without rounding."""

    features = _q_array(qfeatures, "qfeatures")
    coefficients = np.asarray(theta, dtype=np.float64)
    if (
        features.ndim < 1
        or coefficients.ndim != 1
        or coefficients.shape[0] != features.shape[-1] + 1
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError("theta and qfeatures have incompatible shapes")
    prediction = 127.0 * coefficients[0] + features.astype(np.float64) @ coefficients[1:]
    return np.clip(prediction, 0.0, 127.0)


def model_costs(feature_count: int = 24) -> dict[str, int]:
    """Return the logical payload and operation counts fixed by this baseline."""

    feature_count = _integer_scalar(feature_count, "feature_count")
    if feature_count != 24:
        raise ValueError("the frozen local forecast model has 24 features")
    return {
        "logical_history_bytes_per_node": 24,
        "linear_weight_bytes": 24,
        "linear_bias_bytes": 4,
        "linear_shift_bytes": 1,
        "shared_fallback_constant_bytes": 1,
        "anchor_counter_bytes": 4,
        "linear_MAC_per_prediction": 24,
        "int32_accumulator_bytes": 4,
        "zero_communication_bytes": 0,
    }
