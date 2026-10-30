"""Five-input signed INT8 affine regression with an exact Q30 output scale.

This module is deliberately small: it is the host reference for the Freiburg
forecast residual head, not a floating-point inference path.  Its exported
mapping contains only JSON-native values so it can be retained with a fitted
model and supplied directly to the matching C ABI.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


_FEATURES = 5
_I32_MAX = (1 << 31) - 1
_I64_MAX = (1 << 63) - 1
_Q30 = 1 << 30


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def round_div_even(numerator: object, denominator: object) -> int:
    """Return signed nearest integer division, resolving exact halves to even."""

    numerator = _integer(numerator, "numerator")
    denominator = _integer(denominator, "denominator")
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    twice_remainder = 2 * remainder
    if twice_remainder > denominator or (twice_remainder == denominator and quotient & 1):
        quotient += 1
    return sign * quotient


def canonical_millic(celsius: object) -> int:
    """Encode a finite Celsius value as canonical nearest-even integer milli-C."""

    if isinstance(celsius, (bool, np.bool_)) or not isinstance(celsius, (int, float, np.number)):
        raise ValueError("celsius must be a finite number")
    value = float(celsius)
    if not np.isfinite(value):
        raise ValueError("celsius must be a finite number")
    return int(np.rint(value * 1000.0))


def quantize_millic(residual_millic: object) -> np.int8:
    """Encode a residual in milli-C into the signed 0.1-C feature code."""

    residual_millic = _integer(residual_millic, "residual_millic")
    return np.int8(min(127, max(-127, round_div_even(residual_millic, 100))))


def export_affine(weightsFP5: object, biasFP: object) -> dict[str, Any]:
    """Export finite five-feature float parameters to the fixed integer ABI."""

    weights = np.asarray(weightsFP5, dtype=np.float64)
    if weights.shape != (_FEATURES,) or not np.isfinite(weights).all():
        raise ValueError("weightsFP5 must be five finite values")
    if isinstance(biasFP, (bool, np.bool_)) or not isinstance(biasFP, (int, float, np.number)):
        raise ValueError("biasFP must be finite")
    bias_float = float(biasFP)
    if not np.isfinite(bias_float):
        raise ValueError("biasFP must be finite")

    maximum = float(np.max(np.abs(weights)))
    scale = maximum / 127.0 if maximum else 1.0 / 127.0
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("weight scale is not representable")
    quantized_weights = np.rint(weights / scale)
    if not np.isfinite(quantized_weights).all() or np.any(quantized_weights < -127) or np.any(quantized_weights > 127):
        raise ValueError("weights cannot be represented as signed int8")
    quantized_bias_float = bias_float / (0.1 * scale)
    if not np.isfinite(quantized_bias_float):
        raise ValueError("bias cannot be represented as int32")
    bias = int(np.rint(quantized_bias_float))
    if not -_I32_MAX - 1 <= bias <= _I32_MAX:
        raise ValueError("bias cannot be represented as int32")
    multiplier_float = 100.0 * scale * _Q30
    if not np.isfinite(multiplier_float):
        raise ValueError("Q30 multiplier is not representable")
    multiplier = int(np.rint(multiplier_float))
    if not 0 <= multiplier <= _I64_MAX:
        raise ValueError("Q30 multiplier is not representable")

    model: dict[str, Any] = {
        "weights": [int(value) for value in quantized_weights],
        "bias": bias,
        "scale": float(scale),
        "multiplier": multiplier,
    }
    accumulator_bound, product_bound = _validated_export(model)
    model["accumulator_bound"] = accumulator_bound
    model["product_bound"] = product_bound
    return model


def _validated_export(exported: Mapping[str, object]) -> tuple[int, int]:
    if not isinstance(exported, Mapping):
        raise ValueError("exported model must be a mapping")
    try:
        raw_weights = exported["weights"]
        bias = _integer(exported["bias"], "bias")
        multiplier = _integer(exported["multiplier"], "multiplier")
        scale = float(exported["scale"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid exported affine model") from exc
    if isinstance(raw_weights, (str, bytes)):
        raise ValueError("weights must be a five-element integer list")
    try:
        weights = [_integer(value, "weight") for value in raw_weights]  # type: ignore[union-attr]
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be a five-element integer list") from exc
    if len(weights) != _FEATURES or any(value < -127 or value > 127 for value in weights):
        raise ValueError("weights must be five signed int8 values excluding -128")
    if not -_I32_MAX - 1 <= bias <= _I32_MAX:
        raise ValueError("bias must be int32")
    if not np.isfinite(scale) or scale <= 0.0 or not 0 <= multiplier <= _I64_MAX:
        raise ValueError("invalid scale or Q30 multiplier")
    accumulator_bound = abs(bias) + 127 * sum(abs(value) for value in weights)
    if accumulator_bound > _I32_MAX:
        raise ValueError("int32 accumulator bound exceeded")
    product_bound = accumulator_bound * multiplier
    if product_bound >= _I64_MAX:
        raise ValueError("int64 rescale product bound exceeded")
    for name, expected in (("accumulator_bound", accumulator_bound), ("product_bound", product_bound)):
        if name in exported and _integer(exported[name], name) != expected:
            raise ValueError(f"{name} disagrees with model parameters")
    return accumulator_bound, product_bound


def _codes(codes: object) -> np.ndarray:
    array = np.asarray(codes)
    if array.ndim != 2 or array.shape[1] != _FEATURES or array.dtype.kind not in "iu":
        raise ValueError("codes must be an integer [rows, 5] array")
    if np.any(array < -127) or np.any(array > 127):
        raise ValueError("codes must be in signed range [-127, 127]")
    return array


def forward_affine(codes: object, exported: Mapping[str, object]) -> np.ndarray:
    """Return exact signed-nearest-even residual predictions in integer milli-C.

    Arithmetic is intentionally established with Python integers before any
    array operation, making the int32 and int64 overflow proofs explicit.
    """

    _validated_export(exported)
    code_array = _codes(codes)
    weights = [_integer(value, "weight") for value in exported["weights"]]
    bias = _integer(exported["bias"], "bias")
    multiplier = _integer(exported["multiplier"], "multiplier")
    result: list[int] = []
    for row in code_array.tolist():
        accumulator = bias + sum(int(code) * weight for code, weight in zip(row, weights, strict=True))
        if not -_I32_MAX - 1 <= accumulator <= _I32_MAX:
            raise ValueError("int32 accumulator overflow")
        product = accumulator * multiplier
        if not -_I64_MAX < product < _I64_MAX:
            raise ValueError("int64 rescale product overflow")
        result.append(round_div_even(product, _Q30))
    return np.asarray(result, dtype=np.int64)


__all__ = ["canonical_millic", "export_affine", "forward_affine", "quantize_millic", "round_div_even"]
