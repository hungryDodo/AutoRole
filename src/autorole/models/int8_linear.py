"""Symmetric INT8 classifier-head reference; frontend, scaler, and RBF stay float."""
from __future__ import annotations

from pathlib import Path

import numpy as np


_I32 = np.iinfo(np.int32)


def quantize_head(theta):
    """Quantize a float ``[D + 1, 3]`` affine head with shared tensor scale."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 2 or theta.shape[1] != 3 or not 1 <= theta.shape[0] - 1 <= 512 or not np.isfinite(theta).all():
        raise ValueError("theta must be finite [D + 1, 3] with 1 <= D <= 512")
    dimension = theta.shape[0] - 1
    weights, floating_bias = theta[:-1], theta[-1]
    maximum = float(np.abs(weights).max())
    weight_scale = maximum / 127.0 if maximum else 1.0 / 127.0
    input_scale = 1.0 / 127.0
    scale_product = input_scale * weight_scale
    if not np.isfinite(weight_scale) or weight_scale <= 0 or not np.isfinite(scale_product) or scale_product <= 0:
        raise ValueError("quantization scale is not representable")
    quantized_weights = np.clip(np.rint(weights / weight_scale), -127, 127).astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled_bias = floating_bias / scale_product
    if (not np.isfinite(scaled_bias).all() or np.any(scaled_bias < _I32.min)
            or np.any(scaled_bias > _I32.max)):
        raise ValueError("bias cannot be represented as int32")
    quantized_bias = np.rint(scaled_bias)
    if np.any(quantized_bias < _I32.min) or np.any(quantized_bias > _I32.max):
        raise ValueError("bias cannot be represented as int32")
    model = {"W": quantized_weights, "bias": quantized_bias.astype(np.int32), "input_scale": input_scale,
             "weight_scale": weight_scale, "dimension": dimension,
             "scope": "classifier head only; frontend, scaler, and RBF remain float"}
    _validated_model(model)
    return model


def quantize_input(features, scale=1.0 / 127.0):
    """Symmetrically quantize finite head inputs without modifying the caller array."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("features must be finite 2D and scale positive")
    bound = 127.0 * scale
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return np.rint(np.clip(features, -bound, bound) / scale).astype(np.int8)


def _validated_model(model):
    if not isinstance(model, dict) or not {"W", "bias", "input_scale", "weight_scale", "dimension"} <= model.keys():
        raise ValueError("quantized head fields are required")
    dimension = model["dimension"]
    weights, bias = np.asarray(model["W"]), np.asarray(model["bias"])
    if (not isinstance(dimension, (int, np.integer)) or not 1 <= dimension <= 512 or weights.shape != (dimension, 3)
            or weights.dtype != np.int8 or bias.shape != (3,) or bias.dtype != np.int32 or np.any(weights == -128)
            or not np.isfinite(model["input_scale"]) or not np.isfinite(model["weight_scale"]) or model["input_scale"] <= 0 or model["weight_scale"] <= 0):
        raise ValueError("invalid quantized head")
    bounds = np.abs(bias.astype(np.int64)) + 127 * np.abs(weights.astype(np.int64)).sum(axis=0)
    if np.any(bounds > _I32.max):
        raise ValueError("int32 accumulator bound exceeded")
    return dimension, weights, bias


def accumulate(model, qx):
    """Return exact shared-scale INT32 affine accumulators for three classes."""
    dimension, weights, bias = _validated_model(model)
    qx = np.asarray(qx)
    if qx.ndim != 2 or qx.shape[1] != dimension or qx.dtype != np.int8 or np.any(qx == -128):
        raise ValueError("qx must be [N, D] int8 without -128")
    return qx.astype(np.int32) @ weights.astype(np.int32) + bias


def dequantize_logits(model, accumulator):
    """Convert accumulators for host inspection; this is not end-to-end INT8 inference."""
    _validated_model(model)
    accumulator = np.asarray(accumulator)
    if accumulator.dtype != np.int32 or accumulator.ndim != 2 or accumulator.shape[1] != 3:
        raise ValueError("accumulator must be [N, 3] int32")
    return accumulator.astype(np.float64) * model["input_scale"] * model["weight_scale"]


def write_c_header(model, path):
    """Write an exclusive ``model.h`` for the host-reference C kernel."""
    dimension, weights, bias = _validated_model(model)
    path = Path(path)
    rows = ",\n    ".join("{" + ", ".join(str(int(value)) for value in weights[:, cls]) + "}" for cls in range(3))
    text = "#ifndef MODEL_H\n#define MODEL_H\n#include <stdint.h>\n"
    text += f"#define MODEL_DIM {dimension}\nstatic const int8_t MODEL_WEIGHTS[3][MODEL_DIM] = {{\n    {rows}\n}};\n"
    text += "static const int32_t MODEL_BIAS[3] = {" + ", ".join(str(int(value)) for value in bias) + "};\n#endif\n"
    with path.open("x", encoding="ascii") as handle:
        handle.write(text)


__all__ = ["accumulate", "dequantize_logits", "quantize_head", "quantize_input", "write_c_header"]
