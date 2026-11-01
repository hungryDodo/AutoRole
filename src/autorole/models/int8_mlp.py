"""Bounded integer reference for a shared INT8 affine-ReLU6-affine MLP."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .int8_linear import quantize_head
from .gas_validation_payloads import validation_scope


_I32 = np.iinfo(np.int32)
_Q30 = 1 << 30


def _count(value, name, lower, upper):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            or not lower <= value <= upper):
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    return int(value)


def _requant_multiplier(scale):
    scaled = scale / 6.0 * _Q30
    if not np.isfinite(scaled):
        raise ValueError("layer-1 requantization scale is not representable")
    multiplier = int(np.rint(scaled))
    if not 0 < multiplier <= _I32.max:
        raise ValueError("layer-1 Q30 multiplier must be positive int32")
    return multiplier


def _quantize_first_layer(weights, bias):
    """Quantize the first affine layer, whose width may exceed head classes."""
    maximum = float(np.abs(weights).max())
    scale = maximum / 127.0 if maximum else 1.0 / 127.0
    product = scale / 127.0
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(product) or product <= 0:
        raise ValueError("quantization scale is not representable")
    codes = np.clip(np.rint(weights / scale), -127, 127).astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled_bias = bias / product
    if (not np.isfinite(scaled_bias).all() or np.any(scaled_bias < _I32.min)
            or np.any(scaled_bias > _I32.max)):
        raise ValueError("bias cannot be represented as int32")
    codes_bias = np.rint(scaled_bias)
    if np.any(codes_bias < _I32.min) or np.any(codes_bias > _I32.max):
        raise ValueError("bias cannot be represented as int32")
    return codes, codes_bias.astype(np.int32), scale


def _validate(model):
    required = {"W1", "b1", "W2", "b2", "w1_scale", "output_scale", "hidden_multiplier_q30", "dimension", "hidden", "n_classes"}
    if not isinstance(model, dict) or not required <= model.keys():
        raise ValueError("quantized MLP fields are required")
    dimension = _count(model["dimension"], "dimension", 1, 512)
    hidden = _count(model["hidden"], "hidden", 1, 128)
    classes = _count(model["n_classes"], "n_classes", 2, 32)
    with validation_scope('mlp_model_validation') as v:
        w1, b1 = v.asarray('w1', model["W1"]), v.asarray('b1', model["b1"])
        w2, b2 = v.asarray('w2', model["W2"]), v.asarray('b2', model["b2"])
        if (w1.shape != (dimension, hidden) or w1.dtype != np.int8 or b1.shape != (hidden,) or b1.dtype != np.int32
                or w2.shape != (hidden, classes) or w2.dtype != np.int8 or b2.shape != (classes,) or b2.dtype != np.int32
                or v.call('w1_any','any',v.call('w1_minus128','equal',w1,-128)) or v.call('w2_any','any',v.call('w2_minus128','equal',w2,-128)) or not np.isfinite(model["w1_scale"])
                or model["w1_scale"] <= 0 or not np.isfinite(model["output_scale"]) or model["output_scale"] <= 0): raise ValueError("invalid quantized MLP")
        multiplier = _count(model["hidden_multiplier_q30"], "hidden_multiplier_q30", 1, _I32.max)
        if multiplier != _requant_multiplier(float(model["w1_scale"])): raise ValueError("layer-1 Q30 multiplier disagrees with scale")
        layer1_bound = v.call('layer1_bound','add',v.call('b1_abs','absolute',v.call('b1_i64','astype',b1,dtype=np.int64)),v.call('w1_scaled','multiply',127,v.call('w1_sum','sum',v.call('w1_abs','absolute',v.call('w1_i64','astype',w1,dtype=np.int64)),axis=0)))
        layer2_bound = v.call('layer2_bound','add',v.call('b2_abs','absolute',v.call('b2_i64','astype',b2,dtype=np.int64)),v.call('w2_scaled','multiply',127,v.call('w2_sum','sum',v.call('w2_abs','absolute',v.call('w2_i64','astype',w2,dtype=np.int64)),axis=0)))
        if v.call('layer1_over','any',v.call('layer1_greater','greater',layer1_bound,_I32.max)) or v.call('layer2_over','any',v.call('layer2_greater','greater',layer2_bound,_I32.max)): raise ValueError("int32 accumulator bound exceeded")
        if v.call('product_over','any',v.call('product_greater','greater',v.call('product_add','add',v.call('product_mul','multiply',layer1_bound,np.int64(multiplier)),1 << 29),np.iinfo(np.int64).max)): raise ValueError("layer-1 Q30 product bound exceeded")
    return dimension, hidden, classes, w1, b1, w2, b2, multiplier


def quantize_mlp(params):
    """Quantize finite ``(W1, b1, W2, b2)`` parameters using frozen ReLU6 math."""
    if not isinstance(params, (tuple, list)) or len(params) != 4:
        raise ValueError("params must be (W1, b1, W2, b2)")
    w1, b1, w2, b2 = (np.asarray(value, dtype=np.float64) for value in params)
    if (w1.ndim != 2 or b1.ndim != 1 or w2.ndim != 2 or b2.ndim != 1 or not all(np.isfinite(x).all() for x in (w1, b1, w2, b2))):
        raise ValueError("MLP parameters must be finite arrays")
    dimension, hidden = w1.shape
    dimension = _count(dimension, "dimension", 1, 512)
    hidden = _count(hidden, "hidden", 1, 128)
    classes = _count(w2.shape[1] if w2.ndim == 2 else 0, "n_classes", 2, 32)
    if b1.shape != (hidden,) or w2.shape != (hidden, classes) or b2.shape != (classes,):
        raise ValueError("MLP parameter shapes must be [D,H], [H], [H,C], [C]")
    q_w1, q_b1, w1_scale = _quantize_first_layer(w1, b1)
    second = quantize_head(np.vstack((6.0 * w2, b2)), n_classes=classes)
    model = {"W1": q_w1, "b1": q_b1, "w1_scale": w1_scale,
             "hidden_multiplier_q30": _requant_multiplier(w1_scale),
             "W2": second["W"], "b2": second["bias"], "dimension": dimension,
             "hidden": hidden, "n_classes": classes,
             "output_scale": second["input_scale"] * second["weight_scale"],
             "scope": "integer affine-ReLU6-affine reference; frontend remains separate"}
    _validate(model)
    return model


def accumulate_mlp(model, qx, *, hidden_codes=False):
    """Return exact INT32 output accumulators, and optionally ReLU6 INT8 codes."""
    dimension, _, _, w1, b1, w2, b2, multiplier = _validate(model)
    qx = np.asarray(qx)
    if qx.ndim != 2 or qx.shape[1] != dimension or qx.dtype != np.int8 or np.any(qx == -128):
        raise ValueError("qx must be [N, D] int8 without -128")
    layer1 = qx.astype(np.int64) @ w1.astype(np.int64) + b1.astype(np.int64)
    product = np.maximum(layer1, 0) * np.int64(multiplier)
    hidden = np.clip((product + (1 << 29)) >> 30, 0, 127).astype(np.int8)
    output = hidden.astype(np.int64) @ w2.astype(np.int64) + b2.astype(np.int64)
    if np.any(output < _I32.min) or np.any(output > _I32.max):
        raise ValueError("int32 accumulator bound exceeded")
    output = output.astype(np.int32)
    return (output, hidden) if hidden_codes else output


def dequantize_mlp_logits(model, accumulator):
    """Convert INT32 output accumulators to host logits for fixed-temperature scoring."""
    _, _, classes, *_ = _validate(model)
    accumulator = np.asarray(accumulator)
    if accumulator.dtype != np.int32 or accumulator.ndim != 2 or accumulator.shape[1] != classes:
        raise ValueError("accumulator must be [N, C] int32")
    return accumulator.astype(np.float64) * float(model["output_scale"])


def write_c_header(model, path):
    """Write an exclusive ``model.h`` for the fixed-width C reference kernel."""
    dimension, hidden, classes, w1, b1, w2, b2, multiplier = _validate(model)
    path = Path(path)
    rows1 = ",\n    ".join("{" + ", ".join(str(int(v)) for v in w1[:, h]) + "}" for h in range(hidden))
    rows2 = ",\n    ".join("{" + ", ".join(str(int(v)) for v in w2[:, c]) + "}" for c in range(classes))
    text = "#ifndef MODEL_H\n#define MODEL_H\n#include <stdint.h>\n"
    text += f"#define MODEL_DIM {dimension}\n#define MODEL_HIDDEN {hidden}\n#define MODEL_CLASSES {classes}\n"
    text += f"#define MODEL_HIDDEN_MULTIPLIER_Q30 {multiplier}\n"
    text += f"static const int8_t MODEL_W1[MODEL_HIDDEN][MODEL_DIM] = {{\n    {rows1}\n}};\n"
    text += "static const int32_t MODEL_B1[MODEL_HIDDEN] = {" + ", ".join(str(int(v)) for v in b1) + "};\n"
    text += f"static const int8_t MODEL_W2[MODEL_CLASSES][MODEL_HIDDEN] = {{\n    {rows2}\n}};\n"
    text += "static const int32_t MODEL_B2[MODEL_CLASSES] = {" + ", ".join(str(int(v)) for v in b2) + "};\n#endif\n"
    with path.open("x", encoding="ascii") as handle:
        handle.write(text)


__all__ = ["accumulate_mlp", "dequantize_mlp_logits", "quantize_mlp", "write_c_header"]
