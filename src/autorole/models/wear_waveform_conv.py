"""Frozen 100x4 waveform convolution reference and its integer export."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .int8_linear import quantize_head


PARAM_SHAPES = ((5, 4, 8), (8,), (5, 8, 8), (8,), (4, 8, 8), (8,), (8, 19), (19,))
_I32 = np.iinfo(np.int32)
_Q30 = 1 << 30


def _parameters(params):
    if not isinstance(params, (tuple, list)) or len(params) != len(PARAM_SHAPES):
        raise ValueError("params must be the fixed eight-array waveform tuple")
    values = tuple(params)
    if any(not isinstance(value, np.ndarray) or value.dtype != np.float64 or value.shape != shape
           or not np.isfinite(value).all() for value, shape in zip(values, PARAM_SHAPES)):
        raise ValueError("params must be finite float64 arrays with PARAM_SHAPES")
    return values


def _features(x):
    x = np.asarray(x)
    if x.dtype != np.float64 or x.ndim != 3 or x.shape[1:] != (100, 4) or x.shape[0] < 1 or not np.isfinite(x).all():
        raise ValueError("x must be nonempty finite float64 [N, 100, 4]")
    return x


def _conv(x, weight, bias, stride):
    length = (x.shape[1] - weight.shape[0]) // stride + 1
    result = np.empty((x.shape[0], length, weight.shape[2]), dtype=np.float64)
    for index in range(length):
        result[:, index] = np.tensordot(x[:, index * stride:index * stride + weight.shape[0]], weight, axes=((1, 2), (0, 1))) + bias
    return np.clip(result, 0.0, 6.0)


def initialize_parameters(rng):
    """Create the prescribed fresh float64 convolution checkpoint."""
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy Generator")
    values = []
    for index, shape in enumerate(PARAM_SHAPES):
        if index % 2 == 0:
            fan_in = 8 if index == 6 else shape[0] * shape[1]
            values.append(rng.normal(0.0, 1.0 / np.sqrt(fan_in), shape).astype(np.float64))
        else:
            values.append(np.zeros(shape, dtype=np.float64))
    return tuple(values)


def predict_float(params, x):
    """Return fixed-graph float64 logits for a [N,100,4] waveform batch."""
    w1, b1, w2, b2, w3, b3, w4, b4 = _parameters(params)
    hidden1 = _conv(_features(x), w1, b1, 5)
    hidden2 = _conv(hidden1, w2, b2, 5)
    hidden3 = _conv(hidden2, w3, b3, 4)
    return hidden3[:, 0] @ w4 + b4


def loss_gradient(params, x, y, exampleweights, l2):
    """Weighted arithmetic-mean softmax CE plus weight-only half-L2."""
    w1, b1, w2, b2, w3, b3, w4, b4 = _parameters(params)
    x = _features(x)
    labels = np.asarray(y)
    weights = np.asarray(exampleweights)
    if (labels.ndim != 1 or labels.shape != (x.shape[0],) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= 19)):
        raise ValueError("y must be aligned integer labels in [0, 18]")
    if (weights.dtype != np.float64 or weights.shape != (x.shape[0],) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not float(weights.sum()) > 0):
        raise ValueError("exampleweights must be positive-sum finite float64 values")
    if not np.isscalar(l2) or not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and non-negative")
    z1 = np.empty((x.shape[0], 20, 8)); z2 = np.empty((x.shape[0], 4, 8)); z3 = np.empty((x.shape[0], 1, 8))
    for j in range(20): z1[:, j] = np.tensordot(x[:, 5*j:5*j+5], w1, axes=((1, 2), (0, 1))) + b1
    h1 = np.clip(z1, 0.0, 6.0)
    for j in range(4): z2[:, j] = np.tensordot(h1[:, 5*j:5*j+5], w2, axes=((1, 2), (0, 1))) + b2
    h2 = np.clip(z2, 0.0, 6.0)
    z3[:, 0] = np.tensordot(h2, w3, axes=((1, 2), (0, 1))) + b3
    h3 = np.clip(z3, 0.0, 6.0)
    logits = h3[:, 0] @ w4 + b4
    maximum = logits.max(axis=1, keepdims=True)
    probability = np.exp(logits - maximum); probability /= probability.sum(axis=1, keepdims=True)
    row = np.arange(x.shape[0]); normalizer = maximum[:, 0] + np.log(np.exp(logits - maximum).sum(axis=1))
    loss = np.mean(weights * (normalizer - logits[row, labels]))
    residual = probability; residual[row, labels] -= 1.0; residual *= (weights / x.shape[0])[:, None]
    gw4 = h3[:, 0].T @ residual + float(l2) * w4; gb4 = residual.sum(axis=0)
    dz3 = (residual @ w4.T)[:, None, :] * ((z3 > 0.0) & (z3 < 6.0))
    h2_groups = h2.reshape(x.shape[0], 1, 4, 8)
    gw3 = np.einsum("njrc,njo->rco", h2_groups, dz3) + float(l2) * w3; gb3 = dz3.sum(axis=(0, 1))
    dh2 = np.einsum("njo,rco->njrc", dz3, w3).reshape(x.shape[0], 4, 8) * ((z2 > 0.0) & (z2 < 6.0))
    h1_groups = h1.reshape(x.shape[0], 4, 5, 8)
    gw2 = np.einsum("njrc,njo->rco", h1_groups, dh2) + float(l2) * w2; gb2 = dh2.sum(axis=(0, 1))
    dh1 = np.einsum("njo,rco->njrc", dh2, w2).reshape(x.shape[0], 20, 8) * ((z1 > 0.0) & (z1 < 6.0))
    x_groups = x.reshape(x.shape[0], 20, 5, 4)
    gw1 = np.einsum("njrc,njo->rco", x_groups, dh1) + float(l2) * w1; gb1 = dh1.sum(axis=(0, 1))
    objective = loss + .5 * float(l2) * sum(np.sum(w ** 2) for w in (w1, w2, w3, w4))
    return float(objective), (gw1, gb1, gw2, gb2, gw3, gb3, gw4, gb4)


def _quantize_conv_layer(weight, bias, input_scale):
    scale = float(np.abs(weight).max()) / 127.0 or 1.0 / 127.0
    # Conv1's frozen bias scale is explicitly ``weight_scale / 127``.
    product = scale / 127.0 if input_scale == 1.0 / 127.0 else input_scale * scale
    if not np.isfinite(scale) or not np.isfinite(product) or product <= 0:
        raise ValueError("quantization scale is not representable")
    qw = np.clip(np.rint(weight / scale), -127, 127).astype(np.int8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        qb_float = bias / product
    if not np.isfinite(qb_float).all() or np.any(qb_float < _I32.min) or np.any(qb_float > _I32.max):
        raise ValueError("bias cannot be represented as int32")
    return qw, np.rint(qb_float).astype(np.int32), scale


def _multipliers(scales):
    raw = np.rint(np.array([scales[0] / 6.0, scales[1], scales[2]], dtype=np.float64) * _Q30)
    if not np.isfinite(raw).all() or np.any(raw <= 0) or np.any(raw > _I32.max):
        raise ValueError("Q30 multipliers are not representable as positive int32")
    return raw.astype(np.int32)


def _scalar(value, name):
    if not np.isscalar(value) or not np.isfinite(value) or float(value) <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return float(value)


def _validate(model):
    required = {"W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4", "conv_scales", "multipliers_q30", "head_weight_scale", "output_scale"}
    if not isinstance(model, dict) or not required <= model.keys(): raise ValueError("quantized convolution fields are required")
    arrays = [np.asarray(model[f"W{i}"]) for i in range(1, 5)] + [np.asarray(model[f"b{i}"]) for i in range(1, 5)]
    weights, biases = arrays[:4], arrays[4:]
    if ([value.shape for value in weights] != [PARAM_SHAPES[0], PARAM_SHAPES[2], PARAM_SHAPES[4], PARAM_SHAPES[6]]
            or [value.shape for value in biases] != [PARAM_SHAPES[1], PARAM_SHAPES[3], PARAM_SHAPES[5], PARAM_SHAPES[7]]
            or any(value.dtype != np.int8 or np.any(value == -128) for value in weights)
            or any(value.dtype != np.int32 for value in biases)):
        raise ValueError("invalid quantized convolution arrays")
    scales = np.asarray(model["conv_scales"]); multipliers = np.asarray(model["multipliers_q30"])
    if scales.dtype != np.float64 or scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales <= 0) or multipliers.dtype != np.int32 or multipliers.shape != (3,) or np.any(multipliers <= 0):
        raise ValueError("invalid convolution scales or multipliers")
    head_scale, output_scale = _scalar(model["head_weight_scale"], "head_weight_scale"), _scalar(model["output_scale"], "output_scale")
    if not np.array_equal(multipliers, _multipliers(scales)):
        raise ValueError("Q30 multipliers disagree with scales")
    if output_scale != (1.0 / 127.0) * head_scale: raise ValueError("output scale disagrees with head scale")
    for weight, bias, multiplier in zip(weights[:3], biases[:3], multipliers):
        bound = np.abs(bias.astype(np.int64)) + 127 * np.abs(weight.astype(np.int64)).sum(axis=(0, 1))
        if np.any(bound > _I32.max) or np.any(bound * np.int64(multiplier) + (1 << 29) > np.iinfo(np.int64).max): raise ValueError("convolution accumulator bound exceeded")
    bound = np.abs(biases[3].astype(np.int64)) + 127 * np.abs(weights[3].astype(np.int64)).sum(axis=0)
    if np.any(bound > _I32.max): raise ValueError("head accumulator bound exceeded")
    return weights, biases, scales, multipliers, output_scale


def quantize_conv(params):
    """PTQ the fixed three-convolution graph without changing float parameters."""
    w1, b1, w2, b2, w3, b3, w4, b4 = _parameters(params)
    q1, qb1, s1 = _quantize_conv_layer(w1, b1, 1.0 / 127.0)
    q2, qb2, s2 = _quantize_conv_layer(w2, b2, 6.0 / 127.0)
    q3, qb3, s3 = _quantize_conv_layer(w3, b3, 6.0 / 127.0)
    head = quantize_head(np.vstack((6.0 * w4, b4)), n_classes=19)
    model = {"W1": q1, "b1": qb1, "W2": q2, "b2": qb2, "W3": q3, "b3": qb3,
             "W4": head["W"], "b4": head["bias"], "conv_scales": np.array([s1, s2, s3], dtype=np.float64),
             "multipliers_q30": _multipliers(np.array([s1, s2, s3], dtype=np.float64)),
             "head_weight_scale": float(head["weight_scale"]),
             "output_scale": float(head["input_scale"] * head["weight_scale"])}
    _validate(model); return model


def accumulate_conv(model, q, *, hidden_codes=False):
    """Return exact integer logits, optionally with flattened 160+32+8 hidden codes."""
    weights, biases, _, multipliers, _ = _validate(model)
    q = np.asarray(q)
    if q.dtype != np.int8 or q.ndim != 3 or q.shape[1:] != (100, 4) or q.shape[0] < 1 or np.any(q == -128):
        raise ValueError("q must be nonempty int8 [N, 100, 4] without -128")
    if np.any((q[:, :, 3] != 0) & (q[:, :, 3] != 127)) or np.any(q[:, :, :3][q[:, :, 3] == 0] != 0):
        raise ValueError("mask must be 0 or 127 and invalid XYZ must be zero")
    def layer(inp, weight, bias, stride, multiplier):
        out = np.empty((inp.shape[0], (inp.shape[1] - weight.shape[0]) // stride + 1, 8), dtype=np.int8)
        for j in range(out.shape[1]):
            acc = np.tensordot(inp[:, j*stride:j*stride+weight.shape[0]].astype(np.int64), weight.astype(np.int64), axes=((1, 2), (0, 1))) + bias
            out[:, j] = np.clip((np.maximum(acc, 0) * np.int64(multiplier) + (1 << 29)) >> 30, 0, 127).astype(np.int8)
        return out
    h1 = layer(q, weights[0], biases[0], 5, multipliers[0]); h2 = layer(h1, weights[1], biases[1], 5, multipliers[1]); h3 = layer(h2, weights[2], biases[2], 4, multipliers[2])
    output = h3[:, 0].astype(np.int64) @ weights[3].astype(np.int64) + biases[3].astype(np.int64)
    if np.any(output < _I32.min) or np.any(output > _I32.max): raise ValueError("head accumulator bound exceeded")
    result = output.astype(np.int32)
    return (result, np.concatenate((h1.reshape(q.shape[0], -1), h2.reshape(q.shape[0], -1), h3.reshape(q.shape[0], -1)), axis=1)) if hidden_codes else result


def dequantize_conv_logits(model, accumulator):
    """Map fixed integer head accumulators back to float64 logits."""
    *_, output_scale = _validate(model); accumulator = np.asarray(accumulator)
    if accumulator.dtype != np.int32 or accumulator.ndim != 2 or accumulator.shape[1] != 19: raise ValueError("accumulator must be int32 [N, 19]")
    return accumulator.astype(np.float64) * output_scale


def write_c_header(model, path):
    """Exclusively create the ``model.h`` consumed by wear_waveform_conv.c."""
    weights, biases, _, multipliers, _ = _validate(model); path = Path(path)
    def conv_rows(weight): return ",\n    ".join("{" + ", ".join("{" + ", ".join(str(int(v)) for v in weight[r, :, o]) + "}" for r in range(weight.shape[0])) + "}" for o in range(8))
    text = "#ifndef MODEL_H\n#define MODEL_H\n#include <stdint.h>\n#define MODEL_CLASSES 19\n"
    for index, weight in enumerate(weights[:3], 1): text += f"static const int8_t MODEL_W{index}[8][{weight.shape[0]}][{weight.shape[1]}] = {{\n    {conv_rows(weight)}\n}};\n"
    text += "static const int8_t MODEL_W4[19][8] = {\n    " + ",\n    ".join("{" + ", ".join(str(int(v)) for v in weights[3][:, c]) + "}" for c in range(19)) + "\n};\n"
    for index, bias in enumerate(biases, 1): text += f"static const int32_t MODEL_B{index}[{bias.size}] = {{" + ", ".join(str(int(v)) for v in bias) + "};\n"
    text += "static const int32_t MODEL_MULTIPLIERS_Q30[3] = {" + ", ".join(str(int(v)) for v in multipliers) + "};\n#endif\n"
    with path.open("x", encoding="ascii") as handle: handle.write(text)


__all__ = ["PARAM_SHAPES", "accumulate_conv", "dequantize_conv_logits", "initialize_parameters", "loss_gradient", "predict_float", "quantize_conv", "write_c_header"]
