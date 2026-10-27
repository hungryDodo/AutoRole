"""Explicit little-endian wire codecs for a three-node timeline screen."""
from __future__ import annotations

import struct

import numpy as np


_CHANNELS = {"posterior_f32", "hard_class", "rawfeature_f32"}


def _probabilities(value, rows, *, normalize=True):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (rows, 3) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)) or not np.allclose(value.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("classifier must return finite [N, 3] probabilities")
    return value / value.sum(axis=1, keepdims=True) if normalize else value


def _shape(packets, channel, dimensions):
    if channel not in _CHANNELS or not isinstance(dimensions, int) or dimensions <= 0:
        raise ValueError("unknown channel or invalid dimensions")
    length = 15 if channel == "posterior_f32" else 4 if channel == "hard_class" else 3 + 4 * dimensions
    packets = np.asarray(packets)
    if packets.ndim != 3 or packets.shape[0] == 0 or packets.shape[1] != 3 or packets.shape[2] != length or packets.dtype != np.uint8:
        raise ValueError("packets must be uint8 [T, 3, exact_length]")
    if packets.shape[0] > 65536:
        raise ValueError("source ticks exceed uint16")
    return packets, length


def decode_packets(packets, channel, dimensions, classify=None):
    """Validate headers and decode packet payloads to normalized float64 posteriors."""
    packets, _ = _shape(packets, channel, dimensions)
    ticks = packets.shape[0]
    for tick in range(ticks):
        for node in range(3):
            packet_node, source_tick = struct.unpack("<BH", packets[tick, node, :3].tobytes())
            if packet_node != node or source_tick != tick:
                raise ValueError("corrupt packet header")
    if channel == "posterior_f32":
        payload = np.frombuffer(packets[:, :, 3:].tobytes(), dtype="<f4").reshape(ticks, 3, 3).astype(np.float64)
        return _probabilities(payload.reshape(-1, 3), ticks * 3).reshape(ticks, 3, 3)
    if channel == "hard_class":
        classes = packets[:, :, 3]
        if np.any(classes > 2):
            raise ValueError("hard class outside [0, 2]")
        decoded = np.zeros((ticks, 3, 3), dtype=np.float64)
        decoded[np.arange(ticks)[:, None], np.arange(3)[None, :], classes] = 1.0
        return decoded
    if not callable(classify):
        raise ValueError("rawfeature_f32 decoding requires classify")
    features = np.frombuffer(packets[:, :, 3:].tobytes(), dtype="<f4").reshape(ticks, 3, dimensions).astype(np.float64)
    if not np.isfinite(features).all():
        raise ValueError("rawfeature payload must be finite")
    probability = _probabilities(classify(features.reshape(-1, dimensions)), ticks * 3, normalize=False)
    # Keep receiver posterior representation consistent with the float32 posterior wire path.
    probability = probability.astype("<f4").astype(np.float64)
    return _probabilities(probability, ticks * 3).reshape(ticks, 3, 3)


def encode_decode(raw_features, classify, channel):
    """Encode one packet per node/window, decode it, and report codec-only facts."""
    raw = np.asarray(raw_features, dtype=np.float64)
    if channel not in _CHANNELS:
        raise ValueError("unknown channel")
    if raw.ndim != 3 or raw.shape[0] == 0 or raw.shape[1] != 3 or raw.shape[2] <= 0 or raw.shape[0] > 65536 or not np.isfinite(raw).all() or not callable(classify):
        raise ValueError("raw_features must be finite [T, 3, D] and classify callable")
    ticks, _, dimensions = raw.shape
    length = 15 if channel == "posterior_f32" else 4 if channel == "hard_class" else 3 + 4 * dimensions
    packets = np.empty((ticks, 3, length), dtype=np.uint8)
    packets[:, :, :3] = np.frombuffer(b"".join(struct.pack("<BH", node, tick) for tick in range(ticks) for node in range(3)), dtype=np.uint8).reshape(ticks, 3, 3)
    native = None
    raw_error = None
    disagreement = None
    if channel in {"posterior_f32", "hard_class"}:
        native = _probabilities(classify(raw.reshape(-1, dimensions)), ticks * 3, normalize=False).reshape(ticks, 3, 3)
    if channel == "posterior_f32":
        packets[:, :, 3:] = np.frombuffer(native.astype("<f4").tobytes(), dtype=np.uint8).reshape(ticks, 3, 12)
        decoded = decode_packets(packets, channel, dimensions)
        disagreement = float(np.max(np.abs(decoded - native)))
    elif channel == "hard_class":
        packets[:, :, 3] = native.argmax(axis=2).astype(np.uint8)
        decoded = decode_packets(packets, channel, dimensions)
    elif channel == "rawfeature_f32":
        with np.errstate(over="ignore", invalid="ignore"):
            wire = raw.astype("<f4")
        if not np.isfinite(wire).all():
            raise ValueError("rawfeature float32 wire overflow")
        packets[:, :, 3:] = np.frombuffer(wire.tobytes(), dtype=np.uint8).reshape(ticks, 3, 4 * dimensions)
        decoded_features = wire.astype(np.float64)
        raw_error = float(np.max(np.abs(decoded_features - raw)))
        decoded = decode_packets(packets, channel, dimensions, classify=classify)
    else:
        raise ValueError("unknown channel")
    return packets, decoded, {"payload_bytes_per_report": length, "max_abs_rawfeature_serialization_error": raw_error,
                              "max_abs_posterior_float32_disagreement": disagreement}


__all__ = ["decode_packets", "encode_decode"]
