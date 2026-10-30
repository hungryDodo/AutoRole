"""Exact valid-entry pooling for the frozen four-view WEAR joint objective."""
from __future__ import annotations

from pathlib import Path

import numpy as np


_U32 = np.iinfo(np.uint32)
_SCORE_PACKET_BYTES = 81
_HIDDEN_PACKET_BYTES = 37


def _array(value, name, dtype, shape):
    value = np.asarray(value)
    if value.dtype != dtype or value.ndim != len(shape) or value.shape != shape:
        raise ValueError(f"{name} must be {dtype} with shape {shape}")
    return value


def _entries(value, name, width, dtype):
    value = np.asarray(value)
    if value.dtype != dtype or value.ndim < 2 or value.shape[-2:] != (4, width):
        raise ValueError(f"{name} must be {dtype}[..., 4, {width}]")
    return value


def _valid(value, prefix):
    if value is None:
        return np.ones(prefix + (4,), dtype=np.bool_)
    value = np.asarray(value)
    if value.dtype != np.bool_ or value.shape != prefix + (4,):
        raise ValueError("valid must be bool[..., 4]")
    return value


def _model(w2, b2):
    w2 = _array(w2, "w2", np.dtype(np.int8), (32, 19))
    b2 = _array(b2, "b2", np.dtype(np.int32), (19,))
    return w2, b2


def pool_scores(scores, valid=None):
    """Pool four INT32 score vectors, returning INT64 sums and first argmaxes."""
    scores = _entries(scores, "scores", 19, np.dtype(np.int32))
    valid = _valid(valid, scores.shape[:-2])
    if np.any(scores[~valid]):
        raise ValueError("invalid score entries must be canonical zero")
    total = (scores.astype(np.int64) * valid[..., :, None].astype(np.int64)).sum(axis=-2)
    return total, np.argmax(total, axis=-1).astype(np.uint8)


def pool_hidden(hidden, valid, w2, b2):
    """Pool available non-negative hidden codes before the shared final affine map."""
    hidden = _entries(hidden, "hidden", 32, np.dtype(np.int8))
    if np.any(hidden < 0):
        raise ValueError("hidden codes must be in [0, 127]")
    valid = _valid(valid, hidden.shape[:-2])
    if np.any(hidden[~valid]):
        raise ValueError("invalid hidden entries must be canonical zero")
    w2, b2 = _model(w2, b2)
    summed_hidden = (hidden.astype(np.int64) * valid[..., :, None].astype(np.int64)).sum(axis=-2)
    total = summed_hidden @ w2.astype(np.int64)
    total += valid.astype(np.int64).sum(axis=-1)[..., None] * b2.astype(np.int64)
    return total, np.argmax(total, axis=-1).astype(np.uint8)


def _packet_tick(tick):
    if not isinstance(tick, (int, np.integer)) or isinstance(tick, (bool, np.bool_)) or not 0 <= int(tick) <= _U32.max:
        raise ValueError("tick must be a uint32 integer")
    return int(tick)


def _packet_valid(valid):
    if not isinstance(valid, (bool, np.bool_)):
        raise ValueError("valid must be bool")
    return bool(valid)


def encode_score_packet(scores, tick, valid):
    """Encode the fixed 81-byte score report; invalid reports are canonical zero."""
    scores = _array(scores, "scores", np.dtype(np.int32), (19,))
    tick, valid = _packet_tick(tick), _packet_valid(valid)
    if not valid and np.any(scores):
        raise ValueError("invalid score packets must carry zero scores")
    return scores.astype("<i4", copy=False).tobytes() + tick.to_bytes(4, "little") + bytes((valid,))


def decode_score_packet(packet):
    if not isinstance(packet, (bytes, bytearray, memoryview)) or len(packet) != _SCORE_PACKET_BYTES:
        raise ValueError("score packet must be exactly 81 bytes")
    packet = bytes(packet); valid = packet[80]
    if valid not in (0, 1): raise ValueError("score packet validity is invalid")
    scores = np.frombuffer(packet[:76], dtype="<i4").astype(np.int32, copy=True)
    if not valid and np.any(scores): raise ValueError("invalid score packet is not canonical zero")
    return scores, int.from_bytes(packet[76:80], "little"), bool(valid)


def encode_hidden_packet(hidden, tick, valid):
    """Encode the fixed 37-byte pre-head report; invalid reports are canonical zero."""
    hidden = _array(hidden, "hidden", np.dtype(np.int8), (32,))
    if np.any(hidden < 0): raise ValueError("hidden codes must be in [0, 127]")
    tick, valid = _packet_tick(tick), _packet_valid(valid)
    if not valid and np.any(hidden): raise ValueError("invalid hidden packets must carry zero codes")
    return hidden.tobytes() + tick.to_bytes(4, "little") + bytes((valid,))


def decode_hidden_packet(packet):
    if not isinstance(packet, (bytes, bytearray, memoryview)) or len(packet) != _HIDDEN_PACKET_BYTES:
        raise ValueError("hidden packet must be exactly 37 bytes")
    packet = bytes(packet); valid = packet[36]
    if valid not in (0, 1): raise ValueError("hidden packet validity is invalid")
    hidden = np.frombuffer(packet[:32], dtype=np.int8).copy()
    if np.any(hidden < 0) or (not valid and np.any(hidden)):
        raise ValueError("hidden packet codes are invalid or non-canonical")
    return hidden, int.from_bytes(packet[32:36], "little"), bool(valid)


def group_cases(scores, blockids):
    """Build causal age-aligned and age-mixed score pools with reset-safe zero startup."""
    scores = np.asarray(scores)
    blockids = np.asarray(blockids)
    if scores.dtype != np.int32 or scores.ndim != 3 or scores.shape[1:] != (4, 19):
        raise ValueError("scores must be int32[T, 4, 19]")
    if (blockids.ndim != 1 or blockids.shape != (scores.shape[0],) or blockids.dtype.kind not in "iu"
            or blockids.dtype == np.bool_):
        raise ValueError("blockids must be integer[T]")
    count = scores.shape[0]
    aligned = np.zeros((count, 4, 4, 19), dtype=np.int32)
    mixed = np.zeros_like(aligned)
    aligned_valid = np.zeros((count, 4, 4), dtype=np.bool_)
    mixed_valid = np.zeros_like(aligned_valid)
    start = 0
    for tick in range(count):
        if tick and blockids[tick] != blockids[tick - 1]: start = tick
        for age in range(4):
            source = tick - age
            if source >= start:
                aligned[tick, age] = scores[source]
                aligned_valid[tick, age] = True
            for node in range(4):
                source = tick - ((age + node) % 4)
                if source >= start:
                    mixed[tick, age, node] = scores[source, node]
                    mixed_valid[tick, age, node] = True
    return aligned, mixed, aligned_valid, mixed_valid


def write_pool_header(w2, b2, path):
    """Write the minimal fixed-width C model header exclusively."""
    w2, b2 = _model(w2, b2); path = Path(path)
    rows = ",\n    ".join("{" + ", ".join(str(int(x)) for x in row) + "}" for row in w2)
    text = ("#ifndef POOL_MODEL_H\n#define POOL_MODEL_H\n#include <stdint.h>\n"
            f"static const int8_t POOL_W2[32][19] = {{\n    {rows}\n}};\n"
            "static const int32_t POOL_B2[19] = {" + ", ".join(str(int(x)) for x in b2) + "};\n#endif\n")
    with path.open("x", encoding="ascii") as handle: handle.write(text)


__all__ = ["pool_scores", "pool_hidden", "group_cases", "encode_score_packet", "decode_score_packet",
           "encode_hidden_packet", "decode_hidden_packet", "write_pool_header"]
