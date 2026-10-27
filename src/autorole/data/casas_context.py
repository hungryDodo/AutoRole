"""Causal CASAS count/context features and compact context packet mechanics."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from autorole.models.int8_linear import quantize_input

NODES, WINDOW = 31, 30
_FIELDS = ("current_on", "current_off", "age_on", "age_off", "rolling_on", "rolling_off")
_BOUNDS = (31, 31, 30, 30, 1023, 1023)


def _history(history):
    if not isinstance(history, dict) or not set(_FIELDS) <= set(history):
        raise ValueError("six history arrays required")
    values = [np.asarray(history[key]) for key in _FIELDS]
    if not values[0].ndim == 2 or values[0].shape[1] != NODES or any(x.shape != values[0].shape for x in values):
        raise ValueError("history arrays must be [T,31]")
    if any(x.dtype.kind not in "iu" or np.any(x < 0) for x in values):
        raise ValueError("history arrays must be nonnegative integers")
    return values


def _coords(coords, ticks):
    coords = np.asarray(coords)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in "iu" or np.any(coords < 0) or np.any(coords[:, 0] >= ticks) or np.any(coords[:, 1] >= NODES):
        raise ValueError("coords must be valid integer [N,2]")
    return coords


def encoder_features(history, coords, use_history=True):
    """Return only selected causal rows in fixed 37-column encoder order."""
    values = _history(history); coords = _coords(coords, len(values[0]))
    selected = [value[coords[:, 0], coords[:, 1]] for value in values]
    raw = np.column_stack([np.minimum(x, bound) / bound for x, bound in zip(selected, _BOUNDS)])
    if not use_history:
        raw[:, 2:6] = 0.0
    identity = np.eye(NODES, dtype=np.float64)[coords[:, 1]]
    return np.c_[raw, identity]


def compile_luts(model):
    """Compile 37 integer-domain normalization/quantization lookup tables."""
    if not isinstance(model, dict):
        raise ValueError("model mapping required")
    mean, std = (np.asarray(model[key], dtype=np.float64) for key in ("mean", "std"))
    if mean.shape != (37,) or std.shape != (37,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("finite 37-column scaler required")
    tables = []
    for index, bound in enumerate(_BOUNDS):
        value = np.arange(bound + 1, dtype=np.float64) / bound
        tables.append(quantize_input((np.clip((value - mean[index]) / std[index], -6, 6) / 6)[:, None], scale=1 / 127)[:, 0])
    for index in range(6, 37):
        value = np.arange(2, dtype=np.float64)
        tables.append(quantize_input((np.clip((value - mean[index]) / std[index], -6, 6) / 6)[:, None], scale=1 / 127)[:, 0])
    return tuple(tables)


def lut_inputs(history, coords, luts, use_history=True):
    values = _history(history); coords = _coords(coords, len(values[0]))
    if not isinstance(luts, (tuple, list)) or len(luts) != 37 or any(np.asarray(x).ndim != 1 for x in luts):
        raise ValueError("37 lookup tables required")
    result = np.empty((len(coords), 37), np.int8)
    for index, (value, bound) in enumerate(zip(values, _BOUNDS)):
        lookup = np.asarray(luts[index]); source = np.minimum(value[coords[:, 0], coords[:, 1]], bound)
        result[:, index] = lookup[source] if use_history or index < 2 else lookup[0]
    for node in range(NODES):
        result[:, 6 + node] = np.asarray(luts[6 + node])[(coords[:, 1] == node).astype(np.int8)]
    return result


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(name)
    return int(value)


def _header(node, tick, escape):
    return _integer(node, "node", 0, 30) | (_integer(tick, "tick", 0, 2**32 - 1) << 5) | (int(escape) << 37)


def encode_context(node, tick, on, off, context):
    on, off, context = _integer(on, "on", 0, 65535), _integer(off, "off", 0, 65535), _integer(context, "context", 0, 15)
    escape = on > 7 or off > 7
    word = _header(node, tick, escape) | (on << 38) | (off << (54 if escape else 41)) | (context << (70 if escape else 44))
    return word.to_bytes(10 if escape else 6, "little")


def decode_context(blob):
    if not isinstance(blob, (bytes, bytearray)) or len(blob) not in (6, 10):
        raise ValueError("context packet length")
    bits = 74 if len(blob) == 10 else 48; word = int.from_bytes(blob, "little")
    if word >> bits: raise ValueError("nonzero padding")
    node, tick, escape = word & 31, (word >> 5) & ((1 << 32) - 1), (word >> 37) & 1
    if node == 31 or bool(escape) != (len(blob) == 10): raise ValueError("context header")
    on, off, context = (word >> 38) & (65535 if escape else 7), (word >> (54 if escape else 41)) & (65535 if escape else 7), (word >> (70 if escape else 44)) & 15
    if escape and on <= 7 and off <= 7: raise ValueError("noncanonical context escape")
    return node, tick, on, off, context


def coarse_context(age_on, age_off):
    def bucket(age):
        age = _integer(age, "age", 0, 30)
        return 0 if age == 0 else 1 if age <= 5 else 2 if age <= 29 else 3
    return bucket(age_on) | (bucket(age_off) << 2)


def simulate_context(on, off, codes, mask, tick_offset=0, reporting="poll"):
    on, off, codes, mask = (np.asarray(x) for x in (on, off, codes, mask))
    if on.shape != off.shape or on.ndim != 2 or on.shape[1] != NODES or codes.shape != on.shape or mask.shape != on.shape or on.dtype.kind not in "iu" or off.dtype.kind not in "iu" or codes.dtype.kind not in "iu" or mask.dtype != bool or np.any(on > 65535) or np.any(off > 65535) or np.any((codes[mask] < 0) | (codes[mask] > 15)) or np.any(codes[~mask] != 255) or not np.all(mask.sum(1) == 2) or reporting not in {"poll", "sparse"}:
        raise ValueError("context simulation inputs")
    tick_offset = _integer(tick_offset, "tick_offset", 0, 2**32 - len(on))
    sender, receiver = np.zeros(NODES, np.uint8), np.full(NODES, 255, np.uint8)
    observed = np.zeros_like(on, np.uint16); observed_off = np.zeros_like(off, np.uint16); known = np.zeros_like(mask)
    cached = np.full(on.shape, 255, np.uint8); context_age = np.full(NODES, 30, np.uint8); age_trace = np.full(on.shape, 30, np.uint8)
    packets=[]; offsets=[0]; coordinates=[]; report = np.zeros_like(mask)
    for tick in range(len(on)):
        context_age = np.minimum(context_age + 1, 30)
        for node in np.flatnonzero(mask[tick]):
            code = int(codes[tick, node]); changed = code != sender[node]
            send = reporting == "poll" or bool(on[tick, node] or off[tick, node] or changed)
            sender[node], known[tick, node], context_age[node] = code, True, 0
            if send:
                packet = encode_context(int(node), tick + tick_offset, int(on[tick, node]), int(off[tick, node]), code)
                got = decode_context(packet)
                if got != (int(node), tick + tick_offset, int(on[tick, node]), int(off[tick, node]), code): raise ValueError("context codec")
                packets.append(packet); offsets.append(offsets[-1] + len(packet)); coordinates.append((tick, int(node))); observed[tick, node], observed_off[tick, node], receiver[node], report[tick, node] = got[2], got[3], got[4], True
            else:
                receiver[node] = code
        cached[tick] = receiver
        age_trace[tick] = context_age
    stream = b"".join(packets)
    return {"streams": stream, "stream_bytes": stream, "offsets": np.asarray(offsets, np.uint32), "coords": np.asarray(coordinates, np.int64).reshape(-1, 2), "reportmask": report, "observed_on": observed, "observed_off": observed_off, "observed_counts": np.stack((observed, observed_off), axis=-1), "current_known": known, "context_cache": cached, "context_source_age": age_trace}


def receiver_features(observation, indices=None):
    on, off, known, cache = (np.asarray(observation[key]) for key in ("observed_on", "observed_off", "current_known", "context_cache"))
    if on.shape != off.shape or on.ndim != 2 or on.shape[1] != NODES or known.shape != on.shape or cache.shape != on.shape or known.dtype != bool:
        raise ValueError("observation arrays")
    rows = np.arange(len(on)) if indices is None else np.asarray(indices)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows >= len(on)): raise ValueError("indices")
    def optional(key, default, high=None):
        if key not in observation: return np.full((len(rows), NODES), default)
        value = np.asarray(observation[key])
        if value.shape != on.shape: raise ValueError(key)
        value = value[rows]
        if not np.isfinite(value).all() or np.any(value < 0) or high is not None and np.any(value > high): raise ValueError(key)
        return value
    age_on, age_off = optional("history_age_on", 0, 30), optional("history_age_off", 0, 30)
    roll_on, roll_off = optional("history_rolling_on", 0, 30 * 65535), optional("history_rolling_off", 0, 30 * 65535)
    fraction, source_age = optional("history_known_fraction", 0, 1), optional("history_source_age", 30, 30)
    context_age = optional("context_source_age", 30, 30)
    out = np.zeros((len(rows), NODES, 26), np.float64); out[:, :, 0] = np.minimum(on[rows], 31) / 31; out[:, :, 1] = np.minimum(off[rows], 31) / 31; out[:, :, 2] = known[rows]
    out[:, :, 3:7] = np.stack((np.minimum(age_on, 30)/30, np.minimum(age_off, 30)/30, np.minimum(roll_on, 1023)/1023, np.minimum(roll_off, 1023)/1023), axis=-1)
    out[:, :, 7] = fraction; out[:, :, 8] = np.minimum(source_age, 30)/30; out[:, :, 9] = np.minimum(context_age, 30)/30
    valid = cache[rows] != 255
    for code in range(16): out[:, :, 10 + code] = valid & (cache[rows] == code)
    return out.reshape(len(rows), NODES * 26)


def write_frontend_header(luts, path, use_history, source_tick_offset):
    """Write the exact fixed-LUT frontend header consumed by ``casas_node.c``."""
    if not isinstance(use_history, (bool, np.bool_)):
        raise ValueError("use_history")
    source_tick_offset = _integer(source_tick_offset, "source_tick_offset", 0, 2**32 - 1)
    sizes = (32, 32, 31, 31, 1024, 1024) + (2,) * 31
    if not isinstance(luts, (tuple, list)) or len(luts) != 37:
        raise ValueError("37 lookup tables required")
    arrays = []
    for table, size in zip(luts, sizes):
        table = np.asarray(table)
        if table.shape != (size,) or table.dtype != np.int8 or np.any(table == -128):
            raise ValueError("int8 frontend table")
        arrays.append(table)
    path = Path(path)
    rows = ["#ifndef AUTOROLE_FRONTEND_H", "#define AUTOROLE_FRONTEND_H", "#include <stdint.h>",
            f"#define FRONTEND_USE_HISTORY {int(use_history)}", f"#define SOURCE_TICK_OFFSET {source_tick_offset}u",
            "static const uint32_t FRONTEND_LIMITS[6] = {31u, 31u, 30u, 30u, 1023u, 1023u};"]
    for index, table in enumerate(arrays):
        rows.append("static const int8_t INPUT_LUT_%d[%d] = {%s};" % (index, len(table), ", ".join(map(str, table.tolist()))))
    rows.append("static const int8_t *const INPUT_LUTS[37] = {" + ", ".join("INPUT_LUT_%d" % index for index in range(37)) + "};")
    rows.append("#endif")
    with path.open("x", encoding="ascii") as stream:
        stream.write("\n".join(rows) + "\n")


__all__ = ["encoder_features", "compile_luts", "lut_inputs", "encode_context", "decode_context", "coarse_context", "simulate_context", "receiver_features", "write_frontend_header"]
