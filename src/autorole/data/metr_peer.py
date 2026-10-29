"""Deterministic local peer transcript and causal feature construction."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


PACKET_DTYPE = np.dtype([
    ("sender", "<u2"), ("receiver", "<u2"), ("tick", "<u4"),
    ("sequence", "<u2"), ("q", "u1"), ("valid", "u1"),
])


def _signals(q: object, valid: object) -> tuple[np.ndarray, np.ndarray]:
    values, mask = np.asarray(q), np.asarray(valid)
    if values.dtype != np.int8 or values.ndim != 2 or mask.dtype != np.bool_ or mask.shape != values.shape:
        raise ValueError("q and valid must be matching [ticks, nodes] int8/bool arrays")
    if np.any(values < 0):
        raise ValueError("q must be encoded in [0, 127]")
    if np.any(values[~mask] != 0):
        raise ValueError("invalid signal values must already be encoded as zero")
    return values, mask


def _period(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) not in (1, 12):
        raise ValueError("period must be exactly 1 or 12")
    return int(value)


def _start(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= np.iinfo(np.uint32).max:
        raise ValueError("global_start must be an unsigned uint32 tick")
    return int(value)


def nearest_peers(coordinates: object) -> np.ndarray:
    """Return each receiver's nearest other column under nominal Haversine distance."""

    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 2 or not np.isfinite(points).all() or np.any(np.abs(points[:, 0]) > 90) or np.any(np.abs(points[:, 1]) > 180):
        raise ValueError("coordinates must be finite [nodes, 2] latitude/longitude pairs")
    radians = np.deg2rad(points)
    lat, lon = radians[:, 0], radians[:, 1]
    dlat, dlon = lat[:, None] - lat[None, :], lon[:, None] - lon[None, :]
    half = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    distance = 6_371_000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))
    np.fill_diagonal(distance, np.inf)
    return np.argmin(distance, axis=1).astype(np.intp)


def build_context(q: object, valid: object, fallback: int = 59, global_start: int = 0) -> dict[str, Any]:
    """Precompute partition-local post-update EMA states, without peer information."""

    values, mask = _signals(q, valid)
    if isinstance(fallback, bool) or not isinstance(fallback, (int, np.integer)) or not 0 <= int(fallback) <= 127:
        raise ValueError("fallback must be an integer in [0, 127]")
    _start(global_start)
    ticks, nodes = values.shape
    state = np.full((nodes, 2), int(fallback), dtype=np.int16)
    ema = np.empty((ticks, nodes, 2), dtype=np.int8)
    for tick in range(ticks):
        present = mask[tick]
        source = values[tick].astype(np.int16)
        state[present, 0] = (7 * state[present, 0] + source[present] + 4) // 8
        state[present, 1] = (31 * state[present, 1] + source[present] + 16) // 32
        ema[tick] = state
    return {"ema": ema, "fallback": int(fallback), "global_start": int(global_start), "ticks": ticks, "nodes": nodes}


def build_packets(q: object, valid: object, peers: object, global_start: int, period: int) -> np.ndarray:
    """Serialize every scheduled directed unicast in receiver-column order."""

    values, mask = _signals(q, valid)
    start, interval = _start(global_start), _period(period)
    receiver_peers = np.asarray(peers)
    ticks, nodes = values.shape
    if receiver_peers.shape != (nodes,) or receiver_peers.dtype.kind not in "iu" or np.any(receiver_peers < 0) or np.any(receiver_peers >= nodes) or np.any(receiver_peers == np.arange(nodes)) or nodes > 65536:
        raise ValueError("peers must map every receiver to another node column")
    if ticks and start + ticks - 1 > np.iinfo(np.uint32).max:
        raise ValueError("partition exceeds the packet tick field")
    global_ticks = start + np.arange(ticks, dtype=np.uint64)
    scheduled = np.flatnonzero(global_ticks % interval == 0)
    packets = np.empty(len(scheduled) * nodes, dtype=PACKET_DTYPE)
    if not len(scheduled):
        return packets
    packets["sender"] = np.tile(receiver_peers.astype(np.uint16), len(scheduled))
    packets["receiver"] = np.tile(np.arange(nodes, dtype=np.uint16), len(scheduled))
    packets["tick"] = np.repeat(global_ticks[scheduled].astype(np.uint32), nodes)
    packets["sequence"] = np.repeat(((global_ticks[scheduled] // interval) % 65536).astype(np.uint16), nodes)
    packets["q"] = values[scheduled][:, receiver_peers].reshape(-1).astype(np.uint8)
    packets["valid"] = mask[scheduled][:, receiver_peers].reshape(-1).astype(np.uint8)
    return packets


def packet_audit(packets: object, *, partition_stop: int | None = None) -> dict[str, Any]:
    """Summarize exact wire bytes; terminal sends remain TX but are not delivered."""

    transcript = np.asarray(packets)
    if transcript.dtype != PACKET_DTYPE or transcript.ndim != 1:
        raise ValueError("packets must use PACKET_DTYPE")
    raw = transcript.tobytes()
    delivered = len(transcript) if partition_stop is None else int(np.count_nonzero(transcript["tick"].astype(np.int64) + 1 < partition_stop))
    sample = lambda row: {name: int(row[name]) for name in PACKET_DTYPE.names}
    return {"packet_bytes": PACKET_DTYPE.itemsize, "packet_count": len(transcript), "tx_bytes": 12 * len(transcript), "delivered_packets": delivered, "rx_bytes": 12 * delivered, "sha256": hashlib.sha256(raw).hexdigest(), "first_packet": None if not len(transcript) else sample(transcript[0]), "last_packet": None if not len(transcript) else sample(transcript[-1]), "first_packet_hex": None if not len(transcript) else raw[:12].hex(), "last_packet_hex": None if not len(transcript) else raw[-12:].hex()}


def arrival_cache(packets: object, ticks: int, nodes: int, global_start: int) -> dict[str, np.ndarray]:
    """Parse the transcript into post-arrival receiver caches for each local tick."""

    transcript = np.asarray(packets)
    start = _start(global_start)
    if transcript.dtype != PACKET_DTYPE or transcript.ndim != 1 or ticks < 0 or nodes <= 0:
        raise ValueError("invalid transcript or cache dimensions")
    if not len(transcript):
        return {"q": np.zeros((ticks, nodes), dtype=np.int8), "valid": np.zeros((ticks, nodes), dtype=np.int8), "sent_tick": np.full((ticks, nodes), -1, dtype=np.int64)}
    wire_ticks = transcript["tick"].astype(np.int64)
    receivers = transcript["receiver"].astype(np.intp)
    if np.any(receivers >= nodes) or np.any(transcript["sender"] >= nodes) or np.any(transcript["q"] > 127) or np.any(transcript["valid"] > 1) or np.any(wire_ticks < start):
        raise ValueError("packet fields are outside the declared partition/node domains")
    order = wire_ticks * nodes + receivers
    if np.any(np.diff(order) <= 0):
        raise ValueError("packets must be unique and ordered by send tick then receiver")
    arrivals = wire_ticks - start + 1
    usable = arrivals < ticks
    # A monotonically ordered transcript permits linear-time cache propagation.
    # This avoids rescanning the complete packet stream at every local tick.
    latest = np.full((ticks, nodes), -1, dtype=np.int32)
    latest[arrivals[usable], receivers[usable]] = np.flatnonzero(usable)
    np.maximum.accumulate(latest, axis=0, out=latest)
    present = latest >= 0
    indices = np.maximum(latest, 0)
    qcache = np.where(present, transcript["q"][indices], 0).astype(np.int8)
    vcache = np.where(present & (transcript["valid"][indices] != 0), 127, 0).astype(np.int8)
    sent = np.where(present, wire_ticks[indices], -1)
    return {"q": qcache, "valid": vcache, "sent_tick": sent}


def feature_batch(q: object, valid: object, anchors: object, peers: object, period: int, mode: str, global_start: int, fallback: int = 59, *, context: dict[str, Any] | None = None, packets: object | None = None) -> np.ndarray:
    """Build causal 84-byte features for a local, clamp, or peer information arm."""

    values, mask = _signals(q, valid)
    start, interval = _start(global_start), _period(period)
    ticks, nodes = values.shape
    selected = np.asarray(anchors)
    if selected.ndim != 1 or selected.dtype.kind not in "iu" or np.any(selected < 11) or np.any(selected >= ticks):
        raise ValueError("anchors must have 12 ticks of partition-local history")
    if mode not in {"local", "age", "self", "peer"}:
        raise ValueError("mode must be local, age, self, or peer")
    prepared = build_context(values, mask, fallback, start) if context is None else context
    if prepared.get("global_start") != start or prepared.get("ticks") != ticks or prepared.get("nodes") != nodes:
        raise ValueError("context belongs to a different partition")
    ema = np.asarray(prepared.get("ema"))
    if ema.shape != (ticks, nodes, 2) or ema.dtype != np.int8:
        raise ValueError("invalid EMA context")
    offsets = np.arange(12, dtype=np.intp)
    history = values[selected[:, None] - offsets].transpose(0, 2, 1)
    history_mask = np.where(mask[selected[:, None] - offsets], 127, 0).astype(np.int8).transpose(0, 2, 1)
    global_ticks = start + selected
    clock = np.zeros((len(selected), 55), dtype=np.int8)
    clock[np.arange(len(selected)), (global_ticks % 288) // 6] = 127
    clock[np.arange(len(selected)), 48 + ((global_ticks // 288) % 7)] = 127
    base = np.concatenate((history, history_mask, np.broadcast_to(clock[:, None, :], (len(selected), nodes, 55)), ema[selected]), axis=2)
    if mode == "local":
        extra = np.zeros((len(selected), nodes, 3), dtype=np.int8)
    else:
        transcript = build_packets(values, mask, peers, start, interval) if packets is None else np.asarray(packets)
        cached = prepared.setdefault("packet_caches", {}).get(interval)
        if cached is None or cached["packets"] is not transcript:
            cached = {"packets": transcript, "cache": arrival_cache(transcript, ticks, nodes, start)}
            prepared["packet_caches"][interval] = cached
        cache = cached["cache"]
        sent = cache["sent_tick"][selected]
        age = np.where(sent < 0, 127, np.minimum(global_ticks[:, None] - sent, 127)).astype(np.int8)
        if mode == "age":
            extra = np.stack((np.zeros_like(age), np.zeros_like(age), age), axis=2)
        elif mode == "peer":
            extra = np.stack((cache["q"][selected], cache["valid"][selected], age), axis=2)
        else:
            local_send = sent - start
            own_q = np.zeros_like(age)
            own_valid = np.zeros_like(age)
            available = (local_send >= 0) & (local_send < ticks)
            rows, cols = np.nonzero(available)
            own_q[rows, cols] = values[local_send[rows, cols], cols]
            own_valid[rows, cols] = np.where(mask[local_send[rows, cols], cols], 127, 0)
            extra = np.stack((own_q, own_valid, age), axis=2)
    return np.concatenate((base, extra), axis=2).astype(np.int8, copy=False)
