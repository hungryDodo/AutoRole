"""Fixed sensing-budget observations, packet transcript, and causal features."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from autorole.data import metr_peer


PACKET_DTYPE = metr_peer.PACKET_DTYPE


def _signals(q: object, valid: object) -> tuple[np.ndarray, np.ndarray]:
    q, valid = np.asarray(q), np.asarray(valid)
    if q.dtype != np.int8 or q.ndim != 2 or valid.dtype != np.bool_ or valid.shape != q.shape or np.any(q < 0):
        raise ValueError("q and valid must be matching nonnegative int8/bool arrays")
    if np.any(q[~valid] != 0):
        raise ValueError("unobserved/invalid q must be zero")
    return q, valid


def groups_for_seed(station_ids: object, seed: int) -> np.ndarray:
    """Assign deterministic balanced groups from canonical column-ordered IDs."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    ids = list(station_ids)
    if not ids:
        raise ValueError("station_ids must be nonempty")
    keys = []
    for column, value in enumerate(ids):
        canonical = str(value)
        try: canonical.encode("ascii")
        except UnicodeEncodeError as error: raise ValueError("station IDs must be ASCII") from error
        keys.append((hashlib.sha256(f"autorole627:{int(seed)}:{canonical}".encode("ascii")).digest(), column))
    output = np.ones(len(ids), dtype=np.int8)
    output[[column for _, column in sorted(keys)[:(len(ids) + 1) // 2]]] = 0
    return output


def activity(ticks: int, nodes: int, global_start: int, groups: object | None = None, full: bool = False) -> np.ndarray:
    """Return the fixed 24-on/24-off trace, or the continuous full case."""
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (ticks, nodes, global_start)) or ticks < 0 or nodes <= 0 or global_start < 0:
        raise ValueError("invalid activity dimensions")
    if full:
        if groups is not None and np.asarray(groups).shape != (nodes,): raise ValueError("full groups shape differs")
        return np.ones((ticks, nodes), dtype=bool)
    group = np.asarray(groups)
    if group.dtype.kind not in "iu" or group.shape != (nodes,) or np.any((group != 0) & (group != 1)):
        raise ValueError("groups must be binary node labels")
    return ((global_start + np.arange(ticks)[:, None]) // 24 + group[None, :]) % 2 == 0


def observe(truth_q: object, truth_valid: object, active: object) -> tuple[np.ndarray, np.ndarray]:
    """Copy truth only at active positions; inactive values and validity never leak."""
    q, valid, enabled = np.asarray(truth_q), np.asarray(truth_valid), np.asarray(active)
    if q.dtype != np.int8 or q.ndim != 2 or valid.dtype != np.bool_ or valid.shape != q.shape or enabled.dtype != np.bool_ or enabled.shape != q.shape:
        raise ValueError("active and truth shapes/dtypes must agree")
    observed_q=np.zeros_like(q);observed_valid=np.zeros_like(valid)
    observed_q[enabled]=q[enabled];observed_valid[enabled]=valid[enabled]
    _signals(observed_q,observed_valid)
    return observed_q, observed_valid


def build_context(obs_q: object, obs_valid: object, global_start: int, fallback: int = 59) -> dict[str, Any]:
    """Build partition-local EMA and persistent last-valid-acquisition caches."""
    q, valid = _signals(obs_q, obs_valid)
    base = metr_peer.build_context(q, valid, fallback=fallback, global_start=global_start)
    ticks, nodes = q.shape; last_q = np.zeros((ticks, nodes), dtype=np.int8); last_v = np.zeros((ticks, nodes), dtype=np.int8); last_tick = np.full((ticks, nodes), -1, dtype=np.int64)
    current_q = np.zeros(nodes, dtype=np.int8); current_v = np.zeros(nodes, dtype=np.int8); current_tick = np.full(nodes, -1, dtype=np.int64)
    for tick in range(ticks):
        hit = valid[tick]; current_q[hit] = q[tick, hit]; current_v[hit] = 127; current_tick[hit] = global_start + tick
        last_q[tick], last_v[tick], last_tick[tick] = current_q, current_v, current_tick
    base.update(last_q=last_q, last_valid=last_v, last_tick=last_tick, packet_cache={})
    return base


def build_packets(obs_q: object, obs_valid: object, active: object, peers: object, global_start: int, period: int = 1) -> np.ndarray:
    """Emit a packet only when its sender is active; invalid active reads still send."""
    q, valid = _signals(obs_q, obs_valid); enabled = np.asarray(active); peer = np.asarray(peers)
    if enabled.dtype != np.bool_ or enabled.shape != q.shape or peer.shape != (q.shape[1],) or peer.dtype.kind not in "iu" or np.any(peer < 0) or np.any(peer >= q.shape[1]) or np.any(peer == np.arange(q.shape[1])) or isinstance(period,bool) or period not in (1, 12) or global_start < 0 or global_start+len(q)>2**32:
        raise ValueError("invalid packet schedule")
    times=global_start+np.arange(len(q));send_mask=enabled[:,peer] & ((times%period==0)[:,None])
    rows,receivers=np.nonzero(send_mask);senders=peer[receivers]
    records=np.empty(len(rows),dtype=PACKET_DTYPE)
    records['sender']=senders;records['receiver']=receivers;records['tick']=times[rows];records['sequence']=(times[rows]//period)%65536;records['q']=q[rows,senders];records['valid']=valid[rows,senders]
    records.flags.writeable=False
    return records


def _packet_cache(context: dict[str, Any], packets: object, ticks: int, nodes: int, start: int) -> dict[str, np.ndarray]:
    transcript = np.asarray(packets)
    if transcript.dtype != PACKET_DTYPE or transcript.ndim != 1: raise ValueError("invalid packet transcript")
    key=id(transcript);entry=context['packet_cache'].get(key)
    if entry is not None and entry['packets'] is transcript:return entry['cache']
    transcript.flags.writeable=False
    arrivals=metr_peer.arrival_cache(transcript,ticks,nodes,start)
    cached={'q':arrivals['q'],'valid':arrivals['valid'],'tick':arrivals['sent_tick']}
    context['packet_cache'][key]={'packets':transcript,'cache':cached}
    return cached


def _own(q: np.ndarray, valid: np.ndarray, anchors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offset = np.arange(12); return q[anchors[:, None] - offset].transpose(0, 2, 1), np.where(valid[anchors[:, None] - offset], 127, 0).astype(np.int8).transpose(0, 2, 1)


def feature_batch(obs_q: object, obs_valid: object, anchors: object, peers: object, global_start: int, mode: str, context: dict[str, Any], packets: object | None = None, period: int = 1) -> np.ndarray:
    """Construct simple/stateful/age/peer features from observed state and arrivals only."""
    q, valid = _signals(obs_q, obs_valid); rows = np.asarray(anchors); ticks, nodes = q.shape
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 11) or np.any(rows >= ticks) or mode not in {"simple", "stateful", "age", "peer"}: raise ValueError("invalid feature request")
    if context.get("global_start") != global_start or context.get("ticks") != ticks or context.get("nodes") != nodes: raise ValueError("context partition mismatch")
    own, masks = _own(q, valid, rows); own_last_q = context["last_q"][rows]; own_last_v = context["last_valid"][rows]; own_tick = context["last_tick"][rows]
    global_tick = global_start + rows; own_age = np.where(own_tick < 0, 127, np.minimum(global_tick[:, None] - own_tick, 127)).astype(np.int8); last = np.stack((own_last_q, own_last_v, own_age), axis=2)
    if mode == "simple": return np.concatenate((own, masks, last), axis=2)
    clock = np.zeros((len(rows), 55), dtype=np.int8); clock[np.arange(len(rows)), (global_tick % 288) // 6] = 127; clock[np.arange(len(rows)), 48 + (global_tick // 288) % 7] = 127
    output = np.concatenate((own, masks, np.broadcast_to(clock[:, None], (len(rows), nodes, 55)), context["ema"][rows], last), axis=2)
    if mode in {"age", "peer"}:
        if packets is None: raise ValueError("age and peer features require an active-only packet transcript")
        cache = _packet_cache(context, packets, ticks, nodes, global_start)
        sent = cache["tick"][rows]; age = np.where(sent < 0, 127, np.minimum(global_tick[:, None] - sent, 127)).astype(np.int8)
        remote = np.stack((np.zeros_like(age), np.zeros_like(age), age), axis=2) if mode == "age" else np.stack((cache["q"][rows], cache["valid"][rows], age), axis=2)
        output = np.concatenate((output, remote), axis=2)
    return output.astype(np.int8, copy=False)


def rule_predictions(context: dict[str, Any], anchors: object, peers: object, global_start: int, packets: object | None = None) -> dict[str, np.ndarray]:
    """Return legal hold/direct rules, preferring a strictly newer valid peer payload."""
    rows = np.asarray(anchors); nodes = int(context["nodes"]); ticks = int(context["ticks"])
    if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= ticks): raise ValueError("invalid anchors")
    own_q, own_v, own_tick = context["last_q"][rows], context["last_valid"][rows], context["last_tick"][rows]
    if context.get('global_start') != global_start:raise ValueError('context partition mismatch')
    hold = np.where(own_v == 127, own_q, 59).astype(np.int8)
    if packets is None: raise ValueError("direct prediction requires a packet transcript")
    cache = _packet_cache(context, packets, ticks, nodes, global_start)
    # Full acquisition timestamps, not clipped feature ages, decide the control.
    use_peer = (cache["valid"][rows] == 127) & ((own_tick < 0) | (cache["tick"][rows] > own_tick))
    direct = np.where(use_peer, cache["q"][rows], hold).astype(np.int8)
    return {"hold": hold, "direct": direct}
