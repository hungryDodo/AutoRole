"""Fixed current-code capture instrument and finite-state opportunity relaxation.

The policy gets a clock and a cache. Only its selected parcels cross the capture
callback. Dense potential codes and private targets belong to the evaluator.
"""
from itertools import combinations, product
import re
from pathlib import Path

import numpy as np


def integer_headers(model_path, frontend_path):
    """Read the authenticated historical integer export, without refitting it."""
    model, front = Path(model_path).read_text(), Path(frontend_path).read_text()
    if '#define FRONTEND_USE_HISTORY 0' not in front:
        raise ValueError('current-only export required')
    def integers(text):
        return np.array([int(x) for x in re.findall(r'-?\d+', text)], np.int64)
    weights = integers(model.split('MODEL_WEIGHTS[', 1)[1].split('= {', 1)[1].split(';', 1)[0]).reshape(11, 37)
    bias = integers(model.split('MODEL_BIAS[', 1)[1].split('= {', 1)[1].split(';', 1)[0])
    luts = [integers(re.search(r'INPUT_LUT_%d\[\d+\] = \{([^}]+)\}' % d, front).group(1)) for d in range(37)]
    if np.any(abs(weights) > 127) or bias.shape != (11,) or sum(map(len, luts)) != 2236:
        raise ValueError('export shape/domain')
    if np.any(abs(bias) + 127 * abs(weights).sum(axis=1) > np.iinfo(np.int32).max):
        raise ValueError('accumulator overflow')
    if any(np.any(abs(x) > 127) for x in luts):
        raise ValueError('input domain')
    return weights.astype(np.int8), bias.astype(np.int32), [x.astype(np.int8) for x in luts]


def encode(on, off, nodes, bank):
    """Encode exactly the supplied current parcels; no temporal state exists."""
    weights, bias, luts = bank
    on, off, nodes = (np.asarray(x) for x in (on, off, nodes))
    if on.shape != off.shape or nodes.shape != on.shape or on.ndim != 1:
        raise ValueError('parcel vector shapes')
    if any(x.dtype.kind not in 'iu' for x in (on, off, nodes)) or np.any(on < 0) or np.any(off < 0) or np.any(on > 65535) or np.any(off > 65535) or np.any(nodes >= 31) or np.any(nodes < 0):
        raise ValueError('parcel domain')
    q = np.empty((len(on), 37), np.int8)
    q[:, 0], q[:, 1] = luts[0][np.minimum(on, 31)], luts[1][np.minimum(off, 31)]
    for d in range(2, 6):
        q[:, d] = luts[d][0]
    for j in range(31):
        q[:, 6+j] = luts[6+j][(nodes == j).astype(np.int8)]
    acc = q.astype(np.int32) @ weights.T.astype(np.int32) + bias
    return np.argmax(acc, axis=1).astype(np.uint8), acc


def vote(cache):
    cache = np.asarray(cache)
    if cache.ndim < 1 or cache.shape[-1] != 3:
        raise ValueError('three codes required')
    a, b, c = np.moveaxis(cache, -1, 0)
    return np.where((a == b) | (a == c), a, np.where(b == c, b, np.minimum(np.minimum(a, b), c)))


def masks(k):
    if type(k) is not int or not 0 <= k <= 3:
        raise ValueError('K in [0,3]')
    return tuple(tuple(c) for c in combinations(range(3), k))


def schedules(k):
    return tuple(s for period in (1, 2, 3) for s in product(range(len(masks(k))), repeat=period))


def direct_actions(ticks, k):
    age = np.zeros(3, np.int32)
    out = np.zeros((ticks, 3), bool)
    for t in range(ticks):
        chosen = sorted(range(3), key=lambda j: (-int(age[j]), j))[:k]
        out[t, chosen] = True
        age += 1
        age[chosen] = 0
    return out


def compiled_actions(ticks, k):
    out = np.zeros((ticks, 3), bool)
    t = np.arange(ticks)
    if k == 1:
        out[t, t % 3] = True
    elif k == 2:
        out[:, 0] = True
        out[t, 1 + t % 2] = True
    elif k == 3:
        out[:] = True
    elif k != 0:
        raise ValueError('K')
    return out


def scheduled_actions(ticks, k, schedule):
    legal = masks(k)
    return np.array([[j in legal[schedule[t % len(schedule)]] for j in range(3)] for t in range(ticks)], bool)


def replay(current, actions, initial):
    """Vectorized independent per-coordinate last-delivery cache replay."""
    current, actions = np.asarray(current), np.asarray(actions)
    if current.ndim != 2 or current.shape[1] != 3 or actions.shape != current.shape or actions.dtype != bool:
        raise ValueError('capture trace')
    tick = np.arange(len(current))
    cache = np.empty_like(current)
    for j in range(3):
        last = np.maximum.accumulate(np.where(actions[:, j], tick, -1))
        cache[:, j] = np.where(last < 0, initial[j], current[np.maximum(last, 0), j])
    return vote(cache), cache


def causal_replay(ticks, k, initial, capture):
    """Oldest-age actor; capture(t, chosen) alone can expose current parcels."""
    age = [0, 0, 0]
    cache = np.array(initial, np.uint8)
    actions = np.zeros((ticks, 3), bool)
    caches = np.empty((ticks, 3), np.uint8)
    for t in range(ticks):
        chosen = sorted(range(3), key=lambda j: (-age[j], j))[:k]
        actions[t, chosen] = True
        got = np.asarray(capture(t, tuple(chosen)))
        if got.shape != (k,) or np.any(got > 10):
            raise ValueError('capture result')
        cache[chosen] = got
        age = [0 if j in chosen else age[j]+1 for j in range(3)]
        caches[t] = cache
    return vote(caches), caches, actions


def bound(current, targets, scored, k, classes=11, stride=256):
    """Exact noncausal minimum mistakes for this forced-update fixed decoder."""
    current, targets, scored = map(np.asarray, (current, targets, scored))
    if current.shape != (len(targets), 3) or scored.shape != targets.shape or scored.dtype != bool or np.any(current >= classes) or np.any(current < 0) or np.any(targets[scored] >= classes) or np.any(targets[scored] < 0):
        raise ValueError('bound domain')
    states = np.array(list(product(range(classes), repeat=3)), np.int16)
    predictions = vote(states)
    powers = np.array([classes**2, classes, 1], np.int32)
    ids = np.arange(classes**3, dtype=np.int32)
    # Replacing selected digits is an exact map over the full cache state set.
    keep = [(ids - states[:, m] @ powers[list(m)] if m else ids) for m in masks(k)]
    value = np.zeros(classes**3, np.int32)
    checkpoints = {len(current): value.copy()}
    for t in range(len(current)-1, -1, -1):
        nxt = value + (predictions != targets[t]) * int(scored[t])
        candidates = [nxt[base + int(current[t, list(m)] @ powers[list(m)])] for base, m in zip(keep, masks(k))]
        value = np.minimum.reduce(candidates)
        if t % stride == 0:
            checkpoints[t] = value.copy()
    return checkpoints


def costs(actions, on, off, direct=False):
    ticks, captures = len(actions), int(actions.sum())
    events = int((np.asarray(on, np.int64) + off)[actions].sum())
    return dict(ticks=ticks, capture_attempts=captures, exposure_node_seconds=10*captures,
                native_event_counter_increments=events, counter_resets=2*captures,
                encoder_calls=captures, encoder_MACs=407*captures, LUT_lookups=37*captures,
                report_TX_bytes=2*captures, report_RX_bytes=2*captures,
                mask_gateway_TX_bytes=ticks, mask_nodes_RX_bytes=3*ticks,
                precompiled_mask_TX_RX_bytes=0, cache_writes=captures,
                cache_reads=3*ticks, readout_calls=ticks,
                age_increments=3*ticks if direct else 0, age_resets=captures if direct else 0,
                model_payload_bytes_per_node=2687, source_counter_bytes_per_node=4,
                gateway_cache_bytes=3, direct_age_bytes=6 if direct else 0)
