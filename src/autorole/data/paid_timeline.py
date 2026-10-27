"""Causal paid-report timeline simulator; a policy screen, not a physical claim."""
from __future__ import annotations

import math

import numpy as np


_NODES = 3


def _probabilities(value, count):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (count, 3) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)) or not np.allclose(value.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("provider must return finite [K, 3] posterior rows summing to one")
    return value / value.sum(axis=1, keepdims=True)  # Receiver normalization of float32-wire posteriors.


def _validated(ticks, budget, delays, policy, subset, prior):
    if not isinstance(ticks, int) or not 0 < ticks <= 32767 or not isinstance(budget, int) or budget not in (1, 2, 3):
        raise ValueError("ticks must be in [1, 32767] and budget must be 1, 2, or 3")
    delays = np.asarray(delays)
    if delays.shape != (3,) or delays.dtype.kind not in "iu" or np.any((delays < 0) | (delays > 1)):
        raise ValueError("delays must be three integer values in {0, 1}")
    if policy not in {"history_confidence", "value_cut", "static"}:
        raise ValueError("unknown policy")
    prior = np.asarray(prior, dtype=np.float64)
    if prior.shape != (3,) or not np.isfinite(prior).all() or np.any(prior < 0) or prior.sum() <= 0:
        raise ValueError("prior must be a nonnegative finite three-class vector")
    prior = prior / prior.sum()
    if policy == "static":
        if subset is None or len(subset) != budget or len(set(subset)) != budget or any(not isinstance(i, (int, np.integer)) or i not in range(3) for i in subset):
            raise ValueError("static policy requires a unique K-node subset")
        subset = tuple(sorted(int(i) for i in subset))
    elif subset is not None:
        raise ValueError("subset is only valid for static policy")
    return delays.astype(np.int16), prior, subset


def simulate(provider, ticks, budget, delays, policy="history_confidence", subset=None, prior=(1 / 3, 1 / 3, 1 / 3)):
    """Run a three-node causal policy with charged selected reports and delayed caches."""
    if not callable(provider):
        raise ValueError("provider must be callable")
    delays, prior, subset = _validated(ticks, budget, delays, policy, subset, prior)
    bootstrap = math.ceil(_NODES / budget)
    masks = np.zeros((ticks, 3), dtype=bool); predictions = np.empty(ticks, dtype=np.uint8)
    readout = np.empty((ticks, 3), dtype=np.float64); cache_ticks = np.full((ticks, 3), -1, dtype=np.int16)
    decision_ticks = np.full((ticks, 3), -1, dtype=np.int16); count_snapshots = np.zeros((ticks, 3), dtype=np.int16)
    confidence = np.empty((ticks, 3), dtype=np.float64)
    latest_tick = np.full(3, -1, dtype=np.int16); latest = np.zeros((3, 3), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int32); pending = {}
    delivered = 0; previous = np.zeros(3, dtype=bool); changes = change_epochs = 0

    def deliver(epoch):
        nonlocal delivered
        for source, source_tick, posterior in pending.pop(epoch, []):
            delivered += 1
            if source_tick > latest_tick[source]:
                latest_tick[source] = source_tick; latest[source] = posterior

    for tick in range(ticks):
        deliver(tick)
        decision_ticks[tick] = latest_tick
        if policy == "static":
            selected = list(subset); confidence[tick] = 1 / 3
        elif tick < bootstrap:
            selected = sorted((tick * budget + offset) % _NODES for offset in range(budget))
            confidence[tick] = 1 / 3
        else:
            exploration = np.sqrt(2.0 * np.log(tick + 1) / (1.0 + counts))
            base = np.array([latest[node].max() if latest_tick[node] >= 0 else 1 / 3 for node in range(3)])
            if policy == "value_cut":
                base.fill(1 / 3); confidence[tick] = 1 / 3
            else:
                confidence[tick] = base
            selected = sorted(sorted(range(3), key=lambda node: (-float(base[node] + exploration[node]), node))[:budget])
        mask = np.zeros(3, dtype=bool); mask[selected] = True; masks[tick] = mask
        changed = int(np.count_nonzero(mask != previous)); changes += changed
        if changed: change_epochs += 1
        previous = mask; counts[selected] += 1; count_snapshots[tick] = counts
        posteriors = _probabilities(provider(tick, tuple(selected)), budget)
        for row, node in enumerate(selected):
            pending.setdefault(tick + 1 + int(delays[node]), []).append((node, tick, posteriors[row].copy()))
        deadline = tick + 1; deliver(deadline)
        valid = latest_tick >= 0
        if valid.any():
            age = deadline - (latest_tick[valid].astype(np.int64) + 1)
            weights = 1.0 / (1.0 + age)
            readout[tick] = np.average(latest[valid], axis=0, weights=weights)
        else:
            readout[tick] = prior
        predictions[tick] = np.argmax(readout[tick])
        cache_ticks[tick] = latest_tick
    selected_windows = int(masks.sum())
    return {"action_mask": masks, "predictions": predictions, "readout": readout, "cache_source_tick": cache_ticks,
            "decision_cache_source_tick": decision_ticks, "selection_count_snapshots": count_snapshots,
            "selection_counts": counts, "decision_confidence": confidence,
            "cost": {"selected_windows": selected_windows, "unique_reports_delivered_by_lastdeadline": delivered,
                     "pending_reports_at_end": selected_windows - delivered,
                     "membership_state_changes": changes, "membership_mask_change_epochs": change_epochs},
            "scope": "causal paid-report opportunity screen only; no physical, deadline, or timing claim"}


__all__ = ["simulate"]
