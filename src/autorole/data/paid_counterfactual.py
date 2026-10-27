"""Fixed-action causal replay for diagnostic counterfactuals, not a deployable selector."""
from __future__ import annotations

import numpy as np


def _validate(posteriors, action_mask, delays, prior):
    posteriors = np.asarray(posteriors, dtype=np.float64)
    action_mask = np.asarray(action_mask)
    delays = np.asarray(delays)
    prior = np.asarray(prior, dtype=np.float64)
    if (posteriors.ndim != 3 or posteriors.shape[1:] != (3, 3) or not 0 < len(posteriors) <= 32767
            or not np.isfinite(posteriors).all() or np.any((posteriors < 0) | (posteriors > 1))
            or not np.allclose(posteriors.sum(axis=2), 1., atol=1e-6, rtol=0)):
        raise ValueError("posteriors must be finite [T, 3, 3] probability rows")
    if action_mask.shape != (len(posteriors), 3) or action_mask.dtype != bool:
        raise ValueError("action_mask must be bool [T, 3]")
    counts = action_mask.sum(axis=1)
    if not np.all(counts == counts[0]) or int(counts[0]) not in (1, 2):
        raise ValueError("fixed clamped actions require a constant K of one or two")
    if delays.shape != (3,) or delays.dtype.kind not in "iu" or np.any((delays < 0) | (delays > 1)):
        raise ValueError("delays must be three integer values in {0, 1}")
    if prior.shape != (3,) or not np.isfinite(prior).all() or np.any(prior < 0) or prior.sum() <= 0:
        raise ValueError("prior must be finite nonnegative three-class values")
    return posteriors / posteriors.sum(axis=2, keepdims=True), action_mask, delays, prior / prior.sum()


def replay_actions(posteriors, action_mask, delays, prior):
    """Replay delayed paid packets under fixed actions without invoking any selector."""
    posteriors, action_mask, delays, prior = _validate(posteriors, action_mask, delays, prior)
    ticks = len(posteriors); prediction = np.empty(ticks, dtype=np.uint8); readout = np.empty((ticks, 3), dtype=np.float64)
    cache_trace = np.full((ticks, 3), -1, dtype=np.int16); latest_tick = np.full(3, -1, dtype=np.int16); latest = np.zeros((3, 3), dtype=np.float64)
    pending = {}; delivered = 0

    def deliver(epoch):
        nonlocal delivered
        for node, source, value in pending.pop(epoch, []):
            delivered += 1
            if source > latest_tick[node]:
                latest_tick[node] = source; latest[node] = value

    previous = np.zeros(3, dtype=bool); changes = change_epochs = 0
    for tick in range(ticks):
        deliver(tick)
        selected = np.flatnonzero(action_mask[tick])
        changed = int(np.count_nonzero(action_mask[tick] != previous)); changes += changed; change_epochs += bool(changed); previous = action_mask[tick]
        for node in selected:
            pending.setdefault(tick + 1 + int(delays[node]), []).append((int(node), tick, posteriors[tick, node].copy()))
        deadline = tick + 1; deliver(deadline)
        valid = latest_tick >= 0
        if valid.any():
            age = deadline - (latest_tick[valid].astype(np.int64) + 1)
            readout[tick] = np.average(latest[valid], axis=0, weights=1.0 / (1.0 + age))
        else:
            readout[tick] = prior
        prediction[tick] = np.argmax(readout[tick]); cache_trace[tick] = latest_tick
    selected_windows = int(action_mask.sum())
    return {"predictions": prediction, "readout": readout, "cache_source_tick": cache_trace,
            "cost": {"delivered_reports": delivered, "pending_reports": selected_windows - delivered,
                     "selected_windows": selected_windows, "membershipchanges": changes, "maskchange_epochs": change_epochs},
            "scope": "fixed clamped action diagnostic; not a deployable policy or selector"}


__all__ = ["replay_actions"]
