"""Causal paid-report history features for the fixed three-node K=2 baseline."""
from __future__ import annotations

import numpy as np


_TICKS = 180


def _labels(value, shape, name):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in "iu" or np.any((value < 0) | (value > 2)):
        raise ValueError(f"{name} must contain integer labels 0..2 with shape {shape}")
    return value


def report_history_features(hard, mask, delays, *, value_history=True):
    """Return causal latest/previous paid-report features at each scoring close.

    A report selected at tick ``t`` arrives at close ``t + 1 + delay``.  Thus
    each row contains only reports available at its own scoring close.
    """
    hard = _labels(hard, (_TICKS, 3), "hard")
    mask = np.asarray(mask)
    if mask.shape != hard.shape or mask.dtype != bool or not np.all(mask.sum(axis=1) == 2):
        raise ValueError("mask must be bool with shape (180, 3) and row quota two")
    delays = np.asarray(delays)
    if delays.shape != (3,) or delays.dtype.kind not in "iu" or np.any((delays < 0) | (delays > 1)):
        raise ValueError("delays must be integer 0/1 with shape (3,)")
    if not isinstance(value_history, (bool, np.bool_)):
        raise ValueError("value_history must be bool")

    features = np.zeros((_TICKS, 30), dtype=np.float64)
    latest_trace = np.full((_TICKS, 3), -1, dtype=np.int16)
    previous_trace = np.full((_TICKS, 3), -1, dtype=np.int16)
    assimilations = np.zeros((_TICKS, 3), dtype=bool)
    latest = np.full(3, -1, dtype=np.int16)
    previous = np.full(3, -1, dtype=np.int16)
    arrivals = {}
    delivered = 0
    for tick in range(_TICKS):
        for node in np.flatnonzero(mask[tick]):
            due = tick + 1 + int(delays[node])
            arrivals.setdefault(due, []).append((int(node), tick))
        for node, source in arrivals.pop(tick + 1, []):
            previous[node] = latest[node]
            latest[node] = source
            assimilations[tick, node] = True
            delivered += 1
        latest_trace[tick] = latest
        previous_trace[tick] = previous
        for node in range(3):
            offset = 10 * node
            if latest[node] >= 0:
                features[tick, offset + int(hard[latest[node], node])] = 1.0
                features[tick, offset + 6] = (tick - latest[node]) / _TICKS
                features[tick, offset + 8] = 1.0
            if previous[node] >= 0:
                if value_history:
                    features[tick, offset + 3 + int(hard[previous[node], node])] = 1.0
                features[tick, offset + 7] = (tick - previous[node]) / _TICKS
                features[tick, offset + 9] = 1.0
    selected = int(mask.sum())
    return {"features": features, "latest_source_tick": latest_trace,
            "previous_source_tick": previous_trace, "assimilations": assimilations,
            "counts": {"selected": selected, "delivered": delivered,
                       "pending": selected - delivered}}


__all__ = ["report_history_features"]
