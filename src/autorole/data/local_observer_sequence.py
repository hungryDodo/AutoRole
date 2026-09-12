"""Causal observer snapshots and within-phase sequence-window selection.

The caller splits raw episodes before preprocessing and supplies one phase here.
This module neither fits normalization nor exposes labels to feature construction.
Receipt masks are actual consumed information, not geometric radio measurements.
"""
from __future__ import annotations

from numbers import Integral
import numpy as np

from .local_receipt_history import LocalReceiptHistory, LocalReceiptSnapshot


def observer_snapshots(values: np.ndarray, sensed: np.ndarray, received: np.ndarray,
                       *, observer: int, max_sources: int) -> tuple[LocalReceiptSnapshot, ...]:
    """Return one observer's causal features from a single already-split phase.

    values: [time, node, channel]; sensed/received: boolean [time, node].
    A received payload must have been sensed at the same step. The observer's
    own report is represented by own-current fields, not a duplicate peer token.
    Unsensed and undelivered cells are never inspected for finite values.
    At time zero there is no privileged global bootstrap: supplied sensing and
    receipt masks still apply. Starting a new call resets all local history.
    """
    source, sensing, delivery = np.asarray(values), np.asarray(sensed), np.asarray(received)
    if (source.ndim != 3 or min(source.shape) < 1 or np.iscomplexobj(source)
            or not np.issubdtype(source.dtype, np.number)):
        raise ValueError('values must be a nonempty real [time,node,channel] array')
    if (sensing.shape != source.shape[:2] or delivery.shape != sensing.shape
            or sensing.dtype != bool or delivery.dtype != bool):
        raise ValueError('sensed and received must be aligned boolean masks')
    if np.any(delivery & ~sensing):
        raise ValueError('cannot receive a currently unsensed sample')
    if (not isinstance(observer, Integral) or isinstance(observer, (bool, np.bool_))
            or not 0 <= observer < source.shape[1]):
        raise ValueError('invalid observer')
    history = LocalReceiptHistory(source.shape[-1], max_sources)
    snapshots = []
    for step in range(len(source)):
        own = source[step, observer] if sensing[step, observer] else None
        peers = [int(node) for node in np.flatnonzero(delivery[step]) if node != observer]
        snapshots.append(history.advance(step, own,
            [(node, source[step, node]) for node in peers]))
    return tuple(snapshots)


def sample_window_starts(length: int, *, burnin: int, loss_steps: int,
                         count: int, seed: int) -> np.ndarray:
    """Uniform starts with replacement; no wraparound or cross-phase windows.

    Each sample covers [start,start+burnin) for state warm-up and then loss_steps
    consecutive supervised steps. A consumer starts the GRU at zero for each
    sampled window; it must not shuffle time within that window. This truncated
    training state is not equivalent to full-history evaluation state.
    """
    for name, value in [('length', length), ('burnin', burnin), ('loss_steps', loss_steps),
                        ('count', count), ('seed', seed)]:
        if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    if length < 1 or loss_steps < 1 or count < 1 or burnin + loss_steps > length:
        raise ValueError('window must contain loss steps and fit entirely inside one phase')
    return np.random.default_rng(seed).integers(0, length - burnin - loss_steps + 1, size=count)
