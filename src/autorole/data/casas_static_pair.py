"""Deterministic purged static two-node selector for frozen CASAS codes."""
from __future__ import annotations

import numpy as np


def _integer_array(value, name, ndim):
    array = np.asarray(value)
    if array.ndim != ndim or array.dtype.kind not in 'iu' or array.dtype.kind == 'b':
        raise ValueError(name + ' must be an integer array with expected rank')
    return array


def _options(n_classes, day_ticks, n_days, history_ticks):
    values = (n_classes, day_ticks, n_days, history_ticks)
    if (any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0 for value in values)
            or n_classes < 2):
        raise ValueError('n_classes >=2 and positive integer selector options required')
    if n_classes > 256 or history_ticks > day_ticks:
        raise ValueError('unsupported class or history range')
    return tuple(map(int, values))


def fold_probabilities(joint_codes, y, train_mask, *, n_classes=11):
    """Return Laplace-smoothed p(class|joint-code), using train rows only."""
    joint_codes = _integer_array(joint_codes, 'joint_codes', 1)
    y = _integer_array(y, 'y', 1)
    train_mask = np.asarray(train_mask)
    if (len(joint_codes) != len(y) or train_mask.shape != y.shape or train_mask.dtype != bool or
            np.any(joint_codes < 0) or np.any(joint_codes >= 256) or np.any(y < 0)):
        raise ValueError('invalid fold arrays')
    n_classes, _, _, _ = _options(n_classes, 1, 1, 1)
    if np.any(y >= n_classes):
        raise ValueError('label outside fixed vocabulary')
    counts = np.zeros((256, n_classes), dtype=np.int64)
    np.add.at(counts, (joint_codes[train_mask], y[train_mask]), 1)
    probabilities = (counts + 1) / (counts.sum(axis=1, keepdims=True) + n_classes)
    return counts, probabilities


def select_pair(codes, y, ticks, *, n_classes=11, day_ticks=8640, n_days=10, history_ticks=30):
    """Select the lexicographically first minimum-NLL static unordered node pair.

    Every day is held once.  Rows after the held day are purged for the causal
    history horizon; rows before it, including held-day early causal context, stay valid.
    """
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.dtype != np.uint8 or not 2 <= codes.shape[1] <= 31 or np.any(codes > 15):
        raise ValueError('codes must be uint8 [onsets,nodes] with values 0..15 and 2..31 nodes')
    y = _integer_array(y, 'y', 1)
    ticks = _integer_array(ticks, 'ticks', 1)
    n_classes, day_ticks, n_days, history_ticks = _options(n_classes, day_ticks, n_days, history_ticks)
    onsets, nodes = codes.shape
    if onsets == 0 or y.shape != (onsets,) or ticks.shape != (onsets,):
        raise ValueError('codes, y, and ticks must have matching nonempty onset rows')
    if (np.any(y < 0) or np.any(y >= n_classes) or np.any(ticks < 0) or
            np.any(ticks >= day_ticks * n_days) or np.any(ticks[1:] <= ticks[:-1])):
        raise ValueError('labels or sorted unique ticks outside frozen domain')

    held_masks = np.empty((n_days, onsets), dtype=bool)
    train_masks = np.empty_like(held_masks)
    purge = history_ticks - 1
    for day in range(n_days):
        lo, hi = day * day_ticks, (day + 1) * day_ticks
        held = (ticks >= lo) & (ticks < hi)
        train = (~held) & ((ticks < lo) | (ticks >= hi + purge))
        if not held.any() or not train.any():
            raise ValueError('every held day requires nonempty held and purged-train rows')
        held_masks[day], train_masks[day] = held, train

    pairs = np.asarray([(left, right) for left in range(nodes) for right in range(left + 1, nodes)], dtype=np.int16)
    held_nll = np.empty((len(pairs), onsets), dtype=np.float64)
    pooled = np.empty(len(pairs), dtype=np.float64)
    fold_stats = []
    for pair_index, (left, right) in enumerate(pairs):
        joint = (16 * codes[:, left].astype(np.uint16) + codes[:, right]).astype(np.uint8)
        total = 0.0
        for day in range(n_days):
            train, held = train_masks[day], held_masks[day]
            counts, probabilities = fold_probabilities(joint, y, train, n_classes=n_classes)
            values = -np.log(probabilities[joint[held], y[held]])
            held_nll[pair_index, held] = values
            total += float(values.sum())
            fold_stats.append({
                'pair_index': pair_index, 'pair': [int(left), int(right)], 'day': day,
                'train_rows': int(train.sum()), 'held_rows': int(held.sum()),
                'purged_rows': int((~held & ~train).sum()),
                'train_class_counts': counts.sum(axis=0).tolist(),
                'held_class_counts': np.bincount(y[held], minlength=n_classes).tolist(),
                'held_NLLsum': float(values.sum()), 'held_NLLmean': float(values.mean()),
            })
        pooled[pair_index] = total / onsets
    winner_index = int(np.argmin(pooled))
    return {
        'pairs': pairs, 'held_nll': held_nll, 'pooled_NLL': pooled,
        'train_masks': train_masks, 'held_masks': held_masks, 'fold_stats': fold_stats,
        'winner_index': winner_index, 'selected_pair': pairs[winner_index].copy(),
        'n_classes': n_classes, 'day_ticks': day_ticks, 'n_days': n_days,
        'history_ticks': history_ticks, 'purge_ticks_after_held': purge,
        'laplace': 1, 'joint_code_cardinality': 256,
    }


__all__ = ['fold_probabilities', 'select_pair']
