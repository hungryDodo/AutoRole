"""Source-free reference for the prospective three-cache CASAS capture bound.

This deliberately has no imports from ``autorole``.  A capture at bin ``t``
replaces the selected cache entries with the dense codes for that bin before
the onset loss is assessed.  DP values are indexed by the cache at the *start*
of a bin and therefore make an optimistic, noncausal choice after seeing that
bin's dense codes.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np


NODES = 3
DEFAULT_CLASSES = 11


def plurality3(codes: object, *, classes: int = DEFAULT_CLASSES):
    """Return the plurality of three cached codes; all-distinct ties use low code."""
    x = np.asarray(codes, dtype=np.int64)
    if x.shape[-1:] != (NODES,) or classes < 1 or np.any(x < 0) or np.any(x >= classes):
        raise ValueError("codes must end in three values in the class range")
    a, b, c = x[..., 0], x[..., 1], x[..., 2]
    return np.where(a == b, a, np.where(a == c, a, np.where(b == c, b, np.minimum(a, np.minimum(b, c))))).astype(np.int64)


def masks_exactly_k(k: int, *, n: int = NODES) -> tuple[tuple[bool, ...], ...]:
    """Enumerate fixed-cardinality capture masks in lexicographic node order."""
    if not isinstance(k, (int, np.integer)) or not isinstance(n, (int, np.integer)) or n < 1 or not 0 <= k <= n:
        raise ValueError("require 0 <= k <= positive n")
    return tuple(tuple(i in chosen for i in range(n)) for chosen in combinations(range(n), int(k)))


def schedules_exactly_k(k: int, *, max_period: int = 3) -> tuple[np.ndarray, ...]:
    """Return periods 1..max_period, then lexicographic mask schedules within each.

    For three nodes, ``k=2``, and ``max_period=3`` this has 3+9+27 = 39
    entries, including the period-two alternating oldest-policy masks.
    """
    if not isinstance(max_period, (int, np.integer)) or not 1 <= int(max_period) <= 3:
        raise ValueError("max_period must be 1, 2, or 3")
    masks = masks_exactly_k(k)
    return tuple(np.asarray(rows, dtype=bool) for period in range(1, int(max_period) + 1)
                 for rows in product(masks, repeat=period))


def _inputs(current_codes: object, onset: object, labels: object, initial_codes: object,
            classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes = np.asarray(current_codes, dtype=np.int64)
    event = np.asarray(onset, dtype=bool)
    y = np.asarray(labels, dtype=np.int64)
    initial = np.asarray(initial_codes, dtype=np.int64)
    if classes < 1 or codes.ndim != 2 or codes.shape[1:] != (NODES,):
        raise ValueError("current_codes must have shape (H, 3)")
    if event.shape != (len(codes),) or y.shape != (len(codes),) or initial.shape != (NODES,):
        raise ValueError("onset, labels, and initial_codes have inconsistent shapes")
    if np.any(codes < 0) or np.any(codes >= classes) or np.any(initial < 0) or np.any(initial >= classes):
        raise ValueError("cache codes are outside the class range")
    # Non-onset labels are deliberately opaque (the native stream uses -1).
    if np.any(y[event] < 0) or np.any(y[event] >= classes):
        raise ValueError("onset labels are outside the class range")
    return codes, event, y, initial


def _schedule(schedule: object, k: int) -> np.ndarray:
    out = np.asarray(schedule, dtype=bool)
    if out.ndim != 2 or out.shape[0] not in (1, 2, 3) or out.shape[1:] != (NODES,) or np.any(out.sum(axis=1) != k):
        raise ValueError("action_schedule must have period 1, 2, or 3 and exactly k selected nodes per row")
    return out


def replay_policy(current_codes: object, onset: object, labels: object, initial_codes: object, *,
                  k: int, action_schedule: object | None = None, oldest: bool = False,
                  classes: int = DEFAULT_CLASSES) -> dict[str, np.ndarray]:
    """Replay a period-1/2/3 schedule or direct oldest-acquisition-age policy.

    The returned ``ages`` are the start-bin ages.  Under ``oldest=True``, the
    highest ages are selected (lower node index breaks a tie); selected entries
    become age zero and every other entry increments at the end of the bin.
    """
    codes, event, y, cache = _inputs(current_codes, onset, labels, initial_codes, classes)
    if not isinstance(k, (int, np.integer)) or not 0 <= int(k) <= NODES or (action_schedule is None) != oldest:
        raise ValueError("supply exactly one policy and 0 <= k <= 3")
    schedule = None if oldest else _schedule(action_schedule, int(k))
    h = len(codes); actions = np.zeros((h, NODES), bool); cached = np.empty((h, NODES), np.int64)
    predictions = np.empty(h, np.int64); losses = np.zeros(h, np.int32); ages = np.empty((h, NODES), np.int64)
    age = np.zeros(NODES, np.int64)
    for t in range(h):
        ages[t] = age
        if oldest:
            order = np.lexsort((np.arange(NODES), -age))
            actions[t, order[:int(k)]] = True
        else:
            actions[t] = schedule[t % len(schedule)]  # type: ignore[arg-type]
        cache = np.where(actions[t], codes[t], cache)
        cached[t] = cache
        predictions[t] = plurality3(cache, classes=classes)
        losses[t] = int(event[t] and predictions[t] != y[t])
        age = np.where(actions[t], 0, age + 1)
    return {"actions": actions, "cache": cached, "ages": ages, "predictions": predictions,
            "losses": losses, "total_loss": np.asarray(losses.sum(), dtype=np.int32)}


def _eliminated_value(next_value: np.ndarray, dense: np.ndarray, mask: tuple[bool, ...]) -> np.ndarray:
    """Broadcast the successor tensor after eliminating selected cache axes."""
    shape = next_value.shape
    if mask == (False, False, False):
        return next_value
    index = tuple(int(dense[i]) if mask[i] else slice(None) for i in range(NODES))
    kept = next_value[index]
    # Insert singleton dimensions at eliminated axes, then broadcast to C^3.
    for axis, selected in enumerate(mask):
        if selected:
            kept = np.expand_dims(kept, axis=axis)
    return np.broadcast_to(kept, shape)


def optimistic_values(current_codes: object, onset: object, labels: object, *, k: int,
                      classes: int = DEFAULT_CLASSES, checkpoint_stride: int = 256) -> dict[int, np.ndarray]:
    """Exact noncausal finite-state capture DP, checkpointed as flattened int32 C^3 tensors.

    A value at ``t`` is the remaining onset error beginning with a cache state
    before the action at bin ``t``.  Terminal values at ``H`` are zero.
    """
    codes, event, y, _ = _inputs(current_codes, onset, labels, np.zeros(NODES, np.int64), classes)
    if not isinstance(k, (int, np.integer)) or not 0 <= int(k) <= NODES or checkpoint_stride < 1:
        raise ValueError("require 0 <= k <= 3 and positive checkpoint_stride")
    masks = masks_exactly_k(int(k)); grid = np.indices((classes, classes, classes), dtype=np.int64)
    value = np.zeros((classes, classes, classes), dtype=np.int32)
    checkpoints: dict[int, np.ndarray] = {len(codes): value.ravel().copy()}
    for t in range(len(codes) - 1, -1, -1):
        candidates = []
        for mask in masks:
            successor = _eliminated_value(value, codes[t], mask)
            state = tuple(np.full_like(grid[0], codes[t, i]) if mask[i] else grid[i] for i in range(NODES))
            if event[t]:
                candidates.append(successor + (plurality3(np.stack(state, axis=-1), classes=classes) != y[t]))
            else:
                candidates.append(successor)
        value = np.minimum.reduce(candidates).astype(np.int32, copy=False)
        if t % checkpoint_stride == 0:
            checkpoints[t] = value.ravel().copy()
    return dict(sorted(checkpoints.items()))


# Short aliases keep comparison drivers readable without importing a producer.
replay = replay_policy
backward_values = optimistic_values

__all__ = ["DEFAULT_CLASSES", "NODES", "plurality3", "masks_exactly_k", "schedules_exactly_k", "replay_policy", "optimistic_values",
           "replay", "backward_values"]
