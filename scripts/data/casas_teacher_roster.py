"""Label-free deterministic teacher exposure rosters for five outer-training days."""
from __future__ import annotations

import hashlib

import numpy as np


DAY_TICKS = 8640
_PREFIX = 'autorole-teacher-exposure-v1:'


def _integer_vector(value, name):
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.kind not in 'iu' or array.dtype.kind == 'b':
        raise ValueError(name + ' must be a one-dimensional integer array')
    return array.astype(np.int64, copy=False)


def _days(value):
    days = _integer_vector(value, 'train_days')
    if days.shape != (5,) or np.any(days < 0) or np.any(days > 9) or np.any(days[1:] <= days[:-1]):
        raise ValueError('train_days must be five sorted distinct days in [0, 9]')
    return days


def _hash_order(ids):
    return np.asarray(sorted(ids.tolist(), key=lambda tick: (
        hashlib.sha256((_PREFIX + str(int(tick))).encode('ascii')).digest(), int(tick))), dtype=np.int64)


def select_rosters(scene_ticks, train_days, target_day, *, day_ticks=DAY_TICKS):
    """Select equal target/donor exposure without observing labels or features.

    ``scene_ticks`` must already be limited to the five outer-training days.  The
    donor is the next day in the sorted cyclic training-day roster; all remaining
    three days are common to both teacher streams.
    """
    ticks = _integer_vector(scene_ticks, 'scene_ticks')
    days = _days(train_days)
    if (isinstance(target_day, (bool, np.bool_)) or not isinstance(target_day, (int, np.integer))
            or isinstance(day_ticks, (bool, np.bool_)) or not isinstance(day_ticks, (int, np.integer))
            or int(day_ticks) != DAY_TICKS):
        raise ValueError('target_day/day_ticks')
    target_day = int(target_day)
    if target_day not in days:
        raise ValueError('target_day must belong to train_days')
    if not len(ticks) or np.any(ticks < 0) or np.any(ticks >= 10 * DAY_TICKS) or np.any(ticks[1:] <= ticks[:-1]):
        raise ValueError('scene_ticks must be sorted unique ticks in [0, 86399]')
    tick_days = ticks // DAY_TICKS
    if not np.all(np.isin(tick_days, days)):
        raise ValueError('scene_ticks include an outer-held day')
    day_ids = {int(day): ticks[tick_days == day] for day in days}
    if any(not len(ids) for ids in day_ids.values()):
        raise ValueError('every train day requires eligible ticks')
    target_index = int(np.flatnonzero(days == target_day)[0])
    donor_day = int(days[(target_index + 1) % len(days)])
    target_ids, donor_ids = day_ids[target_day], day_ids[donor_day]
    count_target, count_donor = len(target_ids), len(donor_ids)
    N = min(count_target, count_donor)
    selected_target = np.sort(_hash_order(target_ids)[:N])
    selected_donor = np.sort(_hash_order(donor_ids)[:N])
    common_days = [int(day) for day in days if day not in (target_day, donor_day)]
    common = np.sort(np.concatenate([day_ids[day] for day in common_days]))
    return {
        'common_ids': common,
        'excluded_ids': np.sort(np.concatenate((common, selected_donor))),
        'included_ids': np.sort(np.concatenate((common, selected_target))),
        'selected_target_ids': selected_target,
        'selected_donor_ids': selected_donor,
        'donor_day': donor_day,
        'N': int(N),
        'exposure_fraction': float(N / count_target),
    }


__all__ = ['select_rosters']
