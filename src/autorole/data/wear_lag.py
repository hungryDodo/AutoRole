"""Source-free integer RMS lag representation for canonical WEAR snapshots."""
from __future__ import annotations

from autorole.data.wear_logical import round_div_half_away
from autorole.data.wear_temporal_bins import _decode
from autorole.data.wear_waveform import COST_FIELDS as _VIEW_COST_FIELDS, views_from_snapshot

import numpy as np

LAGS = (10, 20, 30, 40, 50)
FAMILIES = ("CHRONOLOGICAL", "SORTED_VALUES", "BASE_PADDED")
COST_FIELDS = _VIEW_COST_FIELDS + (
    "common_reads", "common_accumulations", "common_multiplications", "common_quotients", "common_range_comparisons", "pair_mask_reads", "pair_predicates", "pair_count_additions", "pair_axis_reads", "pair_subtractions", "pair_squares", "pair_sum_additions", "rms_normalizer_quotients", "rms_normalizer_multiplications", "isqrt_steps", "isqrt_squares", "isqrt_comparisons", "threshold_multiplications", "threshold_comparisons", "round_increments", "support_work", "joint_byte_stores", "selected_byte_stores", "base_zero_stores", "input_byte_reads", "state_byte_writes",
)


def _new_cost(view_cost):
    cost = {field: 0 for field in COST_FIELDS}; cost.update(view_cost)
    cost["input_byte_reads"] = 402
    return cost


def _root(value, cost):
    root = 0
    for bit in range(6, -1, -1):
        candidate = root | (1 << bit)
        cost["isqrt_steps"] += 1; cost["isqrt_squares"] += 1; cost["isqrt_comparisons"] += 1
        if candidate * candidate <= value: root = candidate
    return root


def _common(chronological, cost):
    """Direct q18 common subset; intentionally excludes total variation."""
    sums = [0, 0, 0]; abs_sums = [0, 0, 0]; squares = [0, 0, 0]
    minima = [127, 127, 127]; maxima = [-127, -127, -127]
    n = 0; first = last = 0
    cost["common_reads"] += 100
    for index, triple in enumerate(chronological):
        if triple is None:
            continue
        if not n:
            first = index
        last = index; n += 1
        cost["common_accumulations"] += 1
        for axis, value in enumerate(triple):
            sums[axis] += value; abs_sums[axis] += abs(value); squares[axis] += value * value
            minima[axis] = min(minima[axis], value); maxima[axis] = max(maxima[axis], value)
            cost["common_reads"] += 1; cost["common_accumulations"] += 3
            cost["common_multiplications"] += 1; cost["common_range_comparisons"] += 2
    if not n:
        return [0] * 12 + [0, 127, 0]
    common = []
    common.extend(round_div_half_away(value, n) for value in sums)
    common.extend(round_div_half_away(value, n) for value in abs_sums)
    common.extend(round_div_half_away(value, 127 * n) for value in squares)
    common.extend(round_div_half_away(upper - lower, 2) for lower, upper in zip(minima, maxima))
    common.extend((round_div_half_away(127 * n, 100),
                   round_div_half_away(127 * (99 - last), 99),
                   round_div_half_away(127 * (last - first), 99)))
    cost["common_multiplications"] += 6; cost["common_quotients"] += 15
    return common


def _rms(view, lag, cost):
    total = count = 0
    for index in range(lag, 100):
        cost["pair_mask_reads"] += 2; cost["pair_predicates"] += 1
        if view[index, 3] == 0 or view[index-lag, 3] == 0: continue
        count += 1; cost["pair_count_additions"] += 1
        for axis in range(3):
            delta = int(view[index, axis]) - int(view[index-lag, axis])
            total += delta * delta
            cost["pair_axis_reads"] += 2; cost["pair_subtractions"] += 1; cost["pair_squares"] += 1; cost["pair_sum_additions"] += 1
    if not count: return 0, 0
    quotient = total // (12 * count)
    cost["rms_normalizer_multiplications"] += 1; cost["rms_normalizer_quotients"] += 1
    root = _root(quotient, cost)
    factor = 2 * root + 1
    threshold = 3 * count * factor * factor
    cost["threshold_multiplications"] += 4; cost["threshold_comparisons"] += 1
    if total >= threshold: root += 1; cost["round_increments"] += 1
    return root, count


def _support(count, lag, cost):
    cost["support_work"] += 1
    return 0 if not count else (2 * 127 * count + (100-lag)) // (2 * (100-lag))


def pack_from_snapshot(snapshot):
    """Return the always-paid joint 30-byte representation and semantic costs."""
    _, chronological = _decode(snapshot)
    chrono, sorted_values, view_cost = views_from_snapshot(snapshot)
    cost = _new_cost(view_cost); common = _common(chronological, cost)
    chronological_pairs = [_rms(chrono, lag, cost) for lag in LAGS]
    sorted_pairs = [_rms(sorted_values, lag, cost) for lag in LAGS]
    payload = np.asarray(common + [item[0] for item in chronological_pairs] + [item[0] for item in sorted_pairs] + [_support(item[1], lag, cost) for item, lag in zip(chronological_pairs, LAGS)], dtype=np.int8)
    assert payload.shape == (30,)
    cost["joint_byte_stores"] = 30
    return payload, cost


def features_from_snapshot(snapshot, family):
    """Return exactly one 25-byte family payload; both RMS views remain paid."""
    if family not in FAMILIES: raise ValueError("family must be CHRONOLOGICAL, SORTED_VALUES, or BASE_PADDED")
    joint, cost = pack_from_snapshot(snapshot)
    if family == "CHRONOLOGICAL": selected = np.concatenate((joint[:15], joint[15:20], joint[25:]))
    elif family == "SORTED_VALUES": selected = np.concatenate((joint[:15], joint[20:25], joint[25:]))
    else:
        selected = np.concatenate((joint[:15], np.zeros(5, dtype=np.int8), joint[25:])); cost["base_zero_stores"] = 5
    cost["selected_byte_stores"] = 25
    return selected.astype(np.int8, copy=False), cost


__all__ = ["COST_FIELDS", "FAMILIES", "LAGS", "features_from_snapshot", "pack_from_snapshot"]
