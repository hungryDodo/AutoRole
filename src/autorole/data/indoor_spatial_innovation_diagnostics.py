"""Mask-aware descriptive diagnostics for received innovations.

These summaries are not a p-value, a formal whiteness test, or validation of
the portable bank's measurement-noise proxy.  They deliberately operate in
physical-node and wall-time coordinates, rather than flattening the changing
reported sets or assigning joint-Cholesky coordinates to nodes.
"""
from __future__ import annotations

import json
import numpy as np


_NORMAL_95 = 1.959963984540054


def _validate(standardized, mask, nis, lags, day_steps):
    values = np.asarray(standardized, dtype=float)
    reported = np.asarray(mask)
    joint = np.asarray(nis, dtype=float)
    if (values.ndim != 3 or not all(values.shape) or reported.dtype != bool
            or reported.shape != values.shape[:2] or joint.shape != values.shape[:1] + values.shape[2:]
            or joint.ndim != 2 or not np.isfinite(joint).all() or np.any(joint < 0)
            or not reported.any() or not np.isfinite(values[reported]).all()):
        raise ValueError('invalid innovation diagnostics inputs')
    if not isinstance(day_steps, (int, np.integer)) or isinstance(day_steps, bool) or day_steps <= 0:
        raise ValueError('day_steps must be a positive integer')
    checked = tuple(lags)
    if (not checked or any(not isinstance(lag, (int, np.integer)) or isinstance(lag, bool) or lag <= 0
                           for lag in checked)
            or len(set(checked)) != len(checked)):
        raise ValueError('lags must be unique positive integers')
    return values, reported, joint, tuple(int(lag) for lag in checked)


def _stat(values):
    """JSON-safe marginal moments; an empty support is explicitly null."""
    count = int(len(values))
    if not count:
        return None, None, None, None
    mean = float(values.mean())
    return mean, float(np.mean(values * values)), float(np.mean((values - mean) ** 2)), float(np.mean(np.abs(values) <= _NORMAL_95))


def _marginal(values, reported, start, stop):
    nodes, channels = values.shape[1:]
    fields = {name: [[None] * channels for _ in range(nodes)]
              for name in ('count', 'mean', 'second_moment', 'centered_variance', 'marginal_95_coverage')}
    window, observed = values[start:stop], reported[start:stop]
    for node in range(nodes):
        selected = observed[:, node]
        for channel in range(channels):
            sample = window[:, node, channel][selected]
            mean, second, variance, coverage = _stat(sample)
            fields['count'][node][channel] = int(len(sample))
            fields['mean'][node][channel] = mean
            fields['second_moment'][node][channel] = second
            fields['centered_variance'][node][channel] = variance
            fields['marginal_95_coverage'][node][channel] = coverage
    return fields


def _joint_nis(joint, reported, start, stop):
    active = reported[start:stop].any(axis=1)
    count = int(active.sum())
    dof = int(reported[start:stop].sum())
    rows = []
    for channel in range(joint.shape[1]):
        total = float(joint[start:stop, channel][active].sum()) if count else None
        rows.append({'count': count, 'sum': total, 'total_dof': dof,
                     'sum_over_total_dof': None if not dof else float(total / dof)})
    return rows


def _lagged(values, reported, start, stop, lags):
    nodes, channels = values.shape[1:]
    result = {}
    for lag in lags:
        fields = {name: [[None] * channels for _ in range(nodes)]
                  for name in ('count', 'raw_cross_moment', 'centered_pair_covariance', 'correlation')}
        for node in range(nodes):
            left_steps = np.arange(start + lag, stop)
            if not len(left_steps):
                selected = np.empty(0, dtype=bool)
            else:
                selected = reported[left_steps, node] & reported[left_steps - lag, node]
            for channel in range(channels):
                current = values[left_steps, node, channel][selected]
                previous = values[left_steps - lag, node, channel][selected]
                count = int(len(current))
                fields['count'][node][channel] = count
                if not count:
                    continue
                current_mean, previous_mean = float(current.mean()), float(previous.mean())
                covariance = float(np.mean((current - current_mean) * (previous - previous_mean)))
                current_variance = float(np.mean((current - current_mean) ** 2))
                previous_variance = float(np.mean((previous - previous_mean) ** 2))
                denominator = float(np.sqrt(current_variance * previous_variance))
                fields['raw_cross_moment'][node][channel] = float(np.mean(current * previous))
                fields['centered_pair_covariance'][node][channel] = covariance
                fields['correlation'][node][channel] = None if denominator == 0 else covariance / denominator
        result[str(lag)] = fields
    return result


def summarize_innovations(standardized, mask, nis, *, lags=(1, 2, 3, 4, 5, 6, 12, 26), day_steps=288):
    """Describe received standardized innovations without fitting or selection.

    ``standardized[t, n, c]`` is meaningful only where ``mask[t, n]`` is true;
    arbitrary sentinel values elsewhere are intentionally ignored.  ``nis`` is
    one joint received-set statistic per wall time and channel.
    """
    values, reported, joint, lags = _validate(standardized, mask, nis, lags, day_steps)
    windows = {'full': (0, len(values)), 'firstday': (0, min(day_steps, len(values))),
               'later': (min(day_steps, len(values)), len(values))}
    output = {}
    for name, (start, stop) in windows.items():
        output[name] = {'per_node_channel': _marginal(values, reported, start, stop),
                        'joint_nis': _joint_nis(joint, reported, start, stop),
                        'wall_time_lags': _lagged(values, reported, start, stop, lags)}
    result = {'windows': output, 'lags': list(lags), 'day_steps': int(day_steps),
              'boundary': 'descriptive_received_only_normal_reference;not_pvalue_whiteness_test_or_noise_proxy_validation'}
    # Finite inputs can still overflow moment arithmetic; never retain NaN/Inf evidence.
    json.dumps(result, allow_nan=False)
    return result


__all__ = ('summarize_innovations',)
