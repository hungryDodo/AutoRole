"""Causal calendar-window point controls for separating decoding from acquisition.

These are estimators, not access to raw rolling truth. Interpolation may smooth
past cells between measurements already paid by the current decision; it never
uses a measurement later than that decision or outside the retained window.
"""
from __future__ import annotations

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import _integer, _readonly
from autorole.data.epa_aqs_pm25_partial_history import WindowReplay
from autorole.data.epa_aqs_pm25_partial_history_metrics import metric_row


def _paid_arrays(acquired, attempted):
    if np.iscomplexobj(acquired):
        raise ValueError('paid values must be real')
    values, mask = np.asarray(acquired, dtype=float), np.asarray(attempted)
    if (values.ndim != 2 or not values.shape[0] or values.shape[1] < 2
            or mask.shape != values.shape or mask.dtype != np.bool_
            or np.isinf(values).any()):
        raise ValueError('invalid paid history shape or values')
    if np.any(np.isfinite(values) & ~mask):
        raise ValueError('unpaid finite values cannot enter the decoder')
    return values, mask


def reconstruct_paid_calendar(acquired, attempted, prior_mean, *, method, window=24):
    """Estimate each discrete calendar mean using ONLY its paid window.

    Before the first paid observation in a window, use the frozen fit mean;
    after the last, hold that observation. Linear interpolation is restricted to
    brackets inside this window, including the current selected measurement.
    Padded pre-start hours are unknown, not zero or free historical data.
    """
    values, _ = _paid_arrays(acquired, attempted)
    window = _integer(window, 'window', minimum=1)
    if np.iscomplexobj(prior_mean):
        raise ValueError('prior mean must be real')
    prior = np.asarray(prior_mean, dtype=float)
    if (prior.shape != (values.shape[1],) or not np.isfinite(prior).all()
            or method not in ('hold', 'linear')):
        raise ValueError('invalid frozen mean or history estimator')
    output = np.empty_like(values)
    grid = np.arange(window)
    for hour in range(len(values)):
        retained = values[max(0, hour-window+1):hour+1]
        offset = window-len(retained)
        for node, mean in enumerate(prior):
            known = np.flatnonzero(np.isfinite(retained[:, node]))
            if not len(known):
                output[hour, node] = mean
                continue
            samples = retained[known, node]
            positions = known+offset
            if method == 'linear':
                reconstruction = np.interp(grid, positions, samples, left=mean, right=samples[-1])
            else:
                previous = np.searchsorted(positions, grid, side='right')-1
                reconstruction = np.full(window, mean)
                covered = previous >= 0
                reconstruction[covered] = samples[previous[covered]]
            output[hour, node] = reconstruction.mean()
    if not np.isfinite(output).all():
        raise ValueError('nonfinite history reconstruction')
    return _readonly(output)


def _point_replay(acquired, attempted, means):
    acquired, attempted = _paid_arrays(acquired, attempted)
    means = np.asarray(means, dtype=float)
    if means.shape != acquired.shape or not np.isfinite(means).all():
        raise ValueError('invalid point means')
    # Zero variance is an unused interface placeholder, NOT a confidence claim.
    node_scores = (means >= 15.).astype(float)
    field_scores = np.partition(means, means.shape[1]-2, axis=1)[:, -2]
    return WindowReplay(*(_readonly(array) for array in (
        attempted, acquired, means, np.zeros_like(means), node_scores, field_scores)))


def history_point_replay(acquired, attempted, prior_mean, *, method, window=24):
    means = reconstruct_paid_calendar(acquired, attempted, prior_mean, method=method, window=window)
    return _point_replay(acquired, attempted, means)


def point_readout(run):
    """Change only the readout of an already reconstructed Gaussian replay."""
    return _point_replay(run.acquired, run.attempted, run.means)


def point_metric_row(trace, truth, run, *, threshold, months, policy):
    if (np.any(run.variances != 0) or not np.array_equal(run.node_scores, run.means >= 15.)
            or not np.array_equal(run.field_scores, np.sort(run.means, axis=1)[:, -2])):
        raise ValueError('point metric adapter requires the shared point readout')
    result = metric_row(trace, truth, run, threshold=threshold, months=months, policy=policy)
    for row in result['node_error'].values():
        # Squared 0/1 errors are classification errors, not calibrated posterior evidence.
        row['node_exceedance_error_fraction'] = row.pop('node_exceedance_Brier')
    result.update({'score_kind': 'second_largest_mean_ug_m3_not_probability',
                   'uncertainty_estimated': False})
    return result
