"""Descriptive local-level increment moments for fully observed training values."""
from __future__ import annotations

import json

import numpy as np


def _checked(values, lags, block_steps):
    source = np.asarray(values, dtype=float)
    checked_lags = tuple(lags)
    if (source.ndim != 2 or not all(source.shape) or not np.isfinite(source).all()
            or not checked_lags or any(not isinstance(lag, (int, np.integer))
                                       or isinstance(lag, bool) or lag <= 0 for lag in checked_lags)
            or len(set(checked_lags)) != len(checked_lags)
            or not isinstance(block_steps, (int, np.integer)) or isinstance(block_steps, bool)
            or block_steps <= 0):
        raise ValueError('values, lags, or block_steps are invalid')
    lags = tuple(int(lag) for lag in checked_lags)
    if len(source) < max(lags) + 3:
        raise ValueError('values must contain at least max(lags) + 3 rows')
    return source, lags, int(block_steps)


def _ratio(numerator, denominator):
    return None if denominator == 0 else float(numerator / denominator)


def _matrix_fields(matrix, c0):
    diagonal = np.diag(matrix)
    baseline = np.diag(c0)
    baseline_norm = float(np.linalg.norm(c0, ord='fro'))
    return {'matrix': matrix.tolist(), 'diagonal_over_c0': [_ratio(value, base)
            for value, base in zip(diagonal, baseline)],
            'frobenius_over_c0': _ratio(float(np.linalg.norm(matrix, ord='fro')), baseline_norm)}


def _audit(increments, increment_mean, lags):
    centered = increments - increment_mean
    count = len(centered)
    c0 = centered.T @ centered / count
    covariances = {'0': dict({'count': int(count)}, **_matrix_fields(c0, c0))}
    lag_matrices = {0: c0}
    for lag in lags:
        covariance = centered[lag:].T @ centered[:-lag] / (count - lag)
        lag_matrices[lag] = covariance
        covariances[str(lag)] = dict({'count': int(count - lag)}, **_matrix_fields(covariance, c0))
    c1 = lag_matrices.get(1)
    if c1 is None:
        antisymmetry = None
        r = q = None
    else:
        symmetric_c1 = (c1 + c1.T) * .5
        antisymmetric = c1 - c1.T
        antisymmetry = _matrix_fields(antisymmetric, c0)
        r, q = -symmetric_c1, c0 + 2.0 * symmetric_c1

    def estimate_fields(matrix):
        if matrix is None:
            return None
        diagonal = np.diag(matrix)
        return {'matrix': matrix.tolist(), 'min_eigenvalue': float(np.linalg.eigvalsh((matrix + matrix.T) * .5).min()),
                'diagonal': diagonal.tolist(), 'marginal_feasible': [bool(value >= 0) for value in diagonal]}

    return {'increment_count': int(count), 'lag_covariances': covariances,
            'c1_antisymmetry': antisymmetry, 'r_unconstrained': estimate_fields(r),
            'q_unconstrained': estimate_fields(q)}


def noise_moment_audit(values, *, lags=(1, 2, 3, 6, 12), block_steps=288):
    """Audit train-only local-level increment moments without fitting a model.

    Values are physical-unit, fully observed training rows.  Increments are
    centered once using their whole-training mean; blocks deliberately retain
    that center and do not form differences across their boundaries.
    """
    source, lags, block_steps = _checked(values, lags, block_steps)
    increments = np.diff(source, axis=0)
    mean = increments.mean(axis=0)
    minimum_values = max(lags) + 3
    blocks = []
    for start in range(0, len(source), block_steps):
        stop = min(start + block_steps, len(source))
        if stop - start >= minimum_values:
            row = _audit(np.diff(source[start:stop], axis=0), mean, lags)
            row.update({'start': int(start), 'stop': int(stop), 'value_count': int(stop - start)})
            blocks.append(row)
    tail_values = len(source) % block_steps
    result = {'boundary': 'descriptive_train_only_coarse_sample_local_level_proxy;not_fitting_significance_test_or_raw_sensor_noise_identification',
              'value_count': int(len(source)), 'increment_count': int(len(increments)),
              'increment_mean': mean.tolist(), 'lags': list(lags), 'block_steps': block_steps,
              'full': _audit(increments, mean, lags), 'blocks': blocks,
              'block_metadata': {'complete_block_count': int(len(source) // block_steps),
                                 'tail_value_count': int(tail_values),
                                 'tail_increment_count': int(max(tail_values - 1, 0)),
                                 'minimum_value_count': int(minimum_values)}}
    json.dumps(result, allow_nan=False)
    return result


__all__ = ('noise_moment_audit',)
