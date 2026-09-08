"""Finite-operator oracle for covariance induced by source-native averaging."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from autorole.data.indoor_spatial_gaussian_calibration import bin_field


@lru_cache(maxsize=None)
def _binning_operator(width: int, bins: int) -> np.ndarray:
    """Construct the implemented averaging map by applying it to time impulses."""
    rows = width * bins
    operator = np.empty((bins, rows), dtype=float)
    for row in range(rows):
        impulse = np.zeros((rows, 2), dtype=float)
        impulse[row, :] = 1.0
        operator[:, row] = bin_field(impulse, width)[:, 0]
    return operator


def _difference_covariance_from_raw_operators(width: int, q: float, r: float) -> np.ndarray:
    """Propagate independent raw innovation and measurement covariance exactly."""
    averaging = _binning_operator(width, bins=6)
    rows = averaging.shape[1]
    random_walk = np.tril(np.ones((rows, rows), dtype=float))
    raw_covariance = q * random_walk @ random_walk.T + r * np.eye(rows)
    differences = averaging[1:] - averaging[:-1]
    return differences @ raw_covariance @ differences.T


@pytest.mark.parametrize(
    ("width", "q", "r"),
    [
        (1, 0.25, 3.0),
        (1, 4.0, 0.125),
        (2, 2.0, 0.5),
        (2, 0.125, 4.0),
        (3, 1.25, 0.75),
        (3, 3.0, 0.2),
        (30, 0.4, 1.7),
        (30, 5.0, 0.05),
    ],
)
def test_nonoverlapping_mean_difference_covariance_matches_raw_linear_oracle(
    width: int, q: float, r: float
) -> None:
    covariance = _difference_covariance_from_raw_operators(width, q, r)
    expected_lag_zero = q * (2 * width**2 + 1) / (3 * width) + 2 * r / width
    expected_lag_one = q * (width**2 - 1) / (6 * width) - r / width

    np.testing.assert_allclose(np.diag(covariance), expected_lag_zero, atol=1e-12)
    np.testing.assert_allclose(np.diag(covariance, k=1), expected_lag_one, atol=1e-12)
    np.testing.assert_allclose(np.triu(covariance, k=2), 0.0, atol=1e-12)


def test_complete_window_binning_discards_tail_without_changing_averaging_operator() -> None:
    width = 30
    values = np.arange((4 * width + 7) * 2, dtype=float).reshape(4 * width + 7, 2)
    with_changed_tail = values.copy()
    with_changed_tail[-7:] += 1_000_000.0

    binned = bin_field(values, width)
    np.testing.assert_allclose(binned, bin_field(with_changed_tail, width))
    np.testing.assert_allclose(binned[:, 0], _binning_operator(width, bins=4) @ values[: 4 * width, 0])
    assert binned.shape == (4, 2)


def test_positive_coarse_lag_one_implies_negative_ma_measurement_moment_without_lag_two() -> None:
    width, q, r = 30, 1.0, 1.0
    covariance = _difference_covariance_from_raw_operators(width, q, r)
    inferred_coarse_measurement_variance = -float(covariance[0, 1])

    assert q > 0 and r > 0
    assert covariance[0, 1] > 0
    assert inferred_coarse_measurement_variance < 0
    np.testing.assert_allclose(covariance[0, 2], 0.0, atol=1e-12)
