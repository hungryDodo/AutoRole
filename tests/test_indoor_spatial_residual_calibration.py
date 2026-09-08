import numpy as np
import pytest

from autorole.data.indoor_spatial_residual_calibration import calibrate_moments


def test_scalar_erm_is_constrained_quadratic_optimum_and_handles_zero_correction():
    a, e, n = np.array([[2., -1., 0.], [4., -2., 0.]]), np.array([[8., 2., 0.], [4., 1., 0.]]), np.array([2, 4])
    fit = calibrate_moments(a, e, n)
    np.testing.assert_allclose(fit['mean'], [.5, 0, 0])
    for kind in ('mean', 'worst_excess'):
        assert np.all((np.array(fit[kind]) >= 0) & (np.array(fit[kind]) <= 1))
    with pytest.raises(ValueError):
        calibrate_moments(a, -e, n)


def test_minimax_solution_matches_dense_grid_including_interior_crossing():
    rng = np.random.default_rng(819)
    grid = np.linspace(0, 1, 10001)
    for _ in range(20):
        a, e, n = rng.normal(.3, .5, (7, 2)), rng.uniform(.1, 2, (7, 2)), rng.integers(2, 20, 7)
        fit = calibrate_moments(a, e, n)
        for c, g in enumerate(fit['worst_excess']):
            actual = np.max((e[:, c] * g * g - 2 * a[:, c] * g) / n)
            brute = np.max((e[:, c, None] * grid**2 - 2 * a[:, c, None] * grid) / n[:, None], axis=0).min()
            assert actual <= brute + 1e-12
            assert actual <= 1e-12  # Zero correction is always a feasible no-excess fallback.
