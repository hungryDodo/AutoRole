import numpy as np
import pytest

from autorole.data.indoor_spatial_observed_residual import (
    conditional_observed_second_moment,
    observed_ar2_residual,
)
from autorole.data.indoor_spatial_schedule_controls import pair_design_schedule


def test_observed_ar2_residual_matches_explicit_four_point_polynomial():
    values = np.array([[1., 4.], [2., 5.], [6., 9.], [15., 16.], [99., 99.]])
    mask = np.ones_like(values, dtype=bool)
    coefficients = np.array([.4, -.2])
    indices, actual = observed_ar2_residual(values, mask, coefficients, 3)
    expected = values[3] - 1.4 * values[2] + .6 * values[1] - .2 * values[0]
    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def test_observed_ar2_residual_uses_masks_not_finite_placeholders_or_future_rows():
    values = np.arange(30., dtype=float).reshape(6, 5)
    mask = np.zeros_like(values, dtype=bool)
    mask[:4, 1] = True
    mask[:4, 3] = True
    expected = observed_ar2_residual(values, mask, [.3, -.1], 3)
    hidden = values.copy()
    hidden[~mask] = np.nan
    hidden[4:] = np.nan
    actual = observed_ar2_residual(hidden, mask, [.3, -.1], 3)
    np.testing.assert_array_equal(actual[0], [1, 3])
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-14, rtol=0)


def test_observed_ar2_residual_requires_four_consecutive_actual_reports_and_burst_schedule_supplies_them():
    ordinary = pair_design_schedule(105, policy="pair_balanced_13").actions
    burst = pair_design_schedule(105, policy="pair_burst4_13").actions
    values = np.arange(105 * 13., dtype=float).reshape(105, 13)
    for step in range(105):
        assert not len(observed_ar2_residual(values, ordinary, [0., 0.], step)[0])
    eligible = [step for step in range(105) if len(observed_ar2_residual(values, burst, [0., 0.], step)[0])]
    assert eligible


def test_observed_ar2_residual_short_history_empty_and_validation_is_selected_only():
    values = np.full((3, 2), np.nan)
    mask = np.zeros((3, 2), dtype=bool)
    for step in range(3):
        indices, residual = observed_ar2_residual(values, mask, [0., 0.], step)
        assert not len(indices) and not len(residual)
    with pytest.raises(ValueError, match="actually reported"):
        observed_ar2_residual(np.full((4, 1), np.nan), np.ones((4, 1), dtype=bool), [0., 0.], 3)
    with pytest.raises(ValueError, match="coefficients"):
        observed_ar2_residual(np.zeros((4, 1)), np.ones((4, 1), dtype=bool), [np.nan, 0.], 3)
    with pytest.raises(ValueError, match="boolean"):
        observed_ar2_residual(np.zeros((4, 1)), np.ones((4, 1), dtype=int), [0., 0.], 3)


def test_conditional_observed_second_moment_matches_joint_gaussian_oracle_and_fixed_block():
    factor = np.array([[1., .2, -.3], [.1, .8, .4], [.7, -.2, .5]])
    q = factor @ factor.T
    selected = np.array([2, 0])
    observed = np.array([.4, -.7])
    actual = conditional_observed_second_moment(q, selected, observed)
    cross, block = q[:, selected], q[np.ix_(selected, selected)]
    mean = cross @ np.linalg.solve(block, observed)
    expected = q - cross @ np.linalg.solve(block, q[selected]) + np.outer(mean, mean)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(actual[np.ix_(selected, selected)], np.outer(observed, observed))
    assert np.linalg.eigvalsh(actual).min() >= -1e-10


def test_conditional_observed_second_moment_empty_full_and_permutation_equivariant():
    q = np.array([[2., .3, .1], [.3, 1.5, -.2], [.1, -.2, 1.]])
    empty = conditional_observed_second_moment(q, np.array([], dtype=int), np.array([]))
    np.testing.assert_array_equal(empty, q)
    observed = np.array([.1, -.4, .8])
    np.testing.assert_array_equal(conditional_observed_second_moment(q, np.arange(3), observed), np.outer(observed, observed))
    selected = np.array([2, 0])
    base = conditional_observed_second_moment(q, selected, observed[selected])
    permutation = np.array([1, 2, 0])
    permuted_selected = np.flatnonzero(np.isin(permutation, selected))
    permuted_observed = observed[permutation[permuted_selected]]
    permuted = conditional_observed_second_moment(q[np.ix_(permutation, permutation)], permuted_selected, permuted_observed)
    np.testing.assert_allclose(permuted, base[np.ix_(permutation, permutation)], atol=1e-12, rtol=1e-12)


def test_conditional_observed_second_moment_singular_support_and_invalid_inputs():
    vector = np.array([1., 2., -1.])
    q = np.outer(vector, vector)
    actual = conditional_observed_second_moment(q, np.array([0, 1]), np.array([1.5, 3.]))
    np.testing.assert_allclose(actual, np.outer(1.5 * vector, 1.5 * vector), atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="support"):
        conditional_observed_second_moment(q, np.array([0, 1]), np.array([1.5, 3.2]))
    with pytest.raises(ValueError, match="support"):
        conditional_observed_second_moment(q, np.arange(3), np.array([1.5, 3., 0.]))
    with pytest.raises(ValueError, match="positive semidefinite"):
        conditional_observed_second_moment(np.array([[1., 2.], [2., 1.]]), np.array([], dtype=int), np.array([]))
    with pytest.raises(ValueError, match="unique"):
        conditional_observed_second_moment(np.eye(2), np.array([0, 0]), np.array([1., 1.]))
    with pytest.raises(ValueError, match="observed"):
        conditional_observed_second_moment(np.eye(2), np.array([0]), np.array([np.nan]))


def test_full_observation_in_noncanonical_order_preserves_node_identity():
    values = np.array([.1, -.4, .8])
    order = np.array([2, 0, 1])
    actual = conditional_observed_second_moment(np.eye(3), order, values[order])
    np.testing.assert_array_equal(actual, np.outer(values, values))
