import numpy as np
import pytest

from autorole.data.indoor_spatial_noise_moments import noise_moment_audit


def test_exact_manual_covariances_center_once_and_exclude_block_boundary_differences():
    values = np.array([[0., 0.], [1., 2.], [4., 3.], [8., 7.], [9., 9.],
                       [101., 102.], [105., 103.], [106., 107.], [108., 110.], [111., 111.]])
    result = noise_moment_audit(values, lags=(1, 2), block_steps=5)
    increments = np.diff(values, axis=0)
    centered = increments - increments.mean(axis=0)
    full = result['full']['lag_covariances']
    np.testing.assert_allclose(full['0']['matrix'], centered.T @ centered / len(centered))
    np.testing.assert_allclose(full['1']['matrix'], centered[1:].T @ centered[:-1] / (len(centered) - 1))
    np.testing.assert_allclose(full['2']['matrix'], centered[2:].T @ centered[:-2] / (len(centered) - 2))
    assert full['1']['count'] == 8
    # [0:5] and [5:10] are differenced separately: no 101 - 9 boundary spike.
    assert [block['increment_count'] for block in result['blocks']] == [4, 4]
    first_block = np.diff(values[:5], axis=0) - increments.mean(axis=0)
    np.testing.assert_allclose(result['blocks'][0]['lag_covariances']['0']['matrix'],
                               first_block.T @ first_block / len(first_block))
    assert result['block_metadata']['tail_value_count'] == 0


def test_independent_white_random_walk_plus_noise_recovers_gaussian_marginal_moments():
    rng = np.random.default_rng(8)
    q = np.array([.45, .90])
    r = np.array([.30, .20])
    steps = 10000
    latent = np.cumsum(rng.normal(scale=np.sqrt(q), size=(steps, 2)), axis=0)
    values = latent + rng.normal(scale=np.sqrt(r), size=(steps, 2))
    result = noise_moment_audit(values, lags=(1, 2, 3), block_steps=288)
    estimate_r = np.array(result['full']['r_unconstrained']['diagonal'])
    estimate_q = np.array(result['full']['q_unconstrained']['diagonal'])
    np.testing.assert_allclose(estimate_r, r, atol=.04)
    np.testing.assert_allclose(estimate_q, q, atol=.08)
    assert all(abs(value) < .04 for value in np.diag(result['full']['lag_covariances']['2']['matrix']))
    assert all(result['full']['r_unconstrained']['marginal_feasible'])
    assert all(result['full']['q_unconstrained']['marginal_feasible'])


def test_colored_latent_increments_keep_higher_lag_covariance_visible():
    rng = np.random.default_rng(19)
    innovations = np.empty((3000, 1))
    innovations[0] = rng.normal()
    for step in range(1, len(innovations)):
        innovations[step] = .7 * innovations[step - 1] + rng.normal(scale=np.sqrt(.51))
    result = noise_moment_audit(np.cumsum(innovations, axis=0), lags=(1, 2, 3), block_steps=288)
    assert result['full']['lag_covariances']['2']['matrix'][0][0] > .35
    assert result['full']['lag_covariances']['3']['matrix'][0][0] > .20


def test_non_psd_unconstrained_estimate_is_not_clipped_and_transformations_are_equivariant():
    values = np.array([[0., 0.], [1., 0.], [1., 1.], [2., 1.], [2., 2.], [3., 2.]])
    result = noise_moment_audit(values, lags=(1,), block_steps=20)
    assert result['full']['q_unconstrained']['min_eigenvalue'] < 0
    permutation = noise_moment_audit(values[:, ::-1], lags=(1,), block_steps=20)
    for key in ('0', '1'):
        actual = np.array(permutation['full']['lag_covariances'][key]['matrix'])
        expected = np.array(result['full']['lag_covariances'][key]['matrix'])[::-1, ::-1]
        np.testing.assert_allclose(actual, expected)
    shifted_scaled = noise_moment_audit(values * np.array([2., -3.]) + np.array([8., 4.]), lags=(1,), block_steps=20)
    scale = np.array([2., -3.])
    expected = np.array(result['full']['lag_covariances']['1']['matrix']) * np.outer(scale, scale)
    np.testing.assert_allclose(shifted_scaled['full']['lag_covariances']['1']['matrix'], expected)
    shifted = noise_moment_audit(values + np.array([80., -40.]), lags=(1,), block_steps=20)
    np.testing.assert_allclose(shifted['increment_mean'], result['increment_mean'])
    np.testing.assert_allclose(shifted['full']['lag_covariances']['0']['matrix'],
                               result['full']['lag_covariances']['0']['matrix'])


def test_zero_norm_constant_stream_has_json_safe_null_relative_ratios():
    result = noise_moment_audit(np.ones((8, 2)), lags=(1, 2), block_steps=4)
    c0 = result['full']['lag_covariances']['0']
    assert c0['frobenius_over_c0'] is None
    assert c0['diagonal_over_c0'] == [None, None]
    assert result['full']['r_unconstrained']['min_eigenvalue'] == 0.
    assert result['full']['q_unconstrained']['min_eigenvalue'] == 0.


@pytest.mark.parametrize('values, kwargs', [
    (np.ones((4, 1)), {'lags': (2,)}),
    (np.ones((8, 1)), {'lags': (0,)}),
    (np.ones((8, 1)), {'lags': (1, 1)}),
    (np.array([[1.], [np.nan], [2.], [3.]]), {'lags': (1,)}),
])
def test_invalid_or_short_inputs_are_rejected(values, kwargs):
    with pytest.raises(ValueError):
        noise_moment_audit(values, **kwargs)
