"""Source-free tests for dense residual-block belief diagnostics."""

import numpy as np
import pytest

from autorole.data.indoor_spatial_residual_belief import (
    project_residual_covariance, residual_belief_step,
)


def _dense_step(mean, covariance, F, Qroot, indices, values, R):
    predicted_mean = F @ mean
    predicted = F @ covariance @ F.T + Qroot @ Qroot.T
    if not len(indices):
        return predicted_mean, predicted
    gain = np.linalg.solve(predicted[np.ix_(indices, indices)] + np.diag(R), predicted[:, indices].T).T
    mean = predicted_mean + gain @ (values - predicted_mean[indices])
    residual = np.eye(len(mean)) - gain @ np.eye(len(mean))[indices]
    return mean, residual @ predicted @ residual.T + (gain * R) @ gain.T


def _old_block_projection(P, rank, groups):
    values, vectors = np.linalg.eigh(P)
    values = np.maximum(values, 0.)
    L = vectors[:, -rank:][:, ::-1] * np.sqrt(values[-rank:][::-1]) if rank else np.empty((len(P), 0))
    residual, projected = P - L @ L.T, L @ L.T
    for group in groups:
        block_values, block_vectors = np.linalg.eigh(residual[np.ix_(group, group)])
        projected[np.ix_(group, group)] += (block_vectors * np.maximum(block_values, 0.)) @ block_vectors.T
    return projected


@pytest.mark.parametrize("scale", (1e-20, 1., 1e20))
@pytest.mark.parametrize("rank", (0, 2, 5))
@pytest.mark.parametrize("groups", ([[0], [1], [2], [3], [4]], [[0, 2], [1, 3, 4]]))
def test_omitted_root_projection_matches_old_block_reconstruction(scale, rank, groups):
    rng = np.random.default_rng(991)
    basis = rng.normal(size=(5, 5))
    P = scale * (basis @ basis.T + np.diag(np.arange(1., 6.)))
    expected = _old_block_projection(P, rank, groups)
    actual, _ = project_residual_covariance(P, rank, groups)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=abs(scale) * 2e-11)


def test_full_rank_matches_dense_joseph_oracle_over_multiple_steps():
    rng, d = np.random.default_rng(83), 5
    mean = rng.normal(size=d)
    covariance = (prior := rng.normal(size=(d, d))) @ prior.T
    for _ in range(4):
        F, Qroot = np.eye(d) + .08 * rng.normal(size=(d, d)), rng.normal(size=(d, d))
        indices, values, R = rng.choice(d, 3, replace=False), rng.normal(size=3), rng.uniform(.2, 1.3, 3)
        expected_mean, expected_covariance = _dense_step(mean, covariance, F, Qroot, indices, values, R)
        result = residual_belief_step(mean, covariance, F, Qroot, indices, values, R, d, [range(d)])
        np.testing.assert_allclose(result["mean"], expected_mean, rtol=3e-11, atol=3e-11)
        np.testing.assert_allclose(result["covariance"], expected_covariance, rtol=4e-11, atol=4e-11)
        mean, covariance = result["mean"], result["covariance"]


def test_projection_psd_retains_principal_blocks_and_is_permutation_equivariant():
    rng = np.random.default_rng(11)
    basis = rng.normal(size=(5, 5))
    P = basis @ basis.T + np.diag(np.arange(1., 6.))
    groups = [[0, 2], [1, 3, 4]]
    projected, info = project_residual_covariance(P, 2, groups)
    assert info["L"].shape == (5, 2)
    assert np.linalg.eigvalsh(projected).min() >= -1e-11
    for group in groups:
        np.testing.assert_allclose(projected[np.ix_(group, group)], P[np.ix_(group, group)], atol=2e-11)
    order, inverse = np.array([3, 0, 4, 2, 1]), None
    inverse = np.argsort(order)
    remapped = [[int(np.where(order == item)[0][0]) for item in group] for group in groups]
    permuted, _ = project_residual_covariance(P[np.ix_(order, order)], 2, remapped)
    np.testing.assert_allclose(permuted[np.ix_(inverse, inverse)], projected, atol=3e-11)


def test_invalid_tiny_psd_and_duplicate_groups_are_rejected_without_a_floor():
    with pytest.raises(ValueError, match="positive semidefinite"):
        project_residual_covariance(np.diag([1e-20, -1e-20]), 1, [[0], [1]])
    with pytest.raises(ValueError, match="partition|duplicates"):
        project_residual_covariance(np.eye(2), 1, [[0, 1], [1]])


def test_singleton_residual_restores_null_observed_direction():
    result = residual_belief_step(np.zeros(2), np.zeros((2, 2)), np.eye(2), np.diag([10., 1.]),
                                  [1], [2.], 1., 1, [[0], [1]])
    assert result["mean"][1] == pytest.approx(1.)
    _, projection_info = project_residual_covariance(np.diag([100., 1.]), 1, [[0], [1]])
    bare = projection_info["L"] @ projection_info["L"].T
    assert bare[1, 1] == 0.


@pytest.mark.parametrize('rank', [1, 4])
def test_two_selected_observations_use_dense_joseph_update(rank):
    mean = np.array([.5, -1., 2., .25])
    covariance = np.array([[2., .3, .2, 0.], [.3, 1.5, .1, .4], [.2, .1, 3., .5], [0., .4, .5, 1.]])
    F, Qroot = np.eye(4), np.diag([.2, .1, .3, .4])
    indices, values, R = np.array([3, 1]), np.array([1.5, -.5]), np.array([.4, .7])
    groups = [[i] for i in range(4)]
    prediction, _ = project_residual_covariance(F @ covariance @ F.T + Qroot @ Qroot.T, rank, groups)
    expected_mean, expected_covariance = _dense_step(F @ mean, prediction, np.eye(4),
                                                   np.zeros((4, 0)), indices, values, R)
    result = residual_belief_step(mean, covariance, F, Qroot, indices, values, R, rank, groups)
    np.testing.assert_allclose(result["mean"], expected_mean, atol=3e-11)
    np.testing.assert_allclose(result["covariance"], expected_covariance, atol=3e-11)


def test_zero_observations_returns_projected_prediction():
    result = residual_belief_step([1., -2.], np.eye(2), np.eye(2), [[0.], [2.]], [], [], .5, 0, [[0], [1]])
    np.testing.assert_allclose(result["mean"], [1., -2.])
    np.testing.assert_allclose(result["covariance"], result["prediction_projection"])


def test_large_finite_projection_does_not_overflow_symmetrization():
    projected, _ = project_residual_covariance([[1e308]], 1, [[0]])
    np.testing.assert_allclose(projected, [[1e308]], rtol=1e-14)


def test_invalid_no_report_noise_and_overflowing_innovation_are_rejected():
    with pytest.raises(ValueError):
        residual_belief_step([0.], [[1.]], [[1.]], [[0.]], [], [], -1., 1, [[0]])
    with pytest.raises(ValueError):
        residual_belief_step([-1e308], [[1.]], [[1.]], [[0.]], [0], [1e308], 1., 1, [[0]])
