import numpy as np
import pytest

from autorole.data.indoor_spatial_rank_belief import rank_belief_step


def _dense_step(mean, covariance, transition, q_factor, indices, values, variance):
    predicted_mean = transition @ mean
    predicted_covariance = transition @ covariance @ transition.T + q_factor @ q_factor.T
    if len(indices) == 0:
        return predicted_mean, predicted_covariance
    H = np.eye(mean.size)[indices]
    innovation_covariance = H @ predicted_covariance @ H.T + np.diag(variance)
    gain = np.linalg.solve(innovation_covariance, H @ predicted_covariance).T
    corrected_mean = predicted_mean + gain @ (values - H @ predicted_mean)
    # Joseph form is the independent dense reference.
    residual = np.eye(mean.size) - gain @ H
    corrected_covariance = residual @ predicted_covariance @ residual.T + gain @ np.diag(variance) @ gain.T
    return corrected_mean, corrected_covariance


def test_full_rank_matches_dense_joseph_over_multiple_steps():
    rng = np.random.default_rng(86)
    d = 5
    mean = rng.normal(size=d)
    # Use an independently generated SPD prior rather than assume factor orientation.
    factor = rng.normal(size=(d, d))
    covariance = factor @ factor.T
    for _ in range(4):
        transition = np.eye(d) + 0.08 * rng.normal(size=(d, d))
        q_factor = rng.normal(size=(d, d))
        indices = rng.choice(d, size=3, replace=False)
        values = rng.normal(size=3)
        variance = rng.uniform(0.2, 1.4, size=3)
        expected_mean, covariance = _dense_step(mean, covariance, transition, q_factor, indices, values, variance)
        result = rank_belief_step(mean, factor, transition, q_factor, indices, values, variance, d)
        np.testing.assert_allclose(result.mean, expected_mean, rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(result.factor @ result.factor.T, covariance, rtol=3e-11, atol=3e-11)
        assert result.discarded_trace == 0.0
        mean, factor = result.mean, result.factor


def test_low_rank_correction_matches_dense_projected_prior_and_permutation():
    rng = np.random.default_rng(47)
    d, rank = 7, 3
    mean, prior = rng.normal(size=d), rng.normal(size=(d, 4))
    transition, q_factor = rng.normal(size=(d, d)), rng.normal(size=(d, 2))
    indices = np.array([6, 1, 3, 0, 5])
    values, variance = rng.normal(size=5), rng.uniform(0.1, 2.0, size=5)
    result = rank_belief_step(mean, prior, transition, q_factor, indices, values, variance, rank)
    projected_prior = result.factor  # Reconstruct pre-update via an empty-observation call.
    prediction = rank_belief_step(mean, prior, transition, q_factor, [], [], 1.0, rank)
    expected_mean, expected_covariance = _dense_step(
        prediction.mean, prediction.factor @ prediction.factor.T, np.eye(d),
        np.empty((d, 0)), indices, values, variance)
    np.testing.assert_allclose(result.mean, expected_mean, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(result.factor @ result.factor.T, expected_covariance, rtol=3e-11, atol=3e-11)
    order = np.array([2, 4, 0, 3, 1])
    permuted = rank_belief_step(mean, prior, transition, q_factor, indices[order], values[order], variance[order], rank)
    np.testing.assert_allclose(permuted.mean, result.mean, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(permuted.factor @ permuted.factor.T, result.factor @ result.factor.T, rtol=3e-11, atol=3e-11)
    assert projected_prior.shape == (d, rank)


def test_zero_observations_and_workspace_accounting():
    result = rank_belief_step([1.0, -2.0], [[1.0], [0.5]], np.eye(2), [[0.0], [2.0]], [], [], 0.25, 2)
    np.testing.assert_allclose(result.mean, [1.0, -2.0])
    assert result.factor.shape == (2, 2)
    assert result.discarded_trace == 0.0
    assert result.persistent_mean_factor_scalars == 6
    assert result.workspace_dimensions == {"prediction_concatenation": (2, 2), "correction_system": (2, 2)}


def test_covariance_scale_has_no_absolute_regularization_floor():
    scale = 1e-50
    mean = np.array([2.0, -1.0]) * scale
    factor = np.array([[2.0], [1.0]]) * scale
    process = np.array([[1.0], [-3.0]]) * scale
    values = np.array([0.25]) * scale
    result = rank_belief_step(mean, factor, np.eye(2), process, [1], values, 0.4 * scale**2, 1)
    prediction = rank_belief_step(mean, factor, np.eye(2), process, [], [], 1.0, 1)
    expected_mean, expected_covariance = _dense_step(
        prediction.mean, prediction.factor @ prediction.factor.T, np.eye(2), np.empty((2, 0)),
        np.array([1]), values, np.array([0.4 * scale**2]))
    np.testing.assert_allclose(result.mean, expected_mean, rtol=2e-11, atol=1e-61)
    np.testing.assert_allclose(result.factor @ result.factor.T, expected_covariance, rtol=3e-11, atol=1e-111)


def test_huge_finite_inputs_that_overflow_prediction_are_rejected():
    with pytest.raises(ValueError, match="prediction produced non-finite"):
        rank_belief_step([1e308, 0.0], [[1.0], [0.0]], [[1e308, 0.0], [0.0, 1.0]],
                         [[0.0], [0.0]], [], [], 1.0, 1)


@pytest.mark.parametrize("kwargs", [
    {"retained_rank": 0}, {"observation_indices": [0, 0]},
    {"observation_indices": [2]}, {"observation_indices": [0.0]},
    {"measurement_variance": 0.0}, {"measurement_variance": [1.0, -1.0]},
    {"observed_values": [np.nan]}, {"transition": np.eye(3)},
    {"process_factor": np.array([[1.0j], [0.0j]])},
])
def test_invalid_inputs_are_rejected(kwargs):
    arguments = dict(mean=[0.0, 0.0], posterior_factor=[[1.0], [0.0]], transition=np.eye(2),
                     process_factor=[[0.1], [0.1]], observation_indices=[0], observed_values=[1.0],
                     measurement_variance=1.0, retained_rank=1)
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        rank_belief_step(**arguments)
def test_truncation_can_discard_a_reported_direction_and_ignore_its_information():
    """Negative mechanism control: truncation is not merely a storage change."""
    mean = np.zeros(2)
    prior = np.zeros((2, 0))
    noise = np.diag([10., 1.])
    low = rank_belief_step(mean, prior, np.eye(2), noise, [1], [2.], 1., 1)
    full = rank_belief_step(mean, prior, np.eye(2), noise, [1], [2.], 1., 2)
    # The high-variance unobserved coordinate consumes the single retained
    # direction; a real observation then cannot update the dropped coordinate.
    assert low.mean[1] == 0.
    assert full.mean[1] == pytest.approx(1.)
    assert low.discarded_trace == pytest.approx(1.)
    assert np.sum(low.factor[1] ** 2) == 0.
