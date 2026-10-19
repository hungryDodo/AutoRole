"""Independent Gaussian algebra and actual causal replay, without native data."""
from dataclasses import replace
import math

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_paid_history import PaidWindow, replay_paid_history
from autorole.data.epa_aqs_pm25_partial_history import replay_window_policy
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, fit_window_model, posterior_window, select_information,
    threshold_brier_gain, condition_current,
)


def _model(nodes=2, window=4):
    covariance = np.eye(nodes) * 4 + np.ones((nodes, nodes))
    return GaussianWindowModel(np.full(nodes, 15.), covariance, .8, window, 1e-6)


def test_rolling_and_current_joint_posterior_matches_dense_conditioning():
    model = _model()
    history = PaidWindow(nodes=2, budget=1, window=4)
    for hour, (node, value) in enumerate([(0, 12.), (1, np.nan), (0, 17.), (1, 13.)]):
        history.advance(hour, [node], [value])
    view = history.view()
    result = posterior_window(model, view)
    # Independently form the full 8-dimensional latent Gaussian, then aggregate.
    temporal = .8 ** np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])
    full_cov = np.kron(temporal, model.spatial_covariance)
    full_mean = np.tile(model.mean, 4)
    indices = np.flatnonzero(np.isfinite(view.values.ravel()))
    known = view.values.ravel()[indices]
    observed_cov = full_cov[np.ix_(indices, indices)] + np.diag(
        np.diag(model.spatial_covariance)[indices % 2] * model.nugget_fraction)
    cross = full_cov[:, indices]
    conditional_mean = full_mean + cross @ np.linalg.solve(observed_cov, known - full_mean[indices])
    conditional_cov = full_cov - cross @ np.linalg.solve(observed_cov, cross.T)
    aggregate = np.vstack([np.tile(np.eye(2) / 4, (1, 4)), np.c_[np.zeros((2, 6)), np.eye(2)]])
    np.testing.assert_allclose(result.mean, aggregate @ conditional_mean, atol=1e-12)
    np.testing.assert_allclose(result.covariance, aggregate @ conditional_cov @ aggregate.T, atol=1e-12)
    assert np.linalg.eigvalsh(result.covariance).min() > -1e-12


def test_predecision_drops_expired_hour_and_cannot_include_current_value():
    model = _model()
    history = PaidWindow(nodes=2, budget=1, window=4)
    for hour in range(4):
        history.advance(hour, [0], [10 + hour])
    before = posterior_window(model, history.view(), before_next=True)
    history.advance(4, [0], [np.nan])
    after_failed = posterior_window(model, history.view())
    np.testing.assert_allclose(before.mean, after_failed.mean)
    np.testing.assert_allclose(before.covariance, after_failed.covariance)


def test_incremental_current_update_equals_rebuilding_window_with_failed_attempt():
    model = _model(nodes=4)
    history = PaidWindow(nodes=4, budget=2, window=4)
    for hour in range(5):
        history.advance(hour, [0, 2], [10 + hour, 18 - hour])
    prior = posterior_window(model, history.view(), before_next=True)
    updated = condition_current(model, prior, (1, 2), np.array([23., np.nan]))
    history.advance(5, [1, 2], [23., np.nan])
    rebuilt = posterior_window(model, history.view())
    np.testing.assert_allclose(updated.mean, rebuilt.mean, atol=1e-11)
    np.testing.assert_allclose(updated.covariance, rebuilt.covariance, atol=1e-11)


def test_covariance_is_value_independent_but_risk_candidate_is_not():
    model = GaussianWindowModel(np.full(2, 15.), np.eye(2) * 4, .8, 4, 1e-6)
    posteriors = []
    for observations in ([15., 60.], [60., 15.]):
        history = PaidWindow(nodes=2, budget=2, window=4)
        history.advance(0, [0, 1], observations)
        posteriors.append(posterior_window(model, history.view(), before_next=True))
    np.testing.assert_allclose(posteriors[0].covariance, posteriors[1].covariance)
    assert select_information(model, posteriors[0], budget=1, objective='variance') == (0,)
    assert select_information(model, posteriors[1], budget=1, objective='variance') == (0,)
    assert select_information(model, posteriors[0], budget=1, objective='threshold_brier') == (0,)
    assert select_information(model, posteriors[1], budget=1, objective='threshold_brier') == (1,)


def test_brier_gain_integral_matches_exact_limits_and_monotonicity():
    fractions = np.array([0., .01, .2, .7, 1.])
    zero_z = threshold_brier_gain(np.zeros(5), np.ones(5), fractions, threshold=0)
    np.testing.assert_allclose(zero_z, np.arcsin(fractions) / (2 * math.pi), atol=1e-14)
    near = threshold_brier_gain(np.ones(5), np.ones(5), fractions, threshold=0)
    p = .5 * (1 + math.erf(1 / math.sqrt(2)))
    assert near[-1] == pytest.approx(p * (1 - p), abs=1e-12)
    assert np.all(np.diff(near) >= 0)
    assert np.all(near <= zero_z + 1e-12)


def test_brier_integral_matches_independent_conditional_probability_quadrature():
    # Directly integrate conditional probabilities over the prospective Gaussian
    # innovation, using a fine deterministic density grid rather than Phi_2.
    axis = np.linspace(-9, 9, 16001)
    density = np.exp(-axis ** 2 / 2) / math.sqrt(2 * math.pi)
    for z, fraction in [(-1.2, .2), (.4, .7), (2., .95)]:
        probability = np.fromiter((.5 * math.erfc(
            -(z + math.sqrt(fraction) * value) / math.sqrt(2 * (1 - fraction)))
            for value in axis), dtype=float, count=len(axis))
        step = axis[1] - axis[0]
        direct = float(np.sum(probability ** 2 * density) * step)
        direct -= (.5 * math.erfc(-z / math.sqrt(2))) ** 2
        actual = threshold_brier_gain(np.array([z]), np.array([1.]), np.array([fraction]), threshold=0)[0]
        assert actual == pytest.approx(direct, abs=2e-11)


def test_fitted_prior_is_positive_definite_under_missing_and_constant_nodes():
    rng = np.random.default_rng(123)
    fit = rng.normal(size=(96, 4))
    fit[:, 3] = 7
    fit[::4, 0] = np.nan
    fit[1::4, 1] = np.nan
    model = fit_window_model(fit, window=24)
    assert np.linalg.eigvalsh(model.spatial_covariance).min() > 0
    assert abs(model.rho) <= .99
    assert not model.mean.flags.writeable and not model.spatial_covariance.flags.writeable
    fit[:] = 999
    assert model.mean[3] == 7


def test_actual_risk_selector_obeys_hidden_and_future_value_interventions():
    model = _model(nodes=4, window=4)
    raw = np.random.default_rng(9).normal(15, 3, size=(32, 4))
    policy = lambda hour, view: select_information(
        model, posterior_window(model, view, before_next=True), budget=2,
        objective='threshold_brier')
    original = replay_paid_history(raw, budget=2, policy=policy, window=4)
    hidden = raw.copy()
    hidden[~original.attempted] = np.nan
    altered = replay_paid_history(hidden, budget=2, policy=policy, window=4)
    np.testing.assert_array_equal(original.attempted, altered.attempted)
    np.testing.assert_array_equal(original.values, altered.values)
    future = raw.copy()
    future[12:] += 30
    changed = replay_paid_history(future, budget=2, policy=policy, window=4)
    np.testing.assert_array_equal(original.attempted[:13], changed.attempted[:13])
    assert np.any(original.attempted[13:] != changed.attempted[13:])


def test_diagonal_spatial_ablation_blocks_successful_peer_values_from_node_zero():
    full = GaussianWindowModel(
        np.full(2, 15.), np.array([[9., 4.], [4., 16.]]), .7, 4, 1e-6)
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    np.testing.assert_array_equal(diagonal.mean, full.mean)
    np.testing.assert_array_equal(diagonal.spatial_covariance,
                                  np.diag(np.diag(full.spatial_covariance)))
    assert diagonal.rho == full.rho
    assert diagonal.nugget_fraction == full.nugget_fraction
    assert diagonal.window == full.window

    def posterior(peer_values, model):
        history = PaidWindow(nodes=2, budget=2, window=4)
        for hour, (own_value, peer_value) in enumerate(
                zip((10., np.nan, 14., np.nan), peer_values)):
            history.advance(hour, (0, 1), (own_value, peer_value))
        return posterior_window(model, history.view())

    peer_low = (20., 21., 22., 23.)
    peer_high = (50., 51., 52., 53.)
    diagonal_low, diagonal_high = (posterior(values, diagonal)
                                   for values in (peer_low, peer_high))
    full_low, full_high = (posterior(values, full) for values in (peer_low, peer_high))
    node_zero = np.array([0, 2])
    np.testing.assert_allclose(diagonal_low.mean[node_zero], diagonal_high.mean[node_zero])
    np.testing.assert_allclose(diagonal_low.covariance[np.ix_(node_zero, node_zero)],
                               diagonal_high.covariance[np.ix_(node_zero, node_zero)])
    assert not np.allclose(full_low.mean[node_zero], full_high.mean[node_zero])


def test_public_periodic_replay_preserves_paid_trace_under_diagonal_ablation():
    full = GaussianWindowModel(
        np.full(3, 15.), np.array([[9., 3., 2.], [3., 4., 1.], [2., 1., 6.]]), .7, 4, .02)
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    hours = np.arange(12, dtype=float)
    raw = np.column_stack((10. + hours, 20. - hours, 14. + .5 * hours))
    raw[3, 0] = np.nan  # Public periodic selection attempts node 0 at hour 3.
    full_replay = replay_window_policy(raw, full, policy='public_periodic', budget=2)
    diagonal_replay = replay_window_policy(raw, diagonal, policy='public_periodic', budget=2)
    np.testing.assert_array_equal(full_replay.attempted, diagonal_replay.attempted)
    assert np.array_equal(full_replay.acquired, diagonal_replay.acquired, equal_nan=True)
    assert full_replay.total_attempts == diagonal_replay.total_attempts == 2 * len(raw)
    assert full_replay.total_successes == diagonal_replay.total_successes == 2 * len(raw) - 1
    assert full_replay.attempted[3, 0] and np.isnan(full_replay.acquired[3, 0])
    assert not np.allclose(full_replay.means, diagonal_replay.means)


def test_full_11_node_window_uses_only_small_conditioning_system():
    model = _model(nodes=11, window=24)
    history = PaidWindow(nodes=11, budget=4)
    for hour in range(48):
        posterior = posterior_window(model, history.view(), before_next=True)
        selected = select_information(model, posterior, budget=4, objective='threshold_brier')
        history.advance(hour, selected, np.full(4, 15.))
    assert history.view().total_attempts == 192
    assert posterior.covariance.shape == (22, 22)


@pytest.mark.parametrize('rho,covariance', [(1., np.eye(2)), (.8, [[1, 2], [2, 1]]),
                                         (.8, [[1, 0], [1, 1]])])
def test_invalid_prior_rejected(rho, covariance):
    with pytest.raises(ValueError):
        GaussianWindowModel(np.zeros(2), np.array(covariance), rho, 4, 1e-6)


def test_too_little_fit_data_and_invalid_budget_rejected():
    with pytest.raises(ValueError):
        fit_window_model(np.ones((12, 3)))
    model = _model()
    posterior = posterior_window(model, PaidWindow(nodes=2, budget=1, window=4).view())
    with pytest.raises(ValueError):
        select_information(model, posterior, budget=3, objective='threshold_brier')
