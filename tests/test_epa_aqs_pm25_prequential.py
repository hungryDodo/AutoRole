from dataclasses import replace

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_history_estimators import point_readout
from autorole.data.epa_aqs_pm25_partial_history import replay_window_policy
from autorole.data.epa_aqs_pm25_prequential import (
    fit_static_weight, mix_replay, replay_pair,
)
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel


def model(nodes=3, covariance=None, rho=.6):
    covariance = np.eye(nodes) * 4 if covariance is None else covariance
    return GaussianWindowModel(np.arange(nodes, dtype=float) + 10, covariance, rho, 24)


def test_full_endpoint_is_production_periodic_point_readout_even_with_missingness():
    raw = np.arange(90, dtype=float).reshape(30, 3)
    raw[4, 1] = raw[17, 2] = np.nan
    full = model(covariance=np.array([[4., 2., 1.], [2., 4., 1.], [1., 1., 4.]]))
    pair = replay_pair(raw, full, budget=2)
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    for arm, candidate in [('full_covariance', full), ('diagonal_covariance', diagonal)]:
        production = point_readout(replay_window_policy(
            raw, candidate, policy='public_periodic', budget=2))
        actual = pair.runs[arm]
        for name in ('attempted', 'acquired', 'means', 'node_scores', 'field_scores'):
            assert np.array_equal(getattr(actual, name), getattr(production, name), equal_nan=True)
        assert np.all(actual.variances == 0)


def test_current_selected_value_cannot_change_its_prediction_or_weight_but_changes_future():
    raw = np.arange(90, dtype=float).reshape(30, 3)
    changed = raw.copy()
    hour, selected = 8, 2  # budget=1 selects hour modulo N
    changed[hour, selected] += 1000
    correlated = model(covariance=np.array([[4., 2., 1.], [2., 4., 1.], [1., 1., 4.]]))
    first, second = (replay_pair(values, correlated, budget=1) for values in (raw, changed))
    for arm in first.predictions:
        np.testing.assert_array_equal(first.predictions[arm][:hour + 1], second.predictions[arm][:hour + 1])
    np.testing.assert_array_equal(first.weights[:hour + 1], second.weights[:hour + 1])
    assert not np.array_equal(first.runs['full_covariance'].means[hour],
                              second.runs['full_covariance'].means[hour])
    assert not np.array_equal(first.weights[hour + 1:], second.weights[hour + 1:])


def test_unselected_and_future_values_do_not_change_the_prefix_or_paid_path():
    raw = np.arange(120, dtype=float).reshape(40, 3)
    original = replay_pair(raw, model(), budget=1)
    hidden = raw.copy()
    hidden[~original.runs['full_covariance'].attempted] = np.inf
    altered = replay_pair(hidden, model(), budget=1)
    for arm in original.runs:
        np.testing.assert_array_equal(original.predictions[arm], altered.predictions[arm])
        np.testing.assert_array_equal(original.runs[arm].means, altered.runs[arm].means)
    future = raw.copy()
    future[20:] += 1e6
    later = replay_pair(future, model(), budget=1)
    for arm in original.runs:
        np.testing.assert_array_equal(original.predictions[arm][:20], later.predictions[arm][:20])
    np.testing.assert_array_equal(original.weights[:20], later.weights[:20])


def test_missing_hours_advance_and_expire_the_paid_window_and_outputs_are_readonly():
    raw = np.full((25, 3), np.nan)
    raw[0, 0] = 30.
    pair = replay_pair(raw, model(), budget=1)
    np.testing.assert_allclose(pair.predictions['full_covariance'][24], model().mean)
    for array in (pair.weights, pair.counts, pair.cumulative_losses, pair.feedback_successes,
                  pair.feedback_losses, pair.predictions['full_covariance'],
                  pair.runs['full_covariance'].means, pair.runs['full_covariance'].acquired):
        assert not array.flags.writeable


def test_feedback_is_selected_preacquisition_normalized_loss_with_missing_and_reset():
    raw = np.array([[2., np.nan], [np.nan, 4.], [6., np.nan], [np.nan, np.nan]])
    pair = replay_pair(raw, model(2, rho=0), budget=1)
    # With diagonal covariance and rho=0, each selected prediction is its fit mean.
    expected = np.array([(2 - 10) ** 2 / 4, (4 - 11) ** 2 / 4, (6 - 10) ** 2 / 4])
    np.testing.assert_allclose(pair.feedback_losses[:3, 0], expected)
    np.testing.assert_allclose(pair.feedback_losses[:3, 1], expected)
    np.testing.assert_array_equal(pair.feedback_successes, [1, 1, 1, 0])
    np.testing.assert_array_equal(pair.counts[-1], [2, 1])
    np.testing.assert_allclose(pair.cumulative_losses[-1, 0], [expected[0] + expected[2], expected[1]])
    assert np.all(np.isfinite(replay_pair(np.full((5, 2), 1e150), model(2), budget=1).weights))
    missing = replay_pair(np.full((5, 2), np.nan), model(2), budget=1)
    assert not missing.counts.any() and not missing.cumulative_losses.any()
    again = replay_pair(raw, model(2, rho=0), budget=1)
    np.testing.assert_array_equal(pair.counts, again.counts)
    np.testing.assert_array_equal(pair.cumulative_losses, again.cumulative_losses)


def test_correlated_feedback_uses_equal_node_average_and_stable_sigmoid():
    covariance = np.array([[4., 2., 0.], [2., 4., 0.], [0., 0., 4.]])
    candidate = model(covariance=covariance, rho=.5)
    raw = np.full((3, 3), np.nan)
    raw[0, 0], raw[1, 1] = 20., 11.
    pair = replay_pair(raw, candidate, budget=1)
    # At t=1, only full covariance borrows t=0 node-0 data for node 1.
    prediction = 11. + (covariance[1, 0] * .5 / (covariance[0, 0] + 4e-6)) * (20. - 10.)
    full_loss = (11. - prediction) ** 2 / covariance[1, 1]
    assert pair.predictions['full_covariance'][1, 1] == pytest.approx(prediction)
    assert pair.feedback_losses[1, 0] == pytest.approx(full_loss)
    # The third, unseen node contributes exactly zero to the mean gate.
    assert pair.weights[2] == pytest.approx(1. / (1. + np.exp(full_loss / 3.)))


def test_static_fit_has_analytic_optimum_endpoints_tie_and_invalid_inputs():
    raw = np.arange(120, dtype=float).reshape(40, 3)
    pair = replay_pair(raw, model(covariance=np.array([[4., 2., 1.], [2., 4., 1.], [1., 1., 4.]])), budget=1)
    full, diagonal = (pair.runs[name].means for name in ('full_covariance', 'diagonal_covariance'))
    valid = np.ones_like(full, dtype=bool)
    assert fit_static_weight(pair, diagonal, valid) == 0
    assert fit_static_weight(pair, full, valid) == 1
    target = diagonal + .3 * (full - diagonal)
    assert fit_static_weight(pair, target, valid) == pytest.approx(.3)
    tied = replace(pair, runs={**pair.runs, 'full_covariance': pair.runs['diagonal_covariance']})
    assert fit_static_weight(tied, diagonal, valid) == .5
    with pytest.raises(ValueError):
        fit_static_weight(pair, target, np.zeros_like(valid))
    with pytest.raises(ValueError):
        fit_static_weight(pair, target, valid.astype(int))


def test_mixture_endpoints_bounds_and_actions_are_invariant():
    raw = np.arange(120, dtype=float).reshape(40, 3)
    pair = replay_pair(raw, model(covariance=np.array([[4., 2., 1.], [2., 4., 1.], [1., 1., 4.]])), budget=1)
    full, diagonal = (pair.runs[name] for name in ('full_covariance', 'diagonal_covariance'))
    np.testing.assert_array_equal(mix_replay(pair, 1.).means, full.means)
    np.testing.assert_array_equal(mix_replay(pair, 0.).means, diagonal.means)
    mixed = mix_replay(pair, np.linspace(0, 1, len(raw)))
    np.testing.assert_array_equal(mixed.attempted, full.attempted)
    assert np.array_equal(mixed.acquired, full.acquired, equal_nan=True)
    for invalid in (-.1, 1.1, np.nan, np.ones(len(raw) - 1)):
        with pytest.raises(ValueError):
            mix_replay(pair, invalid)


def test_identical_paid_feedback_can_hide_opposite_complete_window_mse_rankings():
    """Bounded counterexample, NOT native impossibility or a Gaussian-world theorem.

    Two fully observed environment tapes agree on every paid cell. Unpaid cells
    complete the last calendar means to either expert's estimate. Thus all actor
    inputs/outputs stay identical although which expert has lower MSE reverses.
    """
    prior = model(7, covariance=np.full((7, 7), 2.) + np.eye(7) * 2., rho=.9)
    raw = prior.mean + np.sin(np.arange(24)[:, None] + np.arange(7))
    pair = replay_pair(raw, prior, budget=2)
    mask = pair.runs['full_covariance'].attempted
    paid_sum = np.where(mask, raw, 0.).sum(axis=0)
    hidden_count = (~mask).sum(axis=0)
    assert np.all(hidden_count > 0)
    full = pair.runs['full_covariance'].means[-1]
    diagonal = pair.runs['diagonal_covariance'].means[-1]
    assert np.mean((full-diagonal)**2) > 1e-8
    errors = []
    for target in (full, diagonal):
        completion = (24 * target-paid_sum) / hidden_count
        world = np.where(mask, raw, completion)
        assert np.all((world >= 0) & (world <= 25))
        replay = replay_pair(world, prior, budget=2)
        np.testing.assert_array_equal(replay.weights, pair.weights)
        for arm in pair.runs:
            np.testing.assert_array_equal(replay.predictions[arm], pair.predictions[arm])
            np.testing.assert_array_equal(replay.runs[arm].means, pair.runs[arm].means)
            np.testing.assert_array_equal(replay.cumulative_losses, pair.cumulative_losses)
        truth = world.mean(axis=0)
        errors.append((float(np.mean((full-truth)**2)), float(np.mean((diagonal-truth)**2))))
    assert errors[0][0] < errors[0][1]
    assert errors[1][1] < errors[1][0]
