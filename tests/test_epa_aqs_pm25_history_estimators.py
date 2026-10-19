"""Matched-history reconstruction controls, without native source access."""
from dataclasses import replace

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_paid_history import replay_paid_history, _readonly
from autorole.data.epa_aqs_pm25_partial_history import (
    fit_alarm_threshold, replay_window_policy, rolling_truth,
)
from autorole.data.epa_aqs_pm25_partial_history_metrics import metric_row
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
from autorole.data.epa_aqs_pm25_history_estimators import (
    reconstruct_paid_calendar, history_point_replay, point_readout, point_metric_row,
)


def paid(raw, budget=2):
    return replay_paid_history(raw, budget=budget,
        policy=lambda h, _: tuple((budget*h+j) % raw.shape[1] for j in range(budget)))


@pytest.mark.parametrize('method,expected', [
    ('hold', [2.75, 4., 4.75, 7.]), ('linear', [3.25, 4.5, 4.75, 8.]),
])
def test_exact_cold_calendar_brackets_expiry_and_missing_acquisition(method, expected):
    acquired = np.full((6, 2), np.nan)
    acquired[[0, 2, 5], 0] = [2., 6., 10.]
    acquired[3, 1] = 8.
    attempted = np.isfinite(acquired)
    attempted[5, 1] = True  # Failed attempt does not erase the paid value at hour3.
    result = reconstruct_paid_calendar(acquired, attempted, np.array([1., 3.]), method=method, window=4)
    np.testing.assert_allclose(result[2:, 0], expected)
    np.testing.assert_allclose(result[2:, 1], [3., 4.25, 5.5, 6.75])
    assert not result.flags.writeable
    changed = acquired.copy()
    changed[0, 0] = 900.
    expired = reconstruct_paid_calendar(changed, attempted, np.array([1., 3.]), method=method, window=4)
    np.testing.assert_array_equal(result[4:], expired[4:])


def scalar_reference(acquired, means, window, method):
    result = np.empty_like(acquired)
    for h in range(len(acquired)):
        for node in range(acquired.shape[1]):
            available = [t for t in range(max(0, h-window+1), h+1) if np.isfinite(acquired[t, node])]
            estimates = []
            for t in range(h-window+1, h+1):
                before = [x for x in available if x <= t]
                after = [x for x in available if x > t]
                if not before:
                    estimates.append(means[node])
                elif method == 'hold' or not after:
                    estimates.append(acquired[max(before), node])
                else:
                    left, right = max(before), min(after)
                    estimates.append(acquired[left, node] + (acquired[right, node]-acquired[left, node])
                                     * (t-left)/(right-left))
            result[h, node] = sum(estimates)/window
    return result


@pytest.mark.parametrize('method', ['hold', 'linear'])
def test_independent_scalar_reconstruction_and_physical_relabeling(method):
    raw = np.random.default_rng(17).normal(15, 3, (64, 5))
    raw[9:15, 2] = np.nan
    stream = paid(raw)
    means = np.arange(5.)+10
    result = reconstruct_paid_calendar(stream.values, stream.attempted, means, method=method)
    np.testing.assert_allclose(result, scalar_reference(stream.values, means, 24, method), atol=1e-12)
    reverse = np.arange(4, -1, -1)
    reordered = reconstruct_paid_calendar(stream.values[:, reverse], stream.attempted[:, reverse],
                                         means[reverse], method=method)
    np.testing.assert_array_equal(reordered, result[:, reverse])


@pytest.mark.parametrize('method', ['hold', 'linear'])
def test_hidden_future_prefix_missing_attempts_and_cold_reset(method):
    raw = np.random.default_rng(21).normal(15, 3, (72, 5))
    raw[10:13] = np.nan
    first = paid(raw)
    means = np.full(5, 12.)
    result = history_point_replay(first.values, first.attempted, means, method=method)
    poisoned = raw.copy()
    poisoned[~first.attempted] = 1e9
    hidden = paid(poisoned)
    second = history_point_replay(hidden.values, hidden.attempted, means, method=method)
    np.testing.assert_array_equal(second.field_scores, result.field_scores)
    poisoned = raw.copy()
    poisoned[40:] += 100
    future = paid(poisoned)
    future_result = history_point_replay(future.values, future.attempted, means, method=method)
    np.testing.assert_array_equal(future_result.means[:40], result.means[:40])
    assert result.total_attempts == 72*2 and result.total_successes == 69*2
    suffix = paid(raw[40:])
    reset = history_point_replay(suffix.values, suffix.attempted, means, method=method)
    expected = means.copy()
    selected = np.flatnonzero(suffix.attempted[0])
    expected[selected] = (23*means[selected]+raw[40, selected])/24
    np.testing.assert_allclose(reset.means[0], expected)
    assert not np.allclose(reset.means[0], result.means[40])


@pytest.mark.parametrize('method', ['hold', 'linear'])
def test_fully_sampled_calendar_matches_the_exact_discrete_window_mean(method):
    raw = np.arange(80.).reshape(40, 2)
    result = reconstruct_paid_calendar(raw, np.ones_like(raw, dtype=bool), np.zeros(2), method=method)
    for hour in range(23, 40):
        np.testing.assert_array_equal(result[hour], raw[hour-23:hour+1].mean(axis=0))


def test_unpaid_finite_values_and_invalid_shapes_are_rejected():
    acquired = np.ones((4, 2))
    attempted = np.ones((4, 2), dtype=bool)
    attempted[0, 0] = False
    with pytest.raises(ValueError, match='unpaid'):
        reconstruct_paid_calendar(acquired, attempted, np.zeros(2), method='hold')
    with pytest.raises(ValueError):
        reconstruct_paid_calendar(acquired, np.ones_like(acquired), np.zeros(2), method='hold')
    with pytest.raises(ValueError):
        reconstruct_paid_calendar(acquired, ~attempted, np.zeros(2), method='spline')
    with pytest.raises(ValueError):
        reconstruct_paid_calendar(acquired, ~attempted, np.zeros(2), method='hold', window=True)


def test_point_and_probability_readouts_share_means_and_actions_not_probability_claims():
    from test_epa_aqs_pm25_periodic_frontier import trace
    data = trace(hours=192)
    model = GaussianWindowModel(np.full(6, 14.), np.eye(6)*16, .95)
    original = replay_window_policy(data.values, model, policy='public_periodic', budget=2)
    point = point_readout(original)
    for name in ('means', 'attempted', 'acquired'):
        np.testing.assert_array_equal(getattr(point, name), getattr(original, name))
    np.testing.assert_array_equal(point.field_scores, np.sort(original.means, axis=1)[:, -2])
    np.testing.assert_array_equal(point.node_scores, original.means >= 15.)
    truth = rolling_truth(data)
    months = ['2022-01']*192
    old = metric_row(data, truth, original, threshold=.5, months=months, policy='gaussian_probability')
    new = point_metric_row(data, truth, point, threshold=15., months=months, policy='gaussian_mean')
    assert new['score_kind'] == 'second_largest_mean_ug_m3_not_probability'
    assert new['uncertainty_estimated'] is False
    for key, value in old['node_error'].items():
        assert new['node_error'][key]['MSE_ug_m3_squared'] == value['MSE_ug_m3_squared']
        assert 'node_exceedance_Brier' not in new['node_error'][key]
        assert 'node_exceedance_error_fraction' in new['node_error'][key]
    with pytest.raises(ValueError, match='point'):
        point_metric_row(data, truth, original, threshold=15., months=months, policy='wrong')


def test_ranking_threshold_reuses_order_statistic_without_weakening_probability_guard():
    scores = np.arange(1000)/100
    event, valid = np.zeros(1000, dtype=bool), np.ones(1000, dtype=bool)
    with pytest.raises(ValueError):
        fit_alarm_threshold(scores, event, valid)
    threshold = fit_alarm_threshold(scores, event, valid, score_kind='ranking')
    assert (scores >= threshold).sum() == 10
    affine = scores*3-30
    other = fit_alarm_threshold(affine, event, valid, score_kind='ranking')
    np.testing.assert_array_equal(scores >= threshold, affine >= other)
    tied = np.full(1000, 15.)
    threshold = fit_alarm_threshold(tied, event, valid, score_kind='ranking')
    assert threshold > 15. and not np.any(tied >= threshold)
    with pytest.raises(ValueError):
        fit_alarm_threshold(scores, event, valid, score_kind='unknown')
