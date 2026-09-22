"""Production-path synthetic replay; not a native performance experiment."""
import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_paid_history import PaidWindow
from autorole.data.epa_aqs_pm25_partial_history import (
    POLICIES, fit_alarm_threshold, posterior_scores, replay_window_policy,
)
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel, posterior_window


def _model():
    return GaussianWindowModel(np.full(5, 15.), np.eye(5) * 3 + np.ones((5, 5)), .85, 4)


@pytest.mark.parametrize('policy', POLICIES)
def test_all_arms_use_same_paid_window_decoder_and_charge_missing_attempts(policy):
    model = _model()
    raw = np.random.default_rng(12).normal(15, 3, (32, 5))
    raw[7:9] = np.nan
    budget = 5 if policy == 'all_nodes' else 4
    kwargs = {'static_nodes': (0, 1, 2, 3)} if policy == 'fit_static' else {}
    if policy == 'fit_periodic':
        kwargs = {'stride': 1, 'phase': 2}
    run = replay_window_policy(raw, model, policy=policy, budget=budget, **kwargs)
    assert run.total_attempts == 32 * budget
    assert run.total_successes == 30 * budget
    history = PaidWindow(nodes=5, budget=budget, window=4)
    for hour in range(len(raw)):
        selected = tuple(np.flatnonzero(run.attempted[hour]))
        history.advance(hour, selected, raw[hour, list(selected)])
        rebuilt = posterior_window(model, history.view())
        np.testing.assert_allclose(run.means[hour], rebuilt.mean[:5], atol=1e-10)
        np.testing.assert_allclose(run.variances[hour], np.diag(rebuilt.covariance)[:5], atol=1e-10)
        np.testing.assert_allclose(run.node_scores[hour], posterior_scores(rebuilt), atol=1e-10)
    expected = np.sort(run.node_scores, axis=1)[:, -2]
    np.testing.assert_array_equal(run.field_scores, expected)


@pytest.mark.parametrize('policy', ['variance', 'threshold_brier'])
def test_production_replay_hidden_missingness_and_future_invariance(policy):
    raw = np.random.default_rng(16).normal(15, 4, (32, 5))
    first = replay_window_policy(raw, _model(), policy=policy)
    poisoned = raw.copy()
    poisoned[~first.attempted] = np.nan
    changed = replay_window_policy(poisoned, _model(), policy=policy)
    np.testing.assert_array_equal(first.attempted, changed.attempted)
    np.testing.assert_array_equal(first.field_scores, changed.field_scores)
    poisoned = raw.copy()
    poisoned[12:] += 100
    future = replay_window_policy(poisoned, _model(), policy=policy)
    np.testing.assert_array_equal(first.attempted[:13], future.attempted[:13])
    np.testing.assert_array_equal(first.field_scores[:12], future.field_scores[:12])
    assert np.isfinite(future.field_scores).all()


def test_alarm_ties_and_zero_alarm_boundary_do_not_exceed_calibration_budget():
    valid = np.ones(1000, dtype=bool)
    event = np.zeros(1000, dtype=bool)
    score = np.arange(1000) / 1000
    threshold = fit_alarm_threshold(score, event, valid)
    assert (score >= threshold).sum() == 10
    tied = np.ones(1000)
    threshold = fit_alarm_threshold(tied, event, valid)
    assert threshold > 1 and not np.any(tied >= threshold)
    with pytest.raises(ValueError):
        fit_alarm_threshold(score[:99], event[:99], valid[:99])


def test_invalid_alarm_rows_and_reference_budget_fail_closed():
    with pytest.raises(ValueError):
        replay_window_policy(np.ones((24, 5)), _model(), policy='all_nodes', budget=4)
    with pytest.raises(ValueError):
        fit_alarm_threshold(np.full(100, np.nan), np.zeros(100, dtype=bool), np.ones(100, dtype=bool))


def test_11node_24hour_window_six_arm_production_smoke():
    model = GaussianWindowModel(np.full(11, 15.), np.eye(11) * 3 + np.ones((11, 11)), .85)
    raw = np.random.default_rng(42).normal(15, 3, (48, 11))
    raw[::11, 3] = np.nan
    for policy in POLICIES:
        budget = 11 if policy == 'all_nodes' else 4
        kwargs = {'static_nodes': (0, 1, 2, 3)} if policy == 'fit_static' else {}
        if policy == 'fit_periodic':
            kwargs = {'stride': 1, 'phase': 2}
        run = replay_window_policy(raw, model, policy=policy, budget=budget, **kwargs)
        assert run.total_attempts == 48 * budget
        assert np.isfinite(run.field_scores).all()
        assert (run.variances > 0).all()
