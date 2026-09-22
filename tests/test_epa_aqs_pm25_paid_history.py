"""Paid-window semantics, independent of datasets or a fitted estimator."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import who_rolling_label
from autorole.data.epa_aqs_pm25_paid_history import PaidWindow, replay_paid_history


def test_cold_start_failed_attempt_and_window_expiry():
    history = PaidWindow(nodes=3, budget=2, window=3)
    assert history.view().hours.tolist() == [-3, -2, -1]
    history.advance(0, [0, 2], [10., np.nan])
    view = history.view()
    assert view.total_attempts == 2 and view.total_successes == 1
    assert view.attempted[-1].tolist() == [True, False, True]
    assert view.known_counts.tolist() == [1, 0, 0]
    assert view.hours.tolist() == [-2, -1, 0]
    for hour in range(1, 4):
        history.advance(hour, [1, 2], [20., 30.])
    view = history.view()
    assert view.known_counts.tolist() == [0, 3, 3]
    assert view.total_attempts == 8 and view.total_successes == 7
    assert np.isnan(view.paid_sample_mean[0])
    np.testing.assert_array_equal(view.paid_sample_mean[1:], [20., 30.])


def test_snapshot_cannot_change_retained_state_and_reset_is_cold():
    history = PaidWindow(nodes=3, budget=2, window=3)
    history.advance(0, [0, 1], [2., 3.])
    view = history.view()
    for array in (view.values, view.attempted, view.hours):
        assert not array.flags.writeable
    view.values.setflags(write=True)
    view.values[:] = 99
    assert history.view().values[-1, 0] == 2
    cold = PaidWindow(nodes=3, budget=2, window=3).view()
    assert cold.total_attempts == 0 and not cold.known_counts.any()


@pytest.mark.parametrize('hour, nodes, values', [
    (1, [0, 1], [1, 2]), (0, [0, 0], [1, 2]),
    (0, [0], [1]), (0, [0, 3], [1, 2]),
    (0, [True, 1], [1, 2]), (0, [0., 1.], [1, 2]),
    (0, [0, 1], [np.inf, 2]), (0, [0, 1], [[1, 2]]),
    (0, [0, 1], [1j, 2]),
])
def test_invalid_acquisition_is_atomic(hour, nodes, values):
    history = PaidWindow(nodes=3, budget=2, window=3)
    with pytest.raises(ValueError):
        history.advance(hour, nodes, values)
    assert history.view().total_attempts == 0
    assert not history.view().known_counts.any()


def _adaptive_action(hour, history):
    # No current raw data or availability enters this callback.
    if hour and history.values[-1, 0] > 5:
        return [0, 2]
    return [0, 1]


def test_replay_decision_cut_hidden_value_and_missingness_invariance():
    raw = np.ones((12, 3))
    raw[4, 0] = 10
    original = replay_paid_history(raw, budget=2, policy=_adaptive_action, window=3)
    assert original.attempted[4].tolist() == [True, True, False]
    assert original.attempted[5].tolist() == [True, False, True]
    poisoned = raw.copy()
    poisoned[~original.attempted] = np.nan
    rerun = replay_paid_history(poisoned, budget=2, policy=_adaptive_action, window=3)
    np.testing.assert_array_equal(original.attempted, rerun.attempted)
    np.testing.assert_array_equal(original.values, rerun.values)
    future = raw.copy()
    future[6:] = 999
    changed = replay_paid_history(future, budget=2, policy=_adaptive_action, window=3)
    np.testing.assert_array_equal(original.attempted[:7], changed.attempted[:7])
    assert changed.total_attempts == 24


def test_partial_paid_mean_cannot_identify_complete_raw_rolling_truth():
    # Identical acquired observations; two different evaluator-only 24h means.
    benign = np.ones((24, 3))
    elevated = benign.copy()
    elevated[:18, 1:] = 30
    policy = lambda hour, history: [0] if hour < 18 else [1]
    first = replay_paid_history(benign, budget=1, policy=policy)
    second = replay_paid_history(elevated, budget=1, policy=policy)
    np.testing.assert_array_equal(first.values, second.values)
    assert benign[:, 1].mean() < 15 < elevated[:, 1].mean()
    assert first.final_view.known_counts[1] == 6
    assert first.final_view.paid_sample_mean[1] == 1
    assert second.final_view.paid_sample_mean[1] == 1
    labels = []
    for values in (benign, elevated):
        arrays = (np.zeros((3, 2)), values.copy(), np.ones_like(values, dtype=bool),
                  np.full(values.shape, '', dtype=object))
        for array in arrays:
            array.setflags(write=False)
        trace = EPAAQSFieldTrace(
            'philadelphia', 2022,
            tuple(datetime(2022, 1, 1, tzinfo=timezone.utc) + timedelta(hours=h)
                  for h in range(24)), ('a', 'b', 'c'), *arrays, {},
        )
        labels.append(who_rolling_label(trace, threshold=15, window=24,
                                        minimum_observed=18, minimum_nodes=2))
    assert labels[0].field_valid[-1] and labels[1].field_valid[-1]
    assert not labels[0].field_event[-1] and labels[1].field_event[-1]


def test_replay_budget_and_first_action_never_depend_on_raw_values():
    low = replay_paid_history(np.zeros((48, 11)), budget=4,
                              policy=lambda hour, view: [(4 * hour + j) % 11 for j in range(4)])
    assert low.total_attempts == 192
    np.testing.assert_array_equal(low.attempted.sum(axis=1), np.full(48, 4))
    assert low.final_view.values.shape == (24, 11)


def test_successor_paid_history_and_resource_boundaries():
    config = yaml.safe_load(Path('configs/tasks/epa_aqs_pm25_partial_history_feasibility.yaml').read_text())
    assert config['acquisition']['attempts_per_hour'] == 4
    assert config['truth']['paid_sample_mean_is_not_raw_rolling_truth']
    if config['before_any_native_replay']['unresolved']:
        assert not config['resources']['native_replay_authorized_by_this_design_stage']
    assert config['resources']['workers'] == config['resources']['numerical_threads'] == 1
