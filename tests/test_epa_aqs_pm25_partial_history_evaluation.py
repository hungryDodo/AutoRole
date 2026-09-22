"""Selection, cold-split calibration, censoring and exact paired bootstrap checks."""
from datetime import datetime, timedelta, timezone
from dataclasses import replace
import copy
import json

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_event_profile import _label_data
from autorole.data.epa_aqs_pm25_partial_history import (
    fit_annual_window_plan, fit_window_plan, fixed_grid, rolling_truth,
    replay_window_policy, sampled_current_oracle, select_fixed_plans, posterior_scores,
    _local_times,
    choose_calibration_start,
)
from autorole.data.epa_aqs_pm25_window_gaussian import fit_window_model
from autorole.data.epa_aqs_pm25_partial_history_metrics import (
    episode_table, metric_row, paired_episode_comparison,
)
from autorole.data import epa_aqs_pm25_partial_history_evaluator as evaluator


def _trace(month=1, hours=192, year=2021, deployment='philadelphia', nodes=5):
    time = np.arange(hours)
    values = 14 + 8 * np.sin(2 * np.pi * (time[:, None] - np.arange(nodes)) / 72)
    values += np.random.default_rng(7).normal(0, .2, values.shape)
    return EPAAQSFieldTrace(deployment, year,
        tuple(datetime(year, month, 1, tzinfo=timezone.utc) + timedelta(hours=int(h)) for h in time),
        tuple(f'n{i}' for i in range(nodes)), _readonly(np.zeros((nodes, 2))), _readonly(values),
        _readonly(np.ones(values.shape, dtype=bool)), _readonly(np.full(values.shape, '', dtype=object)), {})


def test_grid_search_is_exhaustive_and_matches_full_causal_replay():
    trace = _trace()
    model = fit_window_model(trace.values)
    selection = select_fixed_plans(trace, model)
    assert len(selection['candidates']) == 5 + 10
    assert len(set(selection['grid'])) == 96
    for policy in ('fit_static', 'fit_periodic'):
        kwargs = {'static_nodes': selection['static_nodes']} if policy == 'fit_static' else {
            key: selection[key] for key in ('stride', 'phase')}
        run = replay_window_policy(trace.values, model, policy=policy, **kwargs)
        row = next(row for row in selection['candidates'] if row['policy'] == policy
                   and all(row[key] == value for key, value in kwargs.items()))
        np.testing.assert_allclose(np.asarray(row['scores']), run.field_scores[selection['grid']], atol=1e-10)
        ranks = [(r['event_AP'], -r['squared_field_score_error'])
                 for r in selection['candidates'] if r['policy'] == policy]
        assert (row['event_AP'], -row['squared_field_score_error']) == max(ranks)


def test_local_standard_clock_reports_true_offset_not_relabelled_UTC():
    trace = _trace()
    trace = replace(trace, timestamps_gmt=tuple(stamp + timedelta(hours=5) for stamp in trace.timestamps_gmt))
    local = _local_times(trace, -5)
    assert local[0].isoformat() == '2021-01-01T00:00:00-05:00'
    assert local[0].astimezone(timezone.utc) == trace.timestamps_gmt[0]
    naive = replace(trace, timestamps_gmt=tuple(stamp.replace(tzinfo=None) for stamp in trace.timestamps_gmt))
    with pytest.raises(ValueError, match='timezone-aware'):
        _local_times(naive, -5)


@pytest.mark.parametrize('first_month, first_day, expected_cut', [(1, 1, 9), (10, 1, 11), (11, 16, 12)])
def test_availability_only_cut_never_reads_values_or_labels(first_month, first_day, expected_cut):
    from types import SimpleNamespace
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    late = datetime(2021, first_month, first_day, tzinfo=timezone.utc)
    observed = np.ones((8760, 5), dtype=bool)
    observed[:int((late - start).total_seconds() / 3600), 0] = False
    trace = SimpleNamespace(year=2021, observed=observed,
                            timestamps_gmt=tuple(start + timedelta(hours=h) for h in range(8760)))
    cut, checks = choose_calibration_start(trace, offset=0)
    assert cut == expected_cut and checks[-1]['fit_support_pass']
    assert not any(row['fit_support_pass'] for row in checks[:-1])
    observed[:, 0] = False
    with pytest.raises(ValueError, match='no fit-supported'):
        choose_calibration_start(trace, offset=0)


def test_fit_plan_calibration_changes_cannot_refit_the_prior_or_selectors():
    training, calibration = _trace(), _trace(month=9, hours=384)
    first = fit_window_plan(training, calibration, offset=0)
    changed_calibration = replace(calibration, values=_readonly(calibration.values * .5))
    second = fit_window_plan(training, changed_calibration, offset=0)
    np.testing.assert_array_equal(first['model'].mean, second['model'].mean)
    np.testing.assert_array_equal(first['model'].spatial_covariance, second['model'].spatial_covariance)
    assert first['selection'] == second['selection']
    assert first['thresholds'] != second['thresholds']
    for row in first['calibration'].values():
        assert row['false_alarm_hours'] <= row['negative_hours'] // 100
    with pytest.raises(ValueError):
        fit_annual_window_plan(training, offset=0)
    with pytest.raises(ValueError):
        fit_window_plan(training, _trace(month=8, hours=384), offset=0)


def test_sampled_oracle_reproduces_periodic_action_and_preserves_all_grid_rows():
    trace = _trace()
    model = fit_window_model(trace.values)
    periodic = replay_window_policy(trace.values, model, policy='public_periodic')
    oracle = sampled_current_oracle(trace, model, periodic)
    assert len(oracle['rows']) == 96 and oracle['subsets_per_valid_hour'] == 5
    assert 'NOT_A_TRAJECTORY' in oracle['role']
    assert all(row['loss_reduction'] >= -1e-10 for row in oracle['rows'] if row['valid'])
    wrong = replay_window_policy(trace.values, model, policy='fit_static', static_nodes=(0, 1, 2, 3))
    with pytest.raises(ValueError):
        sampled_current_oracle(trace, model, wrong)


def test_oracle_rejects_incorrect_reference_scores_even_when_easily_dominated():
    trace = _trace()
    model = fit_window_model(trace.values)
    periodic = replay_window_policy(trace.values, model, policy='public_periodic')
    worst_possible = 1. - rolling_truth(trace).field_event
    corrupted = replace(periodic, field_scores=_readonly(worst_possible))
    with pytest.raises(ValueError, match='reference score'):
        sampled_current_oracle(trace, model, corrupted)


def test_episode_censoring_and_inclusive_six_hour_deadline():
    valid = np.ones((30, 2), dtype=bool)
    valid[12] = False
    severity = np.zeros((30, 2))
    severity[:2] = 2  # Left-censored, not counted as a known onset.
    severity[4:12] = 2  # Right-censored; a known onset remains in denominator.
    severity[13:16] = 2  # Unknown gap, hence left-censored.
    severity[20:22] = 2  # Missed: an alarm after offset cannot count.
    alarm = np.zeros(30, dtype=bool)
    alarm[10] = True  # Exactly 6h after onset: counted.
    alarm[22] = True
    label = _label_data(severity, valid, 2)
    result = episode_table(label, alarm, ['2022-01'] * 30)
    assert result['known_onsets'] == 2 and result['left_censored_segments'] == 2
    assert result['right_censored_known_onsets'] == 1
    assert result['detected_within6h'] == 1 and result['detection_fraction6h'] == .5
    assert result['never_detected_known_onsets'] == 1


def _row(name, successes, episodes=(2, 2, 2), false_rate=.01):
    return {'policy': name, 'false_alarm_fraction': false_rate, 'episodes': {'monthly': {
        f'2022-{index+1:02d}': {'episodes': n, 'detected_by': {'6': hit}}
        for index, (hit, n) in enumerate(zip(successes, episodes))}}}


def test_paired_bootstrap_uses_episode_weighted_shared_month_draws():
    candidate = _row('threshold_brier', [2, 3, 4], (2, 3, 4))
    control = _row('fit_static', [1, 1, 2], (2, 3, 4))
    result = paired_episode_comparison(candidate, control, field='x')
    draws = np.random.default_rng(result['seed']).integers(0, 3, size=(4000, 3))
    expected = np.array([1, 2, 2])[draws].sum(axis=1) / np.array([2, 3, 4])[draws].sum(axis=1)
    np.testing.assert_array_equal(result['interval95'], np.quantile(expected, [.025, .975]))
    assert result['absolute_detection_gain'] == pytest.approx(5 / 9)
    assert result['pass']
    candidate['false_alarm_fraction'] = .02
    assert not paired_episode_comparison(candidate, control, field='x')['pass']


def test_low_support_and_denominator_changes_do_not_pass():
    candidate = _row('threshold_brier', [1, 1], (1, 1))
    control = _row('fit_static', [0, 0], (1, 1))
    assert paired_episode_comparison(candidate, control, field='x')['status'] == 'INCONCLUSIVE_EPISODE_SUPPORT'
    control['episodes']['monthly']['2022-01']['episodes'] = 2
    with pytest.raises(ValueError):
        paired_episode_comparison(candidate, control, field='x')


def test_node_missingness_strata_are_evaluator_only_and_reconstruction_units_match():
    trace = _trace()
    values = trace.values.copy()
    values[40, 0] = np.nan
    trace = replace(trace, values=_readonly(values), observed=_readonly(np.isfinite(values)))
    model = fit_window_model(values)
    run = replay_window_policy(values, model, policy='public_periodic')
    label = rolling_truth(trace)
    row = metric_row(trace, label, run, threshold=.9, months=['2021-01'] * len(values), policy='public_periodic')
    assert row['node_error']['native_incomplete']['cells'] == 24
    mask = label.node_valid
    expected = np.mean((run.means[mask] - label.severity[mask] * 15) ** 2)
    assert row['node_error']['all_valid_nodes']['MSE_ug_m3_squared'] == pytest.approx(expected)
    assert row['attempts'] == 4 * len(values)
    assert sum(row['dwell_hours']) == len(values)


@pytest.fixture(scope='module')
def prepared_fields():
    # One synthetic fitted prior is cloned only to exercise field identity and
    # assembly. No result from this fixture can pass the native admission gate.
    plan = fit_window_plan(_trace(), _trace(month=9, hours=384), offset=0)
    prepared = {}
    for spec in evaluator.field_specs():
        trace = _trace(year=spec['evaluation_year'], deployment=spec['evaluation_deployment'])
        local_plan = {**plan, 'deployment': spec['fit_deployment'], 'fit_year': spec['fit_year']}
        prepared[spec['id']] = (trace, local_plan)
    return prepared


def test_complete_synthetic_matrix_and_all_diagnostic_boundaries(prepared_fields):
    result = evaluator.evaluate_window_matrix(prepared_fields, require_annual=False)
    assert len(result['fits']) == 3 and len(result['fields']) == 4
    assert len(result['rows']) == 24 and len(result['comparisons']) == 16
    assert len(result['mechanism_checks']) == 4
    assert result['decision'] == 'SOURCE_FREE_SHAPE_CHECK_ONLY' and not result['pass']
    assert not result['held_values_opened']
    for row in result['rows']:
        assert row['attempts'] == 192 * (5 if row['policy'] == 'all_nodes' else 4)
        assert row['budget_matched'] == (row['policy'] != 'all_nodes')
    for row in result['mechanism_checks'].values():
        assert row['hidden_value_and_missingness_prefix_invariance']
        assert row['future_value_action_prefix_invariance']
        assert row['observation_conditioned_action_difference']
    json.dumps(result, allow_nan=False)


def test_matrix_rejects_missing_fields_short_native_and_changed_fit_reuse(prepared_fields):
    with pytest.raises(ValueError, match='annual'):
        evaluator.evaluate_window_matrix(prepared_fields)
    first, second = list(prepared_fields)[:2]
    missing = {key: value for key, value in prepared_fields.items() if key != first}
    with pytest.raises(ValueError, match='roster'):
        evaluator.evaluate_window_matrix(missing, require_annual=False)
    changed = dict(prepared_fields)
    trace, plan = changed[second]
    plan = copy.deepcopy(plan)
    plan['thresholds']['threshold_brier'] += .01
    changed[second] = trace, plan
    with pytest.raises(ValueError, match='reuse'):
        evaluator.evaluate_window_matrix(changed, require_annual=False)


def test_native_preparation_caches_the_complete_fit_plan(monkeypatch, prepared_fields):
    traces, calls = {}, []
    for spec in evaluator.field_specs():
        for kind in ('fit', 'evaluation'):
            key = spec[f'{kind}_deployment'], spec[f'{kind}_year']
            traces[key] = _trace(year=key[1], deployment=key[0])
    def fitted(trace, *, offset):
        calls.append((trace.deployment, trace.year))
        return {'identity': calls[-1], 'thresholds': object(), 'offset': offset}
    monkeypatch.setattr(evaluator, 'fit_annual_window_plan', fitted)
    prepared = evaluator.prepare_window_fields(traces)
    first, second = list(prepared)[:2]
    assert len(calls) == 3 and prepared[first][1] is prepared[second][1]
