from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import autorole.data.indoor_spatial_observed_residual_experiment as experiment
from autorole.data.indoor_spatial_received_temporal_experiment import _assert_full_temporal_parent_replay


NAMES = ['temperature_c', 'humidity_percent']


def _config(**overrides):
    value = {'models': list(experiment.ARMS), 'schedules': [experiment.SCHEDULE],
             'roster_seeds': [2026090801, 2026090802], 'campaigns': ['Sample00', 'Sample01'],
             'channels': NAMES, 'node_count': 13, 'reports_per_step': 3, 'rows_per_bin': 30,
             'cycle_steps': 104, 'pilot_steps': 417, 'maximum_projection_seconds': 180,
             'gamma': 1 / 288, 'held_opened': False, 'temporal_fullq_attribution': True,
             'temporal_adaptation': True, 'temporal_observed_residual': True,
             'day_block_steps': 288, 'block_days': [1, 3], 'bootstrap_samples': 2000,
             'bootstrap_seed': 2026090704, 'bytes_per_channel': 4, 'packet_overhead_bytes': 9,
             'reporter_copy': 'output_only'}
    value.update(overrides)
    return value


def _parents():
    return {key: ({'config': {}} if key == 'latent_parent' else {}) for key in
            ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent', 'latent_parent')}


def _adaptation():
    return {'result': {'status': 'TEMPORAL_ADAPTATION_DEVELOPMENT_COMPLETE',
                       'fits': {name: {'residual_second_moment': np.eye(13).tolist()} for name in NAMES}}}


def test_daily_weighted_bootstrap_retains_terminal_partial_day_and_matches_independent_reference():
    baseline = {'loss_sums_by_day_node_channel': [[[10.]], [[20.]], [[3.]]],
                'step_counts_by_day': [2, 2, 1], 'day_origin': 'first_post_bootstrap_step'}
    candidate = {'loss_sums_by_day_node_channel': [[[8.]], [[18.]], [[2.]]],
                 'step_counts_by_day': [2, 2, 1], 'day_origin': 'first_post_bootstrap_step'}
    config = _config(bootstrap_samples=29, bootstrap_seed=17, day_block_steps=2)
    row = experiment.daily_paired_blocks(baseline, candidate, config)['1']
    differences, counts = np.array([2., 2., 1.]), np.array([2., 2., 1.])
    draws = np.random.default_rng(17).integers(3, size=(29, 3))
    expected = differences[draws].sum(axis=1) / counts[draws].sum(axis=1)
    assert row['absolute_mse_improvement'] == pytest.approx(differences.sum() / counts.sum())
    np.testing.assert_allclose(row['absolute_95_interval'], np.quantile(expected, [.025, .975]))
    assert row['block_counts'] == [2, 2, 1]
    assert row['terminal_partial_day_retained'] is True
    assert experiment.daily_paired_blocks(baseline, candidate, config)['3']['block_counts'] == [5]


def test_daily_comparison_rejects_mismatched_step_counts():
    first = {'loss_sums_by_day_node_channel': [[[1.]]], 'step_counts_by_day': [1], 'day_origin': 'x'}
    second = {**first, 'step_counts_by_day': [2]}
    with pytest.raises(AssertionError, match='step counts'):
        experiment.daily_paired_blocks(first, second, _config())


def test_daily_aggregation_matches_perstep_bootstrap_with_unequal_effects_and_partial_tail():
    from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks
    from autorole.data.indoor_spatial_received_temporal_experiment import _daily
    rng = np.random.default_rng(12)
    baseline = rng.uniform(.1, 4., (17, 3, 2))
    candidate = rng.uniform(.2, 3., baseline.shape)
    # Deliberately large tail effect catches uniform-day weighting errors.
    candidate[-2:] *= 10
    config = _config(day_block_steps=3, bootstrap_samples=73, bootstrap_seed=21)
    actual = experiment.daily_paired_blocks(_daily(baseline, 3), _daily(candidate, 3), config)
    for days in (1, 3):
        oracle = paired_blocks(baseline.reshape(17, -1), candidate.reshape(17, -1),
                               block_steps=3 * days, samples=73, seed=21)
        for field in ('absolute_mse_improvement', 'absolute_95_interval',
                      'block_difference_sums', 'block_counts'):
            np.testing.assert_allclose(actual[str(days)][field], oracle[field], atol=1e-12, rtol=1e-12)


def test_cross_schedule_uses_interleaved_parent_not_burst_parent_sentinel():
    daily = lambda value: {'loss_sums_by_day_node_channel': [[[float(value)]], [[float(value)]]],
                           'step_counts_by_day': [288, 288], 'day_origin': 'first_postbootstrap'}
    interleaved = {'daily_losses': {'fullbank_mixture': daily(100)}}
    burst = {'daily_losses': {'fullbank_mixture': daily(1)}}
    current = {'daily_losses': {arm: daily(90) for arm in
                                ('ar2_refit_q', 'ar2_full_adapt', experiment.GATED_ARM, experiment.ARM)}}
    config = _config(bootstrap_samples=7, bootstrap_seed=3)
    actual = experiment._cross_schedule(interleaved, current, NAMES, config)
    wrong = experiment._cross_schedule(burst, current, NAMES, config)
    assert actual[experiment.ARM]['1']['absolute_mse_improvement'] == pytest.approx(10 / 288)
    assert wrong[experiment.ARM]['1']['absolute_mse_improvement'] == pytest.approx(-89 / 288)


def test_exact_original_control_comparison_rejects_a_mutated_old_arm():
    old = {'action_sha256': 'same', 'work': {'reports': 3}, 'support': {'pairs': 4},
           'truncation': {'retained_steps': 105}, 'arms': {}, 'daily_losses': {}, 'contrasts': {},
           'temporal_matrix_work': {}, 'temporal_final_states': {}}
    for arm in experiment.PARENT_ARMS:
        old['arms'][arm] = {'metric': arm}
        old['daily_losses'][arm] = {'sum': arm}
        old['temporal_matrix_work'][arm] = {'work': arm}
        old['temporal_final_states'][arm] = {'state': arm}
    replay = copy.deepcopy(old)
    _assert_full_temporal_parent_replay(replay, old)
    replay['arms']['ar2_full_adapt'] = {'metric': 'changed'}
    with pytest.raises(AssertionError, match='ar2_full_adapt'):
        _assert_full_temporal_parent_replay(replay, old)


def test_cost_abort_is_sourcefree_and_reuses_saved_fits(monkeypatch):
    prepared = (NAMES, {name: {'selection': np.zeros((106, 13)), 'replication': np.zeros((106, 13))}
                        for name in NAMES}, {name: np.ones(13) for name in NAMES}, {}, np.zeros(2), np.ones(2), [None, None])
    monkeypatch.setattr(experiment, '_prepare', lambda *args: prepared)
    monkeypatch.setattr(experiment, '_pilot', lambda *args: (181., {'sourcefree': True, 'arms_timed': list(experiment.ARMS)}))
    monkeypatch.setattr(experiment, '_phase_values', lambda *args: pytest.fail('native phase opened after cost abort'))
    result = experiment.run_observed_residual({}, {}, _parents(), _config(), np.zeros((13, 2)),
                                               burst_parent={'result': {'status': 'TEMPORAL_BURST_DEVELOPMENT_COMPLETE'}},
                                               adaptation_parent=_adaptation())
    assert result['status'] == 'OBSERVED_RESIDUAL_PILOT_COST_EXCEEDED'
    assert result['native_evaluation_executed'] is False
    assert result['fits_reused_from_adaptation_parent'] is True


def test_runner_readiness_opens_no_sources_or_results(monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('observed_residual_runner', root / 'scripts/data/run_indoor_spatial_observed_residual.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, '_load_bound_result', lambda *args: pytest.fail('readiness read a result'))
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {
        'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}
