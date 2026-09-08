import numpy as np
import pytest

import autorole.data.indoor_spatial_latent_feedback as feedback
from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel


def _config():
    return {'gamma': 1 / 288,
            'modes': ['fixed', 'variance_only', 'full', 'exchangeable'],
            'correlation_structure': 'exchangeable', 'schedules': ['pair_balanced_13'],
            'reporter_copies': ['state_and_output', 'output_only'],
            'roster_seeds': [2026090801, 2026090802], 'maximum_projection_seconds': 180,
            'day_block_steps': 2, 'block_days': [1], 'bootstrap_samples': 4,
            'bootstrap_seed': 9}


def _parent():
    return {'result': {'status': 'STRUCTURED_CORRELATION_DEVELOPMENT_COMPLETE',
                       'rosters': {f'seed_{seed}': {'phases': {}}
                                   for seed in (2026090801, 2026090802)}}}


def test_design_is_bounded_to_predeclared_modes_seeds_and_copy_conventions():
    feedback._require_design(_config())
    for key, value in (
            ('modes', ['fixed', 'variance_only', 'full']),
            ('schedules', ['adjacent_balanced_13']),
            ('reporter_copies', ['output_only', 'state_and_output']),
            ('roster_seeds', [2026090801]),
    ):
        changed = _config()
        changed[key] = value
        with pytest.raises(ValueError, match='fixed bounds'):
            feedback._require_design(changed)


def test_cost_abort_happens_before_native_phase_matrix(monkeypatch):
    monkeypatch.setattr(feedback, '_prepare', lambda *args: (
        ['a'], {'a': {}}, {}, {}, np.array([0.]), np.array([1.]), []))
    monkeypatch.setattr(feedback, '_pilot', lambda *args: (180.1, {'sourcefree': True}))
    monkeypatch.setattr(feedback, '_phase_matrix', lambda *args: pytest.fail('native phases must not run'))
    result = feedback.run_latent_feedback({}, {}, {}, {}, {}, {}, {}, _config(), np.zeros((13, 2)),
                                          structured_parent=_parent())
    assert result['status'] == 'LATENT_REPORTER_FEEDBACK_PILOT_COST_EXCEEDED'
    assert result['native_evaluation_executed'] is False
    assert 'phases' not in result


def test_calibration_requires_completed_parent_before_preparing_sources(monkeypatch):
    config = dict(_config(), innovation_diagnostics=True, pilot_steps=512, day_block_steps=288)
    monkeypatch.setattr(feedback, '_prepare', lambda *args: pytest.fail('must reject before prepare'))
    with pytest.raises(ValueError, match='frozen latent feedback parent'):
        feedback.run_latent_feedback({}, {}, {}, {}, {}, {}, {}, config, np.zeros((13, 2)),
                                     structured_parent=_parent())


def test_legacy_parent_metrics_and_contrasts_are_exact_replay_controls():
    row = {'action_sha256': 'a', 'work': {'reports': 3}, 'support': {'pairs': 1},
           'truncation': {'retained_steps': 27},
           'arms': {arm: {'metric': arm} for arm in feedback._ARMS},
           'contrasts': {'full_vs_fixed': {'pooled': 1}}}
    feedback._assert_legacy_replay(row, row)
    changed = {**row, 'arms': {**row['arms'], 'full': {'metric': 'changed'}}}
    with pytest.raises(AssertionError, match='full arm'):
        feedback._assert_legacy_replay(changed, row)


def test_across_copy_orientation_is_legacy_minus_output_only_and_keeps_common_mask():
    actions = np.ones((5, 2), dtype=bool)
    actions[1, 0] = False
    losses = {'state_and_output': {arm: np.full((4, 2, 1), 5.) for arm in feedback._ARMS},
              'output_only': {arm: np.full((4, 2, 1), 3.) for arm in feedback._ARMS}}
    result = feedback._across_copy(losses, type('Trace', (), {'actions': actions})(), ['a'], _config())
    cell = result['exchangeable']
    assert cell['reference'] == 'state_and_output'
    assert cell['candidate'] == 'output_only'
    assert cell['paired']['pooled']['1']['absolute_mse_improvement'] == pytest.approx(2.)
    assert cell['common_unreported']['cells'] == 1


def test_completed_result_retains_each_seed_and_each_copy(monkeypatch):
    config = _config()
    monkeypatch.setattr(feedback, '_prepare', lambda *args: (
        ['a'], {'a': {}}, {}, {}, np.array([0.]), np.array([1.]), []))
    monkeypatch.setattr(feedback, '_pilot', lambda *args: (1., {'sourcefree': True}))
    calls = []
    def matrix(*args):
        roster = args[-2]
        calls.append(roster.copy())
        return {'selection': {}, 'replication': {}}
    monkeypatch.setattr(feedback, '_phase_matrix', matrix)
    parent = _parent()
    result = feedback.run_latent_feedback({}, {}, {}, {}, {}, {}, {}, config, np.zeros((13, 2)),
                                          structured_parent=parent)
    assert result['status'] == 'LATENT_REPORTER_FEEDBACK_DEVELOPMENT_COMPLETE'
    assert list(result['rosters']) == ['seed_2026090801', 'seed_2026090802']
    assert result['reporter_copies'] == ['state_and_output', 'output_only']
    assert len(calls) == 2


def _models():
    q = np.eye(13) * .25 + .015
    return [LinearFieldModel(np.zeros(13), np.eye(13), np.eye(13) * .5, q,
                             np.full(13, .03), True) for _ in range(2)]


def test_phase_matrix_replays_legacy_and_retains_actual_two_copy_fullbank_cells(monkeypatch):
    config, models = _config(), _models()
    values = np.random.default_rng(77).normal(size=(27, 13, 2))
    roster = np.random.default_rng(2026090801).permutation(13)
    trace, truncation = feedback._trimmed_pair_schedule(len(values), 'pair_balanced_13', roster=roster)
    names, bank = ['a', 'b'], {'a': (models[0],), 'b': (models[1],)}
    legacy, _ = feedback._evaluate_schedule(
        values, values, models, bank, {'a': np.ones(13), 'b': np.ones(13)}, np.ones(2), names,
        np.zeros((13, 2)), trace, {**config, 'reporter_copy': 'state_and_output'})
    legacy['truncation'] = truncation
    parent_phases = {phase: {'schedules': {'pair_balanced_13': legacy}}
                     for phase in ('selection', 'replication')}
    monkeypatch.setattr(feedback, '_phase_values', lambda *args: values)
    result = feedback._phase_matrix(
        {}, {}, names, {'a': {'selection': values[:, :, 0], 'replication': values[:, :, 0]},
                         'b': {'selection': values[:, :, 1], 'replication': values[:, :, 1]}},
        {'a': np.ones(13), 'b': np.ones(13)}, bank, np.zeros(2), np.ones(2), models, config,
        np.zeros((13, 2)), roster, parent_phases)
    row = result['selection']['schedules']['pair_balanced_13']
    assert set(row['copy_conventions']) == {'state_and_output', 'output_only'}
    assert set(row['across_copy_per_arm']) == set(feedback._ARMS)
    assert row['copy_conventions']['state_and_output']['arms'] == legacy['arms']
    assert row['copy_conventions']['state_and_output']['contrasts'] == legacy['contrasts']
    assert row['work'] == row['copy_conventions']['output_only']['work']
    assert row['support'] == row['copy_conventions']['output_only']['support']
    assert row['across_copy_per_arm']['fullbank_mixture']['paired']['pooled']['1']['absolute_mse_improvement'] != 0
    diagnosed, _ = feedback._evaluate_schedule(
        values, values, models, bank, {'a': np.ones(13), 'b': np.ones(13)}, np.ones(2), names,
        np.zeros((13, 2)), trace, {**config, 'reporter_copy': 'state_and_output', 'innovation_diagnostics': True})
    assert diagnosed['arms'] == legacy['arms']
    assert diagnosed['contrasts'] == legacy['contrasts']
    assert set(diagnosed['innovation_calibration']) == set(feedback._ARMS) - {'fullbank_mixture'}
    for stats in diagnosed['innovation_calibration'].values():
        assert stats['windows']['full']['joint_nis'][0]['total_dof'] == 26 * 3


def test_sourcefree_pilot_times_all_two_roster_by_two_copy_panels_and_scales_phases(monkeypatch):
    calls = []
    def evaluate(*args):
        calls.append(args[-1]['reporter_copy'])
        return {}, {arm: np.zeros((104, 13, 1)) for arm in feedback._ARMS}
    monkeypatch.setattr(feedback, '_evaluate_schedule', evaluate)
    clock = iter((0., 4.))
    monkeypatch.setattr(feedback.time, 'perf_counter', lambda: next(clock))
    config = _config()
    projected, pilot = feedback._pilot(
        [], {}, {'a': {'selection': np.zeros((29, 13)), 'replication': np.zeros((55, 13))}},
        {}, np.ones(1), ['a'], np.zeros((13, 2)), config,
        [np.arange(13), np.arange(12, -1, -1)])
    assert calls == ['state_and_output', 'output_only'] * 2
    assert projected == pytest.approx(4 * (27 + 53) / 105)
    assert pilot['rosters_timed'] == 2
    assert pilot['reporter_copies_timed'] == ['state_and_output', 'output_only']
