import numpy as np
import pytest

from autorole.data import indoor_spatial_temporal_burst as burst


NAMES = ['temperature_c', 'humidity_percent']


def _config(**overrides):
    value = {
        'models': list(burst.ARMS), 'schedules': list(burst.SCHEDULES),
        'roster_seeds': list(burst.ROSTER_SEEDS), 'campaigns': ['Sample00', 'Sample01'],
        'channels': NAMES, 'node_count': 13, 'reports_per_step': 3, 'rows_per_bin': 30,
        'cycle_steps': 104, 'pilot_steps': 417, 'maximum_projection_seconds': 240,
        'gamma': 1 / 288, 'held_opened': False, 'temporal_fullq_attribution': True,
        'temporal_adaptation': True, 'day_block_steps': 288, 'block_days': [1, 3],
        'bootstrap_samples': 2000, 'bootstrap_seed': 2026090704, 'bytes_per_channel': 4,
        'packet_overhead_bytes': 9, 'reporter_copy': 'output_only',
        'truncation': 'Both_schedules_use_same_bootstrap_plus_whole104step_prefix;24reports_pernode_and4_perpair_percycle.',
    }
    value.update(overrides)
    return value


def _parents():
    return {key: ({'config': {}} if key == 'latent_parent' else {}) for key in
            ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent', 'latent_parent')}


def _adaptation():
    return {'result': {'status': 'TEMPORAL_ADAPTATION_DEVELOPMENT_COMPLETE',
                       'fits': {name: {'frozen': name, 'residual_second_moment': np.eye(13).tolist()}
                                for name in NAMES}}}


def _prepared():
    splits = {name: {'selection': np.zeros((106, 13)), 'replication': np.zeros((106, 13))}
              for name in NAMES}
    return NAMES, splits, {name: np.ones(13) for name in NAMES}, {}, np.zeros(2), np.ones(2), [None, None]


def test_whole_104_prefix_roster_and_matched_pair_budget():
    roster = np.random.default_rng(burst.ROSTER_SEEDS[1]).permutation(13)
    for policy in burst.SCHEDULES:
        trace, cut = burst._trimmed_burst_schedule(251, policy, roster=roster)
        assert cut['retained_steps'] == 209
        assert cut['dropped_terminal_steps'] == 42
        assert cut['reports_per_node_per_cycle'] == 24
        assert cut['reports_per_pair_per_cycle'] == 4
        assert np.all(trace.actions[1:].sum(axis=1) == 3)
        assert np.array_equal(trace.actions[1:].sum(axis=0), np.full(13, 48))
        steady = trace.actions[1:].astype(np.int64)
        pairs = (steady.T @ steady)[np.triu_indices(13, 1)]
        assert np.array_equal(pairs, np.full(78, 8))
        assert cut['label_to_physical_permutation'] == roster.tolist()


def test_interaction_sign_is_direct_difference_and_has_no_relative_statistic():
    # Fixed common-Q minus adapted gain: burst=4, interleaved=1, interaction=+3.
    interleaved = {'ar2_refit_q': np.full((6, 13, 2), 8.), 'ar2_full_adapt': np.full((6, 13, 2), 7.)}
    burst_losses = {'ar2_refit_q': np.full((6, 13, 2), 10.), 'ar2_full_adapt': np.full((6, 13, 2), 6.)}
    row = burst._adaptation_interaction(interleaved, burst_losses, NAMES, _config())
    assert row['paired']['pooled']['1']['absolute_mse_improvement'] == pytest.approx(3.)
    assert row['relative_mse_interpretation'] is False
    assert 'relative_mse_improvement_percent' not in row['paired']['pooled']['1']
    assert row['paired']['channels']['temperature_c']['3']['absolute_mse_improvement'] == pytest.approx(3.)


def test_parent_status_rejects_before_frozen_prepare(monkeypatch):
    monkeypatch.setattr(burst, '_prepare', lambda *args: pytest.fail('invalid parent must reject before preparation'))
    with pytest.raises(ValueError, match='complete temporal adaptation parent'):
        burst.run_temporal_burst({}, {}, _parents(), _config(), np.zeros((13, 2)), adaptation_parent={'result': {}})


def test_cost_abort_is_sourcefree_and_does_not_open_native_phases(monkeypatch):
    monkeypatch.setattr(burst, '_prepare', lambda *args: _prepared())
    monkeypatch.setattr(burst, '_pilot', lambda *args: (241., {'sourcefree': True}))
    monkeypatch.setattr(burst, '_phase_values', lambda *args: pytest.fail('cost gate must not open native phases'))
    result = burst.run_temporal_burst({}, {}, _parents(), _config(), np.zeros((13, 2)), adaptation_parent=_adaptation())
    assert result['status'] == 'TEMPORAL_BURST_PILOT_COST_EXCEEDED'
    assert result['native_evaluation_executed'] is False
    assert result['fits_reused_from_adaptation_parent'] is True


def test_native_panel_uses_saved_fits_and_same_104_prefix(monkeypatch):
    saved = _adaptation()['result']['fits']
    seen = []
    monkeypatch.setattr(burst, '_prepare', lambda *args: _prepared())
    monkeypatch.setattr(burst, '_pilot', lambda *args: (0., {'sourcefree': True}))
    monkeypatch.setattr(burst, '_phase_values', lambda *args: np.zeros((106, 13, 2)))

    def evaluate(values, old_values, common, bank, scales, shared, names, positions, trace, fits, config, full_q, **kwargs):
        assert fits is saved
        assert set(full_q) == set(NAMES)
        assert kwargs == {'selected_arms': burst.ARMS, 'return_losses': True}
        assert len(values) == len(old_values) == 105
        assert trace.actions.shape == (105, 13)
        seen.append(trace.selector)
        losses = {arm: np.full((104, 13, 2), index + 1., dtype=float)
                  for index, arm in enumerate(burst.ARMS)}
        return {'arms': {}, 'daily_losses': {}, 'work': {}, 'temporal_matrix_work': {},
                'temporal_final_states': {}, 'support': {}}, losses

    monkeypatch.setattr(burst, '_evaluate', evaluate)
    result = burst.run_temporal_burst({}, {}, _parents(), _config(), np.zeros((13, 2)), adaptation_parent={'result': {
        'status': 'TEMPORAL_ADAPTATION_DEVELOPMENT_COMPLETE', 'fits': saved}})
    assert result['status'] == 'TEMPORAL_BURST_DEVELOPMENT_COMPLETE'
    assert len(seen) == 8  # two schedules × two phases × two rosters
    assert result['rosters']['seed_2026090801']['phases']['selection']['schedules'][
        'pair_burst4_13']['truncation']['retained_steps'] == 105


def test_complete_daily_prefix_check_rejects_changed_or_missing_blocks():
    import copy
    daily = {arm: {'step_counts_by_day': [288, 288, 50],
                  'loss_sums_by_day_node_channel': [[[1.]], [[2.]], [[3.]]]}
             for arm in burst.ARMS}
    parent, row = {'daily_losses': daily}, {'daily_losses': copy.deepcopy(daily)}
    row['daily_losses'][burst.ARMS[0]]['loss_sums_by_day_node_channel'][-1] = [[999.]]
    burst._assert_interleaved_parent_daily_prefix(row, parent, loss_steps=600, config=_config())
    row['daily_losses'][burst.ARMS[0]]['loss_sums_by_day_node_channel'][0] = [[999.]]
    with pytest.raises(AssertionError, match='prefix changed'):
        burst._assert_interleaved_parent_daily_prefix(row, parent, loss_steps=600, config=_config())
    with pytest.raises(AssertionError, match='incomplete'):
        burst._assert_interleaved_parent_daily_prefix(row, parent, loss_steps=1200, config=_config())


def test_sourcefree_pilot_times_all_schedules_rosters_and_interactions(monkeypatch):
    seen = []
    def evaluate(values, old_values, common, bank, scales, shared, names, positions, trace, *args, **kwargs):
        assert not values.any() and not old_values.any()
        assert len(values) == 417
        assert kwargs['selected_arms'] == burst.ARMS
        seen.append(trace.selector)
        return {'support': {}}, {arm: np.zeros((416, 13, 2)) for arm in burst.ARMS}
    monkeypatch.setattr(burst, '_evaluate', evaluate)
    names, splits, scales, bank, _, shared, common = _prepared()
    projection, pilot = burst._pilot(common, bank, splits, scales, shared, names, np.zeros((13, 2)),
        _adaptation()['result']['fits'], _config(), [np.arange(13), np.arange(13)[::-1]])
    assert len(seen) == 4 and set(seen) == set(burst.SCHEDULES)
    assert projection >= 0 and pilot['sourcefree'] and pilot['metrics_timed']


def test_runner_readiness_never_opens_sources_or_results(monkeypatch, capsys):
    import importlib.util
    import json
    from pathlib import Path
    import autorole.data.indoor_spatial_patterns_loader as loader
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('temporal_burst_runner',
        root / 'scripts/data/run_indoor_spatial_temporal_burst.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    def forbidden(*args, **kwargs):
        raise AssertionError('readiness must not access source/results/output')
    monkeypatch.setattr(loader, 'load_development_campaign', forbidden)
    monkeypatch.setattr(runner, '_load_bound_result', forbidden)
    monkeypatch.setattr(runner, '_exclusive_json', forbidden)
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {
        'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}
