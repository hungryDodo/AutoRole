import numpy as np
import pytest

import autorole.data.indoor_spatial_pair_observation as pair_module
from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_pair_observation import (
    _adaptation_interaction, _evaluate_schedule, _pilot, _schedule_support, _trimmed_pair_schedule,
)
from autorole.data.indoor_spatial_received_covariance import adaptive_received


def _config():
    return {'gamma': 1 / 288, 'modes': ['fixed', 'variance_only', 'full'],
            'schedules': ['pair_balanced_13', 'adjacent_balanced_13'], 'node_count': 13,
            'cycle_steps': 26, 'truncation': 'bootstrap_plus_whole26step_cycles_only_terminal_remainder',
            'day_block_steps': 4, 'block_days': [1, 3], 'bootstrap_samples': 20,
            'bootstrap_seed': 3, 'maximum_projection_seconds': 180}


def _models():
    nodes = 13
    q = np.eye(nodes) * .25 + .015
    return [LinearFieldModel(np.zeros(nodes), np.eye(nodes), np.eye(nodes) * .6, q,
                             np.full(nodes, .03), True) for _ in range(2)]


def test_whole_cycle_trimming_preserves_n13_k3_budget_and_reports_pair_gap_support():
    pair, pair_meta = _trimmed_pair_schedule(58, 'pair_balanced_13')
    adjacent, adjacent_meta = _trimmed_pair_schedule(58, 'adjacent_balanced_13')
    assert pair_meta['source_steps'] == 58
    assert pair_meta['retained_steps'] == 53
    assert pair_meta['dropped_terminal_steps'] == 5
    assert pair_meta['steady_cycles'] == 2
    assert adjacent_meta == pair_meta
    for trace in (pair, adjacent):
        np.testing.assert_array_equal(trace.actions[1:].sum(axis=1), np.full(52, 3))
        np.testing.assert_array_equal(trace.actions[1:].sum(axis=0), np.full(13, 12))
    pair_support, adjacent_support = _schedule_support(pair.actions), _schedule_support(adjacent.actions)
    assert pair_support['same_step_unordered_pair_support']['zero_pairs'] == 0
    assert adjacent_support['same_step_unordered_pair_support']['zero_pairs'] == 52
    assert adjacent_support['inter_report_gap_min_median_max'] == [4, 4.0, 5]


def test_nonnegative_interaction_has_declared_pair_minus_adjacent_sign_identity():
    shape = (8, 2, 2)
    pair = {'variance_only': np.full(shape, 10.), 'full': np.full(shape, 7.)}
    adjacent = {'variance_only': np.full(shape, 10.), 'full': np.full(shape, 9.)}
    result = _adaptation_interaction(pair, adjacent, ['a', 'b'], _config())
    # (10 - 7) - (10 - 9) = +2, represented as (10 + 9) - (7 + 10).
    assert result['paired']['pooled']['1']['absolute_mse_improvement'] == pytest.approx(2.)
    assert result['positive_effect'].startswith('larger full-vs-variance')
    assert 'relative sum-loss denominator' in result['primary_effect']


def test_pair_schedule_filter_bank_metrics_and_hidden_input_boundary():
    rng, trace, config = np.random.default_rng(8), _trimmed_pair_schedule(29, 'pair_balanced_13')[0], _config()
    values = rng.normal(size=(29, 13, 2))
    retained_values = values[:27]
    models, positions = _models(), np.zeros((13, 2))
    bank = {'a': (models[0],), 'b': (models[1],)}
    row, losses = _evaluate_schedule(
        retained_values, retained_values, models, bank, {'a': np.ones(13), 'b': np.ones(13)},
        np.ones(2), ['a', 'b'], positions, trace, config)
    assert set(row['arms']) == {'fixed', 'variance_only', 'full', 'fullbank_mixture'}
    assert set(row['contrasts']) >= {'full_vs_variance_only', 'full_vs_fixed', 'fixed_vs_fullbank'}
    assert row['support']['same_step_unordered_pair_support']['pairs_with_support'] == 78
    assert all(loss.shape == (26, 13, 2) for loss in losses.values())

    hidden = retained_values.copy()
    hidden[~trace.actions] = np.nan
    reference = adaptive_received(retained_values, models, trace.actions, mode='full', gamma=config['gamma'])
    missing = adaptive_received(hidden, models, trace.actions, mode='full', gamma=config['gamma'])
    np.testing.assert_array_equal(missing['base'], reference['base'])
    np.testing.assert_array_equal(missing['q_history'], reference['q_history'])

def test_combined_roster_pilot_counts_all_four_schedule_panels_once(monkeypatch):
    config, positions = _config(), np.zeros((13, 2))
    losses = {mode: np.zeros((104, 13, 2)) for mode in ('fixed', 'variance_only', 'full', 'fullbank_mixture')}
    monkeypatch.setattr(pair_module, '_evaluate_schedule', lambda *args: ({}, losses))
    clock = iter((0., 1.))
    monkeypatch.setattr(pair_module.time, 'perf_counter', lambda: next(clock))
    projected, pilot = _pilot(
        _models(), {'a': (_models()[0],), 'b': (_models()[1],)},
        {'a': {'selection': np.zeros((29, 13)), 'replication': np.zeros((29, 13))}},
        {'a': np.ones(13), 'b': np.ones(13)}, np.ones(2), ['a', 'b'], positions, config,
        rosters=(np.arange(13), np.arange(12, -1, -1)))
    # One elapsed second already timed both schedules under both rosters.
    assert projected == pytest.approx(54 / 105)
    assert pilot == {'requested_steps': 128, 'whole_cycle_retained_steps': 105,
                     'dropped_terminal_steps': 23, 'schedules_timed': ['pair_balanced_13', 'adjacent_balanced_13'],
                     'rosters_timed': 2}


def test_roster_mapping_moves_only_schedule_labels_to_physical_nodes():
    base, _ = _trimmed_pair_schedule(27, 'pair_balanced_13')
    roster = np.array([5, 2, 12, 0, 8, 4, 10, 1, 9, 3, 11, 6, 7])
    remapped, metadata = _trimmed_pair_schedule(27, 'pair_balanced_13', roster=roster)
    expected = np.zeros_like(base.actions)
    expected[:, roster] = base.actions
    np.testing.assert_array_equal(remapped.actions, expected)
    np.testing.assert_array_equal(remapped.actions[1:].sum(axis=1), np.full(26, 3))
    np.testing.assert_array_equal(remapped.actions[1:].sum(axis=0), np.full(13, 6))
    assert metadata['label_to_physical_permutation'] == roster.tolist()
    identity, identity_metadata = _trimmed_pair_schedule(27, 'pair_balanced_13', roster=np.arange(13))
    np.testing.assert_array_equal(identity.actions, base.actions)
    assert identity.action_sha256 == base.action_sha256
    assert identity_metadata['label_to_physical_permutation'] == list(range(13))
    with pytest.raises(ValueError, match='roster'):
        _trimmed_pair_schedule(27, 'pair_balanced_13', roster=np.arange(13) + .5)


def test_roster_schedule_wiring_never_permutates_values_or_models():
    rng, config = np.random.default_rng(13), _config()
    values = rng.normal(size=(27, 13, 2))
    models = _models()
    value_before = values.copy()
    model_before = [(model.initial_covariance.copy(), model.process_covariance.copy()) for model in models]
    roster = np.random.default_rng(2026090801).permutation(13)
    trace, _ = _trimmed_pair_schedule(27, 'adjacent_balanced_13', roster=roster)
    _evaluate_schedule(values, values, models, {'a': (models[0],), 'b': (models[1],)},
                       {'a': np.ones(13), 'b': np.ones(13)}, np.ones(2), ['a', 'b'],
                       np.zeros((13, 2)), trace, config)
    np.testing.assert_array_equal(values, value_before)
    for model, (initial, process) in zip(models, model_before, strict=True):
        np.testing.assert_array_equal(model.initial_covariance, initial)
        np.testing.assert_array_equal(model.process_covariance, process)


def test_roster_wrapper_aborts_after_combined_pilot_before_any_outcome_matrix(monkeypatch):
    seen = {}
    monkeypatch.setattr(pair_module, '_prepare', lambda *args: ('a', {'a': {}}, {}, {}, np.array([0.]),
                        np.array([1.]), []))
    def pilot(*args, rosters):
        seen['rosters'] = rosters
        return 181., {'rosters_timed': len(rosters)}
    monkeypatch.setattr(pair_module, '_pilot', pilot)
    monkeypatch.setattr(pair_module, '_result_matrix', lambda *args, **kwargs: pytest.fail('outcomes must not run'))
    result = pair_module.run_pair_roster_validation(
        {}, {}, {}, {}, {}, {}, {}, {'roster_seeds': [2026090801, 2026090802],
                                      'maximum_projection_seconds': 180}, np.zeros((13, 2)))
    assert result['status'] == 'PAIR_ROSTER_VALIDATION_PILOT_COST_EXCEEDED'
    assert len(seen['rosters']) == 2
    assert result['native_evaluation_executed'] is False


def test_exchangeable_arm_preserves_old_schedule_controls_and_adds_fixed_comparison():
    values = np.random.default_rng(22).normal(size=(27, 13, 2))
    models, config = _models(), _config()
    trace = _trimmed_pair_schedule(27, 'pair_balanced_13')[0]
    args = (values, values, models, {'a': (models[0],), 'b': (models[1],)},
            {'a': np.ones(13), 'b': np.ones(13)}, np.ones(2), ['a', 'b'], np.zeros((13, 2)), trace)
    old, old_losses = _evaluate_schedule(*args, config)
    config.update(correlation_structure='exchangeable', modes=[*config['modes'], 'exchangeable'])
    pair_module._require_design(config)
    new, losses = _evaluate_schedule(*args, config)
    for arm, expected in old['arms'].items():
        assert new['arms'][arm] == expected
        np.testing.assert_array_equal(losses[arm], old_losses[arm])
    for contrast, expected in old['contrasts'].items():
        assert new['contrasts'][contrast] == expected
    assert set(new['contrasts']) >= {'exchangeable_vs_fixed', 'exchangeable_vs_variance_only',
                                   'exchangeable_vs_full', 'exchangeable_vs_fullbank'}
    direct = adaptive_received(values, models, trace.actions, mode='exchangeable', gamma=1 / 288)
    np.testing.assert_array_equal(losses['exchangeable'], (direct['base'] - values[1:]) ** 2)


def test_structured_requires_parent_and_cost_abort_precedes_outcomes(monkeypatch):
    config = {**_config(), 'correlation_structure': 'exchangeable',
              'modes': ['fixed', 'variance_only', 'full', 'exchangeable'],
              'roster_seeds': [2026090801, 2026090802]}
    args = ({}, {}, {}, {}, {}, {}, {}, config, np.zeros((13, 2)))
    with pytest.raises(ValueError, match='frozen roster parent'):
        pair_module.run_pair_roster_validation(*args)
    monkeypatch.setattr(pair_module, '_prepare', lambda *args: ('a', {'a': {}}, {}, {}, np.array([0.]),
                        np.array([1.]), []))
    monkeypatch.setattr(pair_module, '_pilot', lambda *args, **kwargs: (181., {'rosters_timed': 2}))
    monkeypatch.setattr(pair_module, '_result_matrix', lambda *args, **kwargs: pytest.fail('outcomes must not run'))
    result = pair_module.run_pair_roster_validation(*args,
        roster_parent={'result': {'status': 'PAIR_ROSTER_VALIDATION_DEVELOPMENT_COMPLETE'}})
    assert result['native_evaluation_executed'] is False
