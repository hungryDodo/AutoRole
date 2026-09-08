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

def test_pilot_whole_cycle_projection_counts_both_timed_schedules_once(monkeypatch):
    config, positions = _config(), np.zeros((13, 2))
    losses = {mode: np.zeros((104, 13, 2)) for mode in ('fixed', 'variance_only', 'full', 'fullbank_mixture')}
    monkeypatch.setattr(pair_module, '_evaluate_schedule', lambda *args: ({}, losses))
    clock = iter((0., 1.))
    monkeypatch.setattr(pair_module.time, 'perf_counter', lambda: next(clock))
    projected, pilot = _pilot(_models(), {'a': (_models()[0],), 'b': (_models()[1],)},
                               {'a': {'selection': np.zeros((29, 13)), 'replication': np.zeros((29, 13))}},
                               {'a': np.ones(13), 'b': np.ones(13)}, np.ones(2), ['a', 'b'], positions, config)
    # One elapsed second already timed both schedules: only phase lengths scale it.
    assert projected == pytest.approx(54 / 105)
    assert pilot == {'requested_steps': 128, 'whole_cycle_retained_steps': 105,
                     'dropped_terminal_steps': 23, 'schedules_timed': ['pair_balanced_13', 'adjacent_balanced_13']}
