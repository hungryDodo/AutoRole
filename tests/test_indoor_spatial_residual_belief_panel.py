"""Residual-belief panel boundaries and received-only evaluator checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

import autorole.data.indoor_spatial_received_temporal_experiment as experiment
from autorole.data.indoor_spatial_compact_q import compact_q
from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
from autorole.data.indoor_spatial_temporal_state import fit_temporal_parameters


ROOT = Path(__file__).resolve().parents[1]
NAMES = ['temperature_c', 'humidity_percent']


def _config() -> dict:
    overlay = yaml.safe_load((ROOT / 'configs/tasks/indoor_spatial_received_temporal_state.yaml').read_text())
    base = yaml.safe_load((ROOT / overlay['base_config']).read_text())
    return {**base, **overlay, 'temporal_fullq_attribution': True, 'temporal_compact_q': True,
            'compact_rank': 3, 'temporal_rank_belief': True, 'belief_rank': 9,
            'temporal_residual_belief': True, 'residual_modes': ['diagonal', 'node_block'],
            'models': [*experiment.ARMS, experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS,
                       experiment.RANK_BELIEF_ARM, *experiment.RESIDUAL_BELIEF_ARMS]}


def _inputs():
    config = _config()
    positions = np.column_stack((np.arange(13, dtype=float), np.arange(13, dtype=float) % 3))
    common = [LinearFieldModel(np.zeros(13), np.eye(13), np.eye(13) * .6 + .02,
                               np.eye(13) * .2 + .01, np.full(13, .03 + .01 * channel), True)
              for channel in range(2)]
    rng = np.random.default_rng(491)
    values = np.zeros((53, 13, 2))
    values[1:] = np.cumsum(rng.normal(scale=.12, size=(52, 13, 2)), axis=0)
    trace, _ = _trimmed_pair_schedule(len(values), experiment.SCHEDULE)
    fits = {name: fit_temporal_parameters(values[:40, :, channel], positions, common[channel],
                                           config['portable_grid']['nuggets'])
            for channel, name in enumerate(NAMES)}
    assert all(fit['accepted'] for fit in fits.values())
    bank = {name: tuple(common[channel] for _ in range(3)) for channel, name in enumerate(NAMES)}
    q = {name: compact_q(np.eye(13) * (.1 + channel * .02) + .01, 3).reconstruction
         for channel, name in enumerate(NAMES)}
    return values, positions, common, bank, fits, trace, config, q


def test_residual_panel_is_strictly_opt_in_and_requires_exact_modes() -> None:
    config = _config()
    experiment.require_design(config)
    assert experiment._arms(config)[-2:] == experiment.RESIDUAL_BELIEF_ARMS
    old = {**config, 'temporal_residual_belief': False,
           'models': [*experiment.ARMS, experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS,
                      experiment.RANK_BELIEF_ARM]}
    assert experiment._arms(old) == tuple(old['models'])
    for changed in ({'temporal_residual_belief': 1}, {'temporal_rank_belief': False},
                    {'belief_rank': 8}, {'residual_modes': ['node_block', 'diagonal']},
                    {'residual_modes': ('diagonal', 'node_block')}, {'residual_modes': ['diagonal']}):
        with pytest.raises(ValueError):
            experiment.require_design({**config, **changed})


def test_residual_arms_use_received_cut_rank3_q_and_truthful_dense_outputs(monkeypatch) -> None:
    values, positions, common, bank, fits, trace, config, q = _inputs()
    seen = []
    original = experiment.replay_residual_belief

    def capture(source, actions, coefficients, process_covariance, initial_covariance, measurement_variance, *, rank, residual_mode):
        assert rank == 9
        assert np.isnan(source[1:][~trace.actions[1:]]).all()
        assert np.isfinite(source[1:][trace.actions[1:]]).all()
        seen.append((residual_mode, np.asarray(process_covariance).copy()))
        return original(source, actions, coefficients, process_covariance, initial_covariance,
                        measurement_variance, rank=rank, residual_mode=residual_mode)

    monkeypatch.setattr(experiment, 'replay_residual_belief', capture)
    row, losses = experiment._evaluate(values, values, common, bank, {name: np.ones(13) for name in NAMES},
                                       np.ones(2), NAMES, positions, trace, fits, config, q,
                                       return_losses=True)
    assert set(losses) == set(config['models'])
    old_config = {**config, 'temporal_residual_belief': False,
                  'models': [*experiment.ARMS, experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS,
                             experiment.RANK_BELIEF_ARM]}
    parent = experiment._evaluate(values, values, common, bank, {name: np.ones(13) for name in NAMES},
                                  np.ones(2), NAMES, positions, trace, fits, old_config, q)
    parent['truncation'] = row['truncation'] = {'retained_steps': len(values)}
    experiment._assert_full_temporal_parent_replay(row, parent)
    for arm, mode in zip(experiment.RESIDUAL_BELIEF_ARMS, experiment.RESIDUAL_MODES):
        for channel, name in enumerate(NAMES):
            actual_mode, actual_q = seen[experiment.RESIDUAL_BELIEF_ARMS.index(arm) * len(NAMES) + channel]
            assert actual_mode == mode
            np.testing.assert_allclose(actual_q, compact_q(q[name], 3).reconstruction)
            final = row['temporal_final_states'][arm][name]
            assert set(final) == {'state', 'covariance'}
            assert np.asarray(final['covariance']).shape == (39, 39)
            work = row['temporal_matrix_work'][arm][name]
            assert work['posterior_covariance_scalars'] == 1521
            assert work['low_memory_implementation'] is False
            diagnostic = row['compact_q_diagnostics'][arm][name]
            assert diagnostic['residual_mode'] == mode
            assert diagnostic['dense_posterior_covariance_materialized'] is True
            assert sum(diagnostic['residual_trace_by_day']['step_counts']) == len(values) - 1
        for reference in (experiment.RANK_BELIEF_ARM, 'ar2_rank3_diagonal_q', 'fullbank_mixture', experiment.FULLQ_ARM):
            assert f'{arm}_vs_{reference}' in row['contrasts']
    assert f'{experiment.RESIDUAL_BELIEF_ARMS[1]}_vs_{experiment.RESIDUAL_BELIEF_ARMS[0]}' in row['contrasts']


def test_residual_parent_guard_precedes_preparation(monkeypatch) -> None:
    config = _config()
    positions = np.column_stack((np.arange(13, dtype=float), np.arange(13, dtype=float) % 3))
    monkeypatch.setattr(experiment, '_prepare', lambda *args: pytest.fail('residual parent guard must precede preparation'))
    with pytest.raises(ValueError, match='complete rank-belief parent'):
        experiment.run_received_temporal_state({}, {}, {}, {}, {}, {}, {}, config, positions,
                                               latent_parent={}, temporal_pilot_parent={}, residual_parent=None)
