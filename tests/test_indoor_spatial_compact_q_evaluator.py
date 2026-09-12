"""Compact-Q received-temporal evaluator attribution boundaries."""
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
            'compact_rank': 3, 'models': [*experiment.ARMS, experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS]}


def _inputs():
    config = _config()
    positions = np.column_stack((np.arange(13, dtype=float), np.arange(13, dtype=float) % 3))
    common = [LinearFieldModel(np.zeros(13), np.eye(13), np.eye(13) * .6 + .02,
                               np.eye(13) * .2 + .01, np.full(13, .03 + .01 * channel), True)
              for channel in range(2)]
    rng = np.random.default_rng(41)
    values = np.zeros((53, 13, 2))
    values[1:] = np.cumsum(rng.normal(scale=.12, size=(52, 13, 2)), axis=0)
    trace, _ = _trimmed_pair_schedule(len(values), experiment.SCHEDULE)
    fits = {name: fit_temporal_parameters(values[:40, :, channel], positions, common[channel],
                                           config['portable_grid']['nuggets'])
            for channel, name in enumerate(NAMES)}
    assert all(fit['accepted'] for fit in fits.values())
    bank = {name: tuple(common[channel] for _ in range(3)) for channel, name in enumerate(NAMES)}
    q = {}
    for channel, name in enumerate(NAMES):
        factor = np.zeros((13, 3))
        factor[:, 0] = np.linspace(.1, .7, 13)
        factor[:, 1] = np.roll(factor[:, 0], channel + 1)
        factor[:, 2] = np.linspace(.3, -.2, 13)
        q[name] = factor @ factor.T + np.diag(np.linspace(.05, .2, 13))
    return values, positions, common, bank, fits, trace, config, q


def test_compact_q_design_guards_are_closed() -> None:
    config = _config()
    experiment.require_design(config)
    assert experiment._arms(config)[-2:] == experiment.COMPACT_Q_ARMS
    for changed in ({'temporal_compact_q': 1}, {'temporal_fullq_attribution': False},
                    {'temporal_adaptation': True}, {'temporal_observed_residual': True},
                    {'compact_rank': 2}, {'compact_rank': True}, {'compact_rank': None}):
        with pytest.raises(ValueError):
            experiment.require_design({**config, **changed})


def test_compact_q_uses_saved_q_only_preserves_hidden_cut_and_legacy_rows(monkeypatch) -> None:
    values, positions, common, bank, fits, trace, config, saved_q = _inputs()
    scales, shared = {name: np.ones(13) for name in NAMES}, np.ones(2)
    args = (values, values, common, bank, scales, shared, NAMES, positions, trace, fits)
    fullq_config = {**config, 'temporal_compact_q': False,
                    'models': [*experiment.ARMS, experiment.FULLQ_ARM]}
    parent = experiment._evaluate(*args, fullq_config, saved_q)
    seen = []
    original = experiment.replay_temporal_state

    def capture(source, actions, coefficients, process_covariance, initial_covariance, measurement_variance):
        assert np.isnan(source[1:][~trace.actions[1:]]).all()
        assert np.isfinite(source[1:][trace.actions[1:]]).all()
        seen.append(np.asarray(process_covariance).copy())
        return original(source, actions, coefficients, process_covariance, initial_covariance, measurement_variance)

    monkeypatch.setattr(experiment, 'replay_temporal_state', capture)
    row, losses = experiment._evaluate(*args, config, saved_q, return_losses=True)
    assert set(row['arms']) == set(config['models']) == set(losses)
    parent['truncation'] = row['truncation'] = {'retained_steps': len(values)}
    experiment._assert_full_temporal_parent_replay(row, parent)
    assert len(seen) == 10
    for channel, name in enumerate(NAMES):
        np.testing.assert_array_equal(seen[6 + channel], np.diag(np.diag(saved_q[name])))
        np.testing.assert_allclose(seen[8 + channel], compact_q(saved_q[name], 3).reconstruction,
                                   rtol=1e-12, atol=1e-12)
        diagonal = row['compact_q_diagnostics'][experiment.COMPACT_Q_ARMS[0]][name]
        rank3 = row['compact_q_diagnostics'][experiment.COMPACT_Q_ARMS[1]][name]
        assert diagonal['compact_scalar_storage'] == 13
        assert rank3['compact_scalar_storage'] == 52
        assert rank3['dense_q_scalar_storage'] == 169
        assert rank3['dense_state_covariance_scalar_storage'] == 1521
        assert diagonal['marginal_max_abs_error'] == 0.0
        assert rank3['marginal_max_abs_error'] < 1e-12
        assert rank3['dense_filter_unchanged'] is True
        np.testing.assert_allclose(np.asarray(rank3['factor']) @ np.asarray(rank3['factor']).T
                                   + np.diag(rank3['residual_diagonal']), seen[8 + channel])
    for arm in experiment.COMPACT_Q_ARMS:
        for reference in ('fullbank_mixture', 'ar2_refit_q', experiment.FULLQ_ARM):
            assert f'{arm}_vs_{reference}' in row['contrasts']
    assert f'{experiment.COMPACT_Q_ARMS[1]}_vs_{experiment.COMPACT_Q_ARMS[0]}' in row['contrasts']
