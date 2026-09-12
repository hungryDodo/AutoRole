"""Rank-belief temporal panel boundaries and dense-reference checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

import autorole.data.indoor_spatial_received_temporal_experiment as experiment
from autorole.data.indoor_spatial_compact_q import compact_q
from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
from autorole.data.indoor_spatial_rank_replay import replay_rank_belief
from autorole.data.indoor_spatial_temporal_state import fit_temporal_parameters, replay_temporal_state


ROOT = Path(__file__).resolve().parents[1]
NAMES = ['temperature_c', 'humidity_percent']


def _config() -> dict:
    overlay = yaml.safe_load((ROOT / 'configs/tasks/indoor_spatial_received_temporal_state.yaml').read_text())
    base = yaml.safe_load((ROOT / overlay['base_config']).read_text())
    return {**base, **overlay, 'temporal_fullq_attribution': True, 'temporal_compact_q': True,
            'compact_rank': 3, 'temporal_rank_belief': True, 'belief_rank': 9,
            'models': [*experiment.ARMS, experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS,
                       experiment.RANK_BELIEF_ARM]}


def _inputs():
    config = _config()
    positions = np.column_stack((np.arange(13, dtype=float), np.arange(13, dtype=float) % 3))
    common = [LinearFieldModel(np.zeros(13), np.eye(13), np.eye(13) * .6 + .02,
                               np.eye(13) * .2 + .01, np.full(13, .03 + .01 * channel), True)
              for channel in range(2)]
    rng = np.random.default_rng(89)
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


def test_rank_belief_is_strictly_opt_in_and_default_compact_panel_is_unchanged() -> None:
    config = _config()
    experiment.require_design(config)
    assert experiment._arms(config)[-1] == experiment.RANK_BELIEF_ARM
    default = {**config, 'temporal_rank_belief': False, 'models': [*experiment.ARMS,
               experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS]}
    assert experiment._arms(default) == (*experiment.ARMS, experiment.FULLQ_ARM, *experiment.COMPACT_Q_ARMS)
    for changed in ({'temporal_rank_belief': 1}, {'temporal_compact_q': False},
                    {'belief_rank': 8}, {'belief_rank': True}, {'belief_rank': None}):
        with pytest.raises(ValueError):
            experiment.require_design({**config, **changed})


def test_rank_arm_uses_masked_received_cut_same_rank3_q_and_honest_factor_outputs(monkeypatch) -> None:
    values, positions, common, bank, fits, trace, config, q = _inputs()
    seen = []
    original = experiment.replay_rank_belief

    def capture(source, actions, coefficients, process_covariance, initial_covariance, measurement_variance, *, rank):
        assert rank == 9
        assert np.isnan(source[1:][~trace.actions[1:]]).all()
        assert np.isfinite(source[1:][trace.actions[1:]]).all()
        seen.append(np.asarray(process_covariance).copy())
        return original(source, actions, coefficients, process_covariance, initial_covariance,
                        measurement_variance, rank=rank)

    monkeypatch.setattr(experiment, 'replay_rank_belief', capture)
    row, losses = experiment._evaluate(values, values, common, bank, {name: np.ones(13) for name in NAMES},
                                       np.ones(2), NAMES, positions, trace, fits, config, q,
                                       return_losses=True)
    assert set(losses) == set(config['models'])
    for channel, name in enumerate(NAMES):
        np.testing.assert_allclose(seen[channel], compact_q(q[name], 3).reconstruction)
        final = row['temporal_final_states'][experiment.RANK_BELIEF_ARM][name]
        assert set(final) == {'state', 'factor'}
        assert np.asarray(final['state']).shape == (39,)
        assert np.asarray(final['factor']).shape == (39, 9)
        work = row['temporal_matrix_work'][experiment.RANK_BELIEF_ARM][name]
        assert work['posterior_mean_scalars'] == 39
        assert work['posterior_factor_scalars'] == 351
        assert work['setup_dense_transition_scalars'] == 1521
        assert work['setup_dense_initial_covariance_scalars'] == 1521
        diagnostic = row['compact_q_diagnostics'][experiment.RANK_BELIEF_ARM][name]
        assert diagnostic['dense_posterior_covariance_materialized'] is False
        assert diagnostic['discarded_trace_summary']['steps'] == len(values) - 1
        assert sum(diagnostic['discarded_trace_by_day']['step_counts']) == len(values) - 1
    for reference in ('ar2_rank3_diagonal_q', 'fullbank_mixture', 'ar2_full_q', 'ar2_diagonal_q'):
        assert f'{experiment.RANK_BELIEF_ARM}_vs_{reference}' in row['contrasts']
    subset, subset_losses = experiment._evaluate(
        values, values, common, bank, {name: np.ones(13) for name in NAMES}, np.ones(2), NAMES,
        positions, trace, fits, config, q, selected_arms=(experiment.RANK_BELIEF_ARM,), return_losses=True,
    )
    assert set(subset['arms']) == set(subset_losses) == {experiment.RANK_BELIEF_ARM}
    with pytest.raises(ValueError, match='full-Q attribution'):
        experiment._evaluate(values, values, common, bank, {name: np.ones(13) for name in NAMES},
                             np.ones(2), NAMES, positions, trace, fits, config,
                             selected_arms=(experiment.RANK_BELIEF_ARM,))


def test_rank_parent_must_be_complete_seven_arm_compact_panel_before_preparation(monkeypatch) -> None:
    config = _config()
    positions = np.column_stack((np.arange(13, dtype=float), np.arange(13, dtype=float) % 3))
    monkeypatch.setattr(experiment, '_prepare', lambda *args: pytest.fail('rank parent guard must precede preparation'))
    with pytest.raises(ValueError, match='complete compact-Q parent'):
        experiment.run_received_temporal_state({}, {}, {}, {}, {}, {}, {}, config, positions,
                                               latent_parent={}, temporal_pilot_parent={}, rank_parent=None)


def test_rank39_adapter_matches_dense_reference_on_short_sourcefree_n13_fixture() -> None:
    rng = np.random.default_rng(109)
    values = rng.normal(size=(17, 13))
    actions = np.array([[step % 13, (step + 4) % 13, (step + 8) % 13] for step in range(16)])
    qroot, p0root = rng.normal(size=(13, 13)), rng.normal(size=(39, 39))
    q, p0 = qroot @ qroot.T + .1 * np.eye(13), p0root @ p0root.T + .1 * np.eye(39)
    args = (values, actions, [.31, -.12], q, p0, np.full(13, .2))
    dense = replay_temporal_state(*args)
    rank = replay_rank_belief(*args, rank=39)
    np.testing.assert_allclose(rank['base'], dense['base'], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(rank['final_state'], dense['final_state'], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(rank['final_factor'] @ rank['final_factor'].T, dense['final_covariance'],
                               rtol=1e-10, atol=1e-11)
