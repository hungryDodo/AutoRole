from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

import autorole.data.indoor_spatial_received_temporal_experiment as experiment
from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_pair_observation import _evaluate_schedule, _trimmed_pair_schedule
from autorole.data.indoor_spatial_temporal_state import fit_temporal_parameters


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/indoor_spatial_received_temporal_state.yaml"
NAMES = ["temperature_c", "humidity_percent"]


def test_adaptive_seven_arm_matrix_preserves_all_five_parent_controls():
    values, positions, common, bank, fits, trace, config = _evaluate_inputs()
    config = {**config, 'temporal_fullq_attribution': True,
              'models': list(experiment.ARMS) + [experiment.FULLQ_ARM]}
    q = {name: np.asarray(fits[name]['residual_second_moment']) for name in NAMES}
    scales, shared = {name: np.ones(13) for name in NAMES}, np.ones(2)
    args = (values, values, common, bank, scales, shared, NAMES, positions, trace, fits)
    parent = experiment._evaluate(*args, config, q)
    adaptive = {**config, 'temporal_adaptation': True,
                'models': config['models'] + list(experiment.ADAPTIVE_ARMS)}
    experiment.require_design(adaptive)
    row = experiment._evaluate(*args, adaptive, q)
    parent['truncation'] = row['truncation'] = {'retained_steps': len(values)}
    experiment._assert_full_temporal_parent_replay(row, parent)
    for arm in experiment.ADAPTIVE_ARMS:
        for channel in NAMES:
            assert row['temporal_matrix_work'][arm][channel]['adaptation_conditional_moment_solves'] == 2 * (len(values) - 1)
            assert np.asarray(row['temporal_final_states'][arm][channel]['process_covariance']).shape == (13, 13)
        assert f'{arm}_vs_fullbank_mixture' in row['contrasts']

    # Explicit five-arm subset must perform only those models, with unchanged
    # per-arm calculations and losses; this is the burst experiment's API.
    subset = ('fullbank_mixture', 'ar2_refit_q', 'ar2_full_q', *experiment.ADAPTIVE_ARMS)
    selected, losses = experiment._evaluate(*args, adaptive, q, selected_arms=subset, return_losses=True)
    assert set(selected['arms']) == set(losses) == set(subset)
    for arm in subset:
        assert selected['arms'][arm] == row['arms'][arm]
        assert selected['daily_losses'][arm] == row['daily_losses'][arm]
        np.testing.assert_allclose(losses[arm].mean(), np.asarray(
            row['daily_losses'][arm]['loss_sums_by_day_node_channel']).sum()
            / losses[arm].size, rtol=1e-12)
    for key, value in selected['contrasts'].items():
        assert value == row['contrasts'][key]
    with pytest.raises(ValueError, match='subset'):
        experiment._evaluate(*args, adaptive, q, selected_arms=('ar2_full_q', 'ar2_full_q'))


def test_observed_arm_keeps_five_burst_controls_exact_and_requires_optin():
    from autorole.data.indoor_spatial_temporal_burst import ARMS as burst_arms, _trimmed_burst_schedule
    _, positions, common, bank, fits, _, config = _evaluate_inputs()
    values = _series(105)
    trace, _ = _trimmed_burst_schedule(len(values), 'pair_burst4_13')
    config = {**config, 'temporal_fullq_attribution': True, 'temporal_adaptation': True}
    q = {name: np.asarray(fits[name]['residual_second_moment']) for name in NAMES}
    args = (values, values, common, bank, {name: np.ones(13) for name in NAMES},
            np.ones(2), NAMES, positions, trace, fits)
    parent = experiment._evaluate(*args, config, q, selected_arms=burst_arms)
    extended = (*burst_arms, experiment.GATED_ARM, experiment.OBSERVED_ARM)
    with pytest.raises(ValueError, match='subset'):
        experiment._evaluate(*args, config, q, selected_arms=extended)
    row, losses = experiment._evaluate(*args, {**config, 'temporal_observed_residual': True}, q,
                                      selected_arms=extended, return_losses=True)
    row['truncation'] = parent['truncation'] = {'retained_steps': 105}
    experiment._assert_full_temporal_parent_replay(row, parent)
    assert set(losses) == set(extended)
    for reference in ('ar2_refit_q', 'ar2_full_adapt', 'ar2_full_q', 'fullbank_mixture', experiment.GATED_ARM):
        assert f'{experiment.OBSERVED_ARM}_vs_{reference}' in row['contrasts']
    for name in NAMES:
        final = row['temporal_final_states'][experiment.OBSERVED_ARM][name]['process_covariance']
        assert not np.array_equal(final, fits[name]['process_covariances']['ar2_refit_q'])


def _config() -> dict:
    overlay = yaml.safe_load(CONFIG_PATH.read_text())
    # This is the runner's exact shallow base-plus-overlay config loading rule.
    base = yaml.safe_load((ROOT / overlay["base_config"]).read_text())
    return {**base, **overlay}


def _models() -> tuple[np.ndarray, list[LinearFieldModel]]:
    positions = np.column_stack((np.arange(13, dtype=float), np.arange(13, dtype=float) % 3))
    q = np.eye(13) * .2 + .01
    p0 = np.eye(13) * .6 + .02
    models = [LinearFieldModel(np.zeros(13), np.eye(13), p0.copy(), q.copy(),
                               np.full(13, .03 + .01 * channel), True)
              for channel in range(2)]
    return positions, models


def _series(rows: int, channels: int = 2) -> np.ndarray:
    rng = np.random.default_rng(41)
    result = np.zeros((rows, 13, channels))
    increments = rng.normal(scale=.12, size=(rows - 1, 13, channels))
    for step in range(2, rows - 1):
        increments[step] += .42 * increments[step - 1] - .16 * increments[step - 2]
    result[1:] = np.cumsum(increments, axis=0)
    return result


def _evaluate_inputs():
    config, (positions, common) = _config(), _models()
    values = _series(53)
    trace, _ = _trimmed_pair_schedule(53, experiment.SCHEDULE)
    fits = {name: fit_temporal_parameters(_series(40)[:, :, channel], positions, common[channel],
                                            config["portable_grid"]["nuggets"])
            for channel, name in enumerate(NAMES)}
    assert all(row["accepted"] for row in fits.values())
    bank = {name: tuple(common[channel] for _ in range(3)) for channel, name in enumerate(NAMES)}
    return values, positions, common, bank, fits, trace, config


def test_actual_sourcefree_matrix_replays_frozen_fixed_fullbank_metrics_and_source_cuts(monkeypatch) -> None:
    values, positions, common, bank, fits, trace, config = _evaluate_inputs()
    scales = {name: np.ones(13) for name in NAMES}
    shared = np.ones(2)
    seen = {"fixed": 0, "ar2": 0, "bank": 0}
    original_fixed, original_ar2, original_bank = (
        experiment.adaptive_received, experiment.replay_temporal_state, experiment.received_features,
    )

    def fixed_source_cut(source, *args, **kwargs):
        assert np.isnan(source[~trace.actions]).all()
        assert np.isfinite(source[trace.actions]).all()
        seen["fixed"] += 1
        return original_fixed(source, *args, **kwargs)

    def ar2_source_cut(source, *args, **kwargs):
        assert np.isnan(source[~trace.actions]).all()
        assert np.isfinite(source[trace.actions]).all()
        seen["ar2"] += 1
        return original_ar2(source, *args, **kwargs)

    def bank_source_cut(source, *args, **kwargs):
        expected = np.where(trace.actions[:, :, None], values, 0.0)
        np.testing.assert_array_equal(source, expected)
        seen["bank"] += 1
        return original_bank(source, *args, **kwargs)

    monkeypatch.setattr(experiment, "adaptive_received", fixed_source_cut)
    monkeypatch.setattr(experiment, "replay_temporal_state", ar2_source_cut)
    monkeypatch.setattr(experiment, "received_features", bank_source_cut)
    row = experiment._evaluate(values, values, common, bank, scales, shared, NAMES, positions, trace, fits, config)
    assert seen == {"fixed": 1, "ar2": 4, "bank": 1}

    parent_config = {**config, "modes": ["fixed", "variance_only", "full"], "reporter_copy": "output_only"}
    parent, _ = _evaluate_schedule(values, values, common, bank, scales, shared, NAMES, positions, trace, parent_config)
    assert row["arms"]["fixed"] == parent["arms"]["fixed"]
    assert row["arms"]["fullbank_mixture"] == parent["arms"]["fullbank_mixture"]
    assert row["contrasts"]["fixed_vs_fullbank"] == parent["contrasts"]["fixed_vs_fullbank"]
    assert row["action_sha256"] == parent["action_sha256"]
    for arm in experiment.ARMS:
        daily = np.asarray(row["daily_losses"][arm]["loss_sums_by_day_node_channel"])
        metric = np.asarray(row["arms"][arm]["per_node_normalized_mse"])
        np.testing.assert_allclose(daily.sum(axis=(0, 2)) / ((len(values) - 1) * len(NAMES)), metric)


def test_parent_control_mismatch_fails_closed() -> None:
    row = {"action_sha256": "frozen", "work": {"reports": 1}, "support": {"pairs": 2},
           "truncation": {"retained_steps": 53}, "arms": {"fixed": {"m": 1}, "fullbank_mixture": {"m": 2}},
           "contrasts": {"fixed_vs_fullbank": {"m": 3}}}
    experiment._assert_parent_replay(row, row)
    parent = {**row, "arms": {**row["arms"], "fixed": {"m": 99}}}
    with pytest.raises(AssertionError, match="fixed"):
        experiment._assert_parent_replay(row, parent)


def test_fullq_arm_uses_only_saved_residual_moment_and_keeps_original_arms_isolated(monkeypatch) -> None:
    values, positions, common, bank, fits, trace, config = _evaluate_inputs()
    parent = experiment._evaluate(values, values, common, bank, {name: np.ones(13) for name in NAMES},
                                  np.ones(2), NAMES, positions, trace, fits, config)
    parent['truncation'] = {'retained_steps': 53}
    config = {**config, "temporal_fullq_attribution": True,
              "models": [*experiment.ARMS, experiment.FULLQ_ARM]}
    saved_q = {name: np.eye(13) * (4.0 + channel) for channel, name in enumerate(NAMES)}
    seen = []
    original = experiment.replay_temporal_state

    def capture(source, actions, coefficients, process_covariance, initial_covariance, measurement_variance):
        seen.append(np.asarray(process_covariance).copy())
        return original(source, actions, coefficients, process_covariance, initial_covariance, measurement_variance)

    monkeypatch.setattr(experiment, "replay_temporal_state", capture)
    row = experiment._evaluate(values, values, common, bank, {name: np.ones(13) for name in NAMES},
                               np.ones(2), NAMES, positions, trace, fits, config, saved_q)
    assert set(row["arms"]) == {*experiment.ARMS, experiment.FULLQ_ARM}
    assert set(row["daily_losses"]) == {*experiment.ARMS, experiment.FULLQ_ARM}
    assert set(row["temporal_matrix_work"]) == {"ar2_same_q", "ar2_refit_q", experiment.FULLQ_ARM}
    assert {f"{experiment.FULLQ_ARM}_vs_{reference}" for reference in
            ("fixed", "fullbank_mixture", "ar2_refit_q")} <= set(row["contrasts"])
    assert len(seen) == 6
    row['truncation'] = parent['truncation']
    experiment._assert_full_temporal_parent_replay(row, parent)
    import copy
    altered = copy.deepcopy(parent)
    altered['temporal_final_states']['ar2_same_q'][NAMES[0]]['state'][0] += 1
    with pytest.raises(AssertionError, match='temporal_final_states'):
        experiment._assert_full_temporal_parent_replay(row, altered)
    for channel, name in enumerate(NAMES):
        np.testing.assert_array_equal(seen[channel], np.asarray(fits[name]["process_covariances"]["ar2_same_q"]))
        np.testing.assert_array_equal(seen[2 + channel], np.asarray(fits[name]["process_covariances"]["ar2_refit_q"]))
        np.testing.assert_array_equal(seen[4 + channel], saved_q[name])


def test_fullq_parent_requires_complete_saved_result_and_boolean_config() -> None:
    values, positions, _, _, fits, _, config = _evaluate_inputs()
    del values
    with pytest.raises(ValueError, match="must be boolean"):
        experiment.require_design({**config, "temporal_fullq_attribution": 1})
    with pytest.raises(ValueError, match="complete received temporal state parent"):
        experiment._fullq_parent(None, NAMES, len(positions))
    incomplete = {"result": {"status": "RECEIVED_TEMPORAL_STATE_DEVELOPMENT_COMPLETE", "fits": fits}}
    incomplete["result"]["fits"][NAMES[0]]["residual_second_moment"] = None
    with pytest.raises(ValueError, match="saved residual_second_moment"):
        experiment._fullq_parent(incomplete, NAMES, len(positions))


def test_fullq_run_rejects_missing_parent_before_preparation(monkeypatch) -> None:
    config, (positions, _) = _config(), _models()
    config = {**config, "temporal_fullq_attribution": True,
              "models": [*experiment.ARMS, experiment.FULLQ_ARM]}
    latent, temporal = _positive_parents()
    monkeypatch.setattr(experiment, "_prepare", lambda *args: pytest.fail("missing parent must fail before preparation"))
    native = _synthetic_native()
    with pytest.raises(ValueError, match="complete received temporal state parent"):
        experiment.run_received_temporal_state(native, native, {}, {}, {}, {}, {}, config, positions,
                                                latent_parent=latent, temporal_pilot_parent=temporal)


def _positive_parents() -> tuple[dict, dict]:
    latent = {"config": {}, "result": {"status": "LATENT_REPORTER_FEEDBACK_DEVELOPMENT_COMPLETE", "rosters": {}}}
    temporal = {"result": {"status": "SHARED_TEMPORAL_PILOT_DEVELOPMENT_COMPLETE",
                             "channels": {name: {"decision_candidate": True} for name in NAMES}}}
    return latent, temporal


def _synthetic_native() -> dict[str, np.ndarray]:
    values = _series(60)
    return {name: values[:, :, channel] for channel, name in enumerate(NAMES)}


def _fullq_config() -> dict:
    return {**_config(), "temporal_fullq_attribution": True,
            "models": [*experiment.ARMS, experiment.FULLQ_ARM]}


def _saved_fullq_parent(fits: dict) -> dict:
    return {"result": {"status": "RECEIVED_TEMPORAL_STATE_DEVELOPMENT_COMPLETE", "fits": fits}}


def _sourcefree_prepared(common):
    return (NAMES, {name: {"selection": np.zeros((53, 13)), "replication": np.zeros((53, 13))}
                    for name in NAMES}, {name: np.ones(13) for name in NAMES}, {}, np.zeros(2), np.ones(2), common)


def test_fullq_recomputed_fit_mismatch_stops_before_pilot_or_outcomes(monkeypatch) -> None:
    config, (positions, common) = _fullq_config(), _models()
    latent, temporal = _positive_parents()
    saved = {name: {"accepted": True, "marker": "saved",
                    "residual_second_moment": (np.eye(13) * (channel + 2.)).tolist()}
             for channel, name in enumerate(NAMES)}
    monkeypatch.setattr(experiment, "_prepare", lambda *args: _sourcefree_prepared(common))
    monkeypatch.setattr(experiment, "split_and_bin", lambda *args: (np.zeros((12, 13)), None, {}))
    monkeypatch.setattr(experiment, "fit_temporal_parameters",
                        lambda *args: {**saved[NAMES[0]], "marker": "recomputed"})
    monkeypatch.setattr(experiment, "_evaluate", lambda *args: pytest.fail("fit mismatch must stop before pilot"))
    monkeypatch.setattr(experiment, "_phase_values", lambda *args: pytest.fail("fit mismatch must not open phases"))
    with pytest.raises(AssertionError, match="recomputed temporal fits differ"):
        experiment.run_received_temporal_state(
            _synthetic_native(), _synthetic_native(), {}, {}, {}, {}, {}, config, positions,
            latent_parent=latent, temporal_pilot_parent=temporal, temporal_state_parent=_saved_fullq_parent(saved),
        )


@pytest.mark.parametrize('adaptive', [False, True])
def test_fullq_cost_abort_injects_saved_q_for_both_sourcefree_rosters(monkeypatch, adaptive) -> None:
    config, (positions, common) = _fullq_config(), _models()
    if adaptive:
        config = {**config, 'temporal_adaptation': True,
                  'models': config['models'] + list(experiment.ADAPTIVE_ARMS)}
    latent, temporal = _positive_parents()
    saved = {name: {"accepted": True, "residual_second_moment": (np.eye(13) * (channel + 2.)).tolist()}
             for channel, name in enumerate(NAMES)}
    seen = []

    def sourcefree_evaluate(values, old_values, *args):
        full_q = args[-1]
        assert not values.any()
        assert not old_values.any()
        seen.append(full_q)
        for channel, name in enumerate(NAMES):
            np.testing.assert_array_equal(full_q[name], np.asarray(saved[name]["residual_second_moment"]))
        return {"sourcefree": True}

    monkeypatch.setattr(experiment, "_prepare", lambda *args: _sourcefree_prepared(common))
    monkeypatch.setattr(experiment, "split_and_bin", lambda *args: (np.zeros((12, 13)), None, {}))
    fit_calls = iter(NAMES)
    monkeypatch.setattr(experiment, "fit_temporal_parameters", lambda *args: saved[next(fit_calls)])
    monkeypatch.setattr(experiment, "_evaluate", sourcefree_evaluate)
    monkeypatch.setattr(experiment, "_phase_values", lambda *args: pytest.fail("cost abort must not open phases"))
    clock = iter((0.0, 1000.0))
    monkeypatch.setattr(experiment.time, "perf_counter", lambda: next(clock))
    result = experiment.run_received_temporal_state(
        _synthetic_native(), _synthetic_native(), {}, {}, {}, {}, {}, config, positions,
        latent_parent=latent, temporal_pilot_parent=temporal, temporal_state_parent=_saved_fullq_parent(saved),
        adaptive_parent={'result': {'status': 'TEMPORAL_FULLQ_ATTRIBUTION_DEVELOPMENT_COMPLETE'}} if adaptive else None,
    )
    assert result["status"] == ('TEMPORAL_ADAPTATION' if adaptive else 'TEMPORAL_FULLQ_ATTRIBUTION') + '_PILOT_COST_EXCEEDED'
    assert result["native_evaluation_executed"] is False
    assert result["held_opened"] is False
    assert len(seen) == len(experiment.SEEDS)


def test_cost_abort_precedes_phase_values_and_native_outcomes(monkeypatch) -> None:
    config, (positions, common) = _config(), _models()
    latent, temporal = _positive_parents()
    prepared = (NAMES, {name: {"selection": np.zeros((53, 13)), "replication": np.zeros((53, 13))} for name in NAMES},
                {name: np.ones(13) for name in NAMES}, {}, np.zeros(2), np.ones(2), common)
    monkeypatch.setattr(experiment, "_prepare", lambda *args: prepared)
    monkeypatch.setattr(experiment, "split_and_bin", lambda *args: (np.zeros((12, 13)), None, {}))
    monkeypatch.setattr(experiment, "fit_temporal_parameters", lambda *args: {"accepted": True})
    monkeypatch.setattr(experiment, "_evaluate", lambda *args: {"sourcefree": True})
    monkeypatch.setattr(experiment, "_phase_values", lambda *args: pytest.fail("phase outcomes must stay closed"))
    clock = iter((0.0, 1000.0))
    monkeypatch.setattr(experiment.time, "perf_counter", lambda: next(clock))
    native = _synthetic_native()
    result = experiment.run_received_temporal_state(native, native, {}, {}, {}, {}, {}, config, positions,
                                                     latent_parent=latent, temporal_pilot_parent=temporal)
    assert result["status"] == "RECEIVED_TEMPORAL_STATE_PILOT_COST_EXCEEDED"
    assert result["native_evaluation_executed"] is False
    assert result["held_opened"] is False


def test_fit_rejection_and_missing_positive_pilot_keep_phase_values_closed(monkeypatch) -> None:
    config, (positions, common) = _config(), _models()
    latent, temporal = _positive_parents()
    prepared = (NAMES, {name: {"selection": np.zeros((53, 13)), "replication": np.zeros((53, 13))} for name in NAMES},
                {name: np.ones(13) for name in NAMES}, {}, np.zeros(2), np.ones(2), common)
    native = _synthetic_native()
    monkeypatch.setattr(experiment, "_prepare", lambda *args: prepared)
    monkeypatch.setattr(experiment, "split_and_bin", lambda *args: (np.zeros((12, 13)), None, {}))
    monkeypatch.setattr(experiment, "fit_temporal_parameters", lambda *args: {"accepted": False, "reason": "rank"})
    monkeypatch.setattr(experiment, "_phase_values", lambda *args: pytest.fail("fit rejection must not open phases"))
    result = experiment.run_received_temporal_state(native, native, {}, {}, {}, {}, {}, config, positions,
                                                     latent_parent=latent, temporal_pilot_parent=temporal)
    assert result["status"] == "RECEIVED_TEMPORAL_STATE_TRAIN_FIT_REJECTED"
    assert result["native_evaluation_executed"] is False
    assert result["held_opened"] is False
    monkeypatch.setattr(experiment, "_prepare", lambda *args: pytest.fail("pilot gate must reject before preparation"))
    temporal["result"]["channels"][NAMES[0]]["decision_candidate"] = False
    with pytest.raises(ValueError, match="positive declared ideal-history pilot"):
        experiment.run_received_temporal_state(native, native, {}, {}, {}, {}, {}, config, positions,
                                                latent_parent=latent, temporal_pilot_parent=temporal)
