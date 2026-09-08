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


def _positive_parents() -> tuple[dict, dict]:
    latent = {"config": {}, "result": {"status": "LATENT_REPORTER_FEEDBACK_DEVELOPMENT_COMPLETE", "rosters": {}}}
    temporal = {"result": {"status": "SHARED_TEMPORAL_PILOT_DEVELOPMENT_COMPLETE",
                             "channels": {name: {"decision_candidate": True} for name in NAMES}}}
    return latent, temporal


def _synthetic_native() -> dict[str, np.ndarray]:
    values = _series(60)
    return {name: values[:, :, channel] for channel, name in enumerate(NAMES)}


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
