from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.indoor_spatial_patterns_context_fit import (
    calibrate_event_threshold,
    fit_context_model,
)
from autorole.data.indoor_spatial_patterns_context_transfer import (
    ContextModel,
    build_event_context_trace,
    build_scheduled_trace,
    decode_context_trace,
)
from autorole.data.indoor_spatial_patterns_context_transfer_experiment import (
    DEFAULT_CONFIG,
    load_context_transfer_config,
)
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, fit_field_model


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_indoor_spatial_context_transfer.py"


def _script_module():
    spec = importlib.util.spec_from_file_location("indoor_context_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _field(nodes: int = 3) -> FieldModel:
    covariance = np.full((nodes, nodes), 0.2, dtype=np.float64)
    np.fill_diagonal(covariance, 1.0)
    return FieldModel(
        np.zeros(nodes),
        np.full(nodes, 0.8),
        covariance.copy(),
        covariance.copy(),
        np.full(nodes, 0.01),
    )


def _times(rows: int) -> np.ndarray:
    return np.arange(rows, dtype=np.int64) * 300_000_000 + 1_650_000_000_000_000


def _always_continue_model() -> ContextModel:
    return ContextModel(
        "portable_local_state",
        (30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0,) * 6,
        (1.0,) * 6,
        100,
        0.5,
        0.5,
        0.25,
        "a" * 64,
    )


def test_config_freezes_consumed_boundary_and_parallel_matrix() -> None:
    config = load_context_transfer_config()
    assert config["source"]["held_opened"] is False
    assert config["matrix"]["expected_rows"] == 32
    assert config["matrix"]["decoders"] == ["full", "diagonal"]
    assert config["decision"]["matched_schedule_selected_on"].startswith("Sample00")


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("source", "held_opened", True),
        ("source", "consumed_replication_campaign", "Sample02"),
        ("calibration", "candidate_score_quantiles", 1000),
        ("matrix", "actions", ["portable_local_state"]),
        ("decision", "minimum_fraction_of_fixed_burst_gain", 0.1),
    ],
)
def test_config_mutation_fails_closed(
    tmp_path: Path, section: str, key: str, value: object
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[section][key] = value
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from canonical"):
        load_context_transfer_config(changed)


def test_fixed_and_learned_persistence_take_effect_only_at_next_cut() -> None:
    values = np.zeros((8, 3), dtype=np.float64)
    values[1:, 0] = 10
    no_burst = build_event_context_trace(
        values, _times(len(values)), _field(), 1.0,
        policy="periodic_event_no_burst",
    )
    fixed = build_event_context_trace(
        values, _times(len(values)), _field(), 1.0, policy="fixed_burst1"
    )
    learned = build_event_context_trace(
        values, _times(len(values)), _field(), 1.0,
        policy="portable_local_state", model=_always_continue_model(), cutoff=0.5,
    )
    assert no_burst.actions[1, 0]
    assert fixed.actions[1, 0] and learned.actions[1, 0]
    assert not no_burst.active[2, 0]
    assert fixed.active[2, 0] and learned.active[2, 0]
    assert np.array_equal(fixed.active[:2], no_burst.active[:2])


def test_inactive_current_value_cannot_change_prefix_actions() -> None:
    values = np.zeros((8, 3), dtype=np.float64)
    changed = values.copy()
    changed[1, 1] = 1.0e6
    left = build_event_context_trace(
        values, _times(len(values)), _field(), 1.0, policy="fixed_burst1"
    )
    right = build_event_context_trace(
        changed, _times(len(values)), _field(), 1.0, policy="fixed_burst1"
    )
    assert not left.active[1, 1]
    assert np.array_equal(left.actions[:5], right.actions[:5])
    assert np.array_equal(left.active[:5], right.active[:5])


@pytest.mark.parametrize("policy", ["scheduled_periodic2", "scheduled_oldest2"])
def test_scheduled_controls_are_exact_pre_current_two_node_schedules(policy: str) -> None:
    values = np.zeros((21, 13), dtype=np.float64)
    trace = build_scheduled_trace(values, policy=policy)
    assert np.array_equal(trace.actions, trace.active)
    assert np.all(trace.actions[1:].sum(axis=1) == 2)
    changed = values.copy()
    changed[7, 12] = 1.0e9
    assert build_scheduled_trace(changed, policy=policy).action_sha256 == trace.action_sha256


def test_full_and_diagonal_decoders_replay_the_same_frozen_actions() -> None:
    rng = np.random.default_rng(44)
    common = rng.normal(size=(180, 1))
    values = common + rng.normal(scale=0.2, size=(180, 4))
    field = fit_field_model(values[:100])
    trace = build_scheduled_trace(values[100:], policy="scheduled_periodic2")
    full = decode_context_trace(values[100:], field, trace, decoder="full", block_steps=12)
    diagonal = decode_context_trace(
        values[100:], field, trace, decoder="diagonal", block_steps=12
    )
    assert full.summary["action_sha256"] == diagonal.summary["action_sha256"]
    assert full.summary["reports"] == diagonal.summary["reports"]
    assert full.summary["sensing_node_bins"] == diagonal.summary["sensing_node_bins"]
    assert full.summary["mse"] != diagonal.summary["mse"]


def test_fit_only_context_model_is_station_identity_free() -> None:
    rng = np.random.default_rng(20260905)
    innovations = rng.normal(scale=0.25, size=(700, 5))
    innovations[1:] += 0.65 * innovations[:-1]
    values = np.cumsum(innovations, axis=0)
    field = fit_field_model(values[:300])
    threshold, rate = calibrate_event_threshold(
        values[300:], _times(400), field, target_report_rate=0.2
    )
    model = fit_context_model(
        values[300:], _times(400), field, threshold,
        group="portable_local_state", ridge=0.05,
    )
    assert rate <= 0.2 + 1.0e-9
    assert model.fit_examples >= 100
    assert len(model.feature_mean) == 6
    assert model.fit_auc >= 0.5


def test_dry_runner_is_source_and_write_free(monkeypatch, capsys) -> None:
    module = _script_module()
    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.indoor_spatial_patterns_context_transfer_experiment as experiment

    monkeypatch.setattr(
        experiment, "run_context_transfer_experiment",
        lambda **_kwargs: pytest.fail("dry runner reached scientific computation"),
    )
    assert module.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "actions": 8,
        "actual": False,
        "consumed_replication": "Sample01",
        "decoders": 2,
        "expected_rows": 32,
        "fit_campaign": "Sample00",
        "held_opened": False,
        "opens_source": False,
        "ready": True,
        "writes_output": False,
    }


def test_dirty_actual_refuses_before_source_or_output(monkeypatch) -> None:
    module = _script_module()
    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.indoor_spatial_patterns_context_transfer_experiment as experiment

    monkeypatch.setattr(
        experiment, "run_context_transfer_experiment",
        lambda **_kwargs: pytest.fail("dirty runner reached scientific computation"),
    )
    with pytest.raises(RuntimeError, match="clean launch worktree"):
        module.main(["--actual"])
