from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import (
    AccessCondition,
    ActiveActionTrace,
    ActiveStep,
    build_active_schedule,
    fit_threshold_scale,
    freeze_event_actions,
    freeze_periodic_actions,
    run_active_access_arm,
)
from autorole.data.beijing_pm25_loss import LossSpec, freeze_event_actions as freeze_parent
from autorole.data.beijing_pm25_state_space import ForecastModel
from autorole.data.beijing_pm25_active_access_factorial import load_active_access_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_active_access_factorial.yaml"


def _model() -> ForecastModel:
    weights = np.eye(12) * 0.72 + (np.ones((12, 12)) - np.eye(12)) * 0.018
    return ForecastModel(
        mean=np.ones(12) * 30.0,
        scale=np.ones(12) * 10.0,
        weights=weights,
        bias=np.zeros(12),
        diagonal_weights=np.ones(12) * 0.76,
        diagonal_bias=np.zeros(12),
        leverage=np.sum(weights**2, axis=1),
        process_covariance=np.eye(12) * 0.08 + 0.01,
        measurement_variance=np.ones(12) * 0.01,
        local_residual_variance=np.ones(12) * 0.12,
        fit_pairs=500,
    )


def _trace(hours: int = 140) -> BeijingPM25Trace:
    start = datetime(2020, 1, 1)
    time = np.arange(hours, dtype=float)[:, None]
    node = np.arange(12, dtype=float)[None, :]
    values = (
        np.sin(time * 0.17) + 0.35 * np.cos(time * 0.043)
        + 0.15 * np.sin(time * 0.11 + node * 0.41) + node * 0.015
    )
    observed = np.ones_like(values, dtype=bool)
    if hours > 51:
        observed[51, 2] = False
    if hours > 74:
        observed[74:min(77, hours), 7] = False
    values[~observed] = np.nan
    values.setflags(write=False)
    observed.setflags(write=False)
    return BeijingPM25Trace(
        tuple(start + timedelta(hours=offset) for offset in range(hours)),
        STATIONS, values, observed, {"synthetic_fixture": True},
    )


def _trigger(trace: BeijingPM25Trace):
    return fit_shared_trigger(
        trace, trace.timestamps[0], trace.timestamps[35],
        trace.timestamps[35], trace.timestamps[70], ridge=0.01,
    )


def _window(trace: BeijingPM25Trace) -> tuple[datetime, datetime]:
    return trace.timestamps[70], trace.timestamps[130]


def test_all12_action_partition_matches_parent_event_semantics() -> None:
    trace, model = _trace(), _model()
    trigger, window = _trigger(trace), _window(trace)
    active = freeze_event_actions(
        trace, trigger, model, *window, policy="all12", threshold_scale=1.0,
    )
    parent = freeze_parent(trace, trigger, *window, rate=0.25)
    assert [step.measurements for step in active.steps] == [
        step.measurements for step in parent.steps
    ]
    assert [step.statuses for step in active.steps] == [step.statuses for step in parent.steps]
    assert [step.silent for step in active.steps] == [step.silent for step in parent.steps]
    assert all(step.active == tuple(range(12)) for step in active.steps)


def test_active_schedule_is_precurrent_and_slow_role_updates_are_explicit() -> None:
    model = _model()
    first = build_active_schedule(model, 20, "covariance6_epoch6")
    second = build_active_schedule(replace(model, bias=np.ones(12) * 1e9), 20, "covariance6_epoch6")
    assert first == second
    assert [index for index, (_, update) in enumerate(first) if update] == [1, 7, 13, 19]
    assert all(len(nodes) == (12 if index == 0 else 6) for index, (nodes, _) in enumerate(first))
    assert build_active_schedule(model, 8, "rotate6")[1][0] != build_active_schedule(
        model, 8, "rotate6",
    )[2][0]


def test_inactive_current_value_cannot_change_local_event_action() -> None:
    trace, model = _trace(), _model()
    trigger, window = _trigger(trace), _window(trace)
    original = freeze_event_actions(
        trace, trigger, model, *window, policy="rotate6", threshold_scale=0.4,
    )
    step = original.steps[1]
    inactive = sorted(set(range(12)) - set(step.active))
    values = trace.values.copy()
    values[step.current_index, inactive] = 1e9
    values.setflags(write=False)
    poisoned = replace(trace, values=values)
    other = freeze_event_actions(
        poisoned, trigger, model, *window, policy="rotate6", threshold_scale=0.4,
    )
    assert original.steps == other.steps
    assert original.action_sha256 == other.action_sha256


def test_fit_threshold_scale_is_grid_bounded_and_budget_matched() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    start, stop = trace.timestamps[35], trace.timestamps[70]
    target = sum(len(step.measurements) for step in freeze_event_actions(
        trace, trigger, model, start, stop, policy="all12", threshold_scale=1.0,
    ).steps)
    calibration = fit_threshold_scale(
        trace, trigger, model, start, stop, policy="rotate6",
        target_measurements=target, grid=(0.1, 0.2, 0.4, 0.8),
    )
    assert calibration.scale in calibration.grid
    assert calibration.absolute_slack == abs(calibration.achieved_measurements - target)
    candidates = []
    for scale in calibration.grid:
        count = sum(len(step.measurements) for step in freeze_event_actions(
            trace, trigger, model, start, stop, policy="rotate6", threshold_scale=scale,
        ).steps)
        candidates.append((abs(count - target), count > target, scale, count))
    assert (calibration.absolute_slack, calibration.achieved_measurements > target,
            calibration.scale, calibration.achieved_measurements) == min(candidates)


def test_decoders_share_action_transport_and_work_under_hash_collisions() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    action = freeze_event_actions(
        trace, trigger, model, *_window(trace), policy="rotate8", threshold_scale=0.4,
    )
    condition = AccessCondition("hash4", LossSpec(0.73, 1))
    rows = [run_active_access_arm(
        trace, model, trigger, action, condition, decoder,
        transport_seed=91, outcome_namespace="active-paired-v1",
    )[0] for decoder in ("naive_silence", "received_only", "loss_label_oracle")]
    for field in (
        "action_sha256", "transport_sha256", "measurement_tx_attempts",
        "status_tx_attempts", "collision_attempts", "failed_frames", "total_tx_bytes",
        "total_rx_bytes", "total_listener_slot_node_units", "sensing_attempts",
        "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
    ):
        assert len({str(row[field]) for row in rows}) == 1
    assert rows[0]["collision_attempts"] > 0
    assert rows[2]["admission_eligible"] is False


def test_dedicated_schedule_and_role_control_have_exact_work() -> None:
    trace, model = _trace(4), _model()
    trigger = _trigger(_trace())
    steps = (
        ActiveStep(0, 0, 1, (0, 1), (0, 1), (), (), False),
        ActiveStep(1, 1, 2, (0, 1), (0,), (), (1,), True),
    )
    action = ActiveActionTrace(
        "covariance6_epoch6", "event", 1.0, steps, "fixture-action",
    )
    row, _ = run_active_access_arm(
        trace, model, trigger, action, AccessCondition("dedicated", LossSpec(1.0, 1)),
        "loss_label_oracle", transport_seed=1, outcome_namespace="work-v1",
    )
    # Two scheduled rounds x two active slots x two steps, even though only senders retry.
    assert row["sink_listen_slots"] == 8
    assert row["measurement_frames_requested"] == 3
    assert row["measurement_tx_attempts"] == 3
    assert row["sensor_ack_listen_slots"] == 3
    assert row["role_control_tx_bytes"] == 11
    assert row["role_control_rx_bytes"] == 12 * 11
    assert row["role_control_listener_slots"] == 12
    assert row["sensing_attempts"] == 4


def test_periodic_reference_never_turns_unselected_values_into_silence() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    actions = freeze_periodic_actions(trace, *_window(trace))
    row, days = run_active_access_arm(
        trace, model, trigger, actions, AccessCondition("dedicated", LossSpec(1.0, 0)),
        "received_only", transport_seed=3, outcome_namespace="periodic-v1",
    )
    assert row["sensing_attempts"] < 0.3 * 12 * len(actions.steps)
    assert row["successful_senses"] == row["measurement_frames_requested"]
    assert len(days) >= 2


def test_invalid_active_partition_and_access_mode_fail_closed() -> None:
    with pytest.raises(ValueError, match="partition"):
        ActiveStep(0, 0, 1, (0, 1), (0,), (), (), False)
    with pytest.raises(ValueError, match="access"):
        AccessCondition("magic", LossSpec(1.0, 0))


def test_active_access_factorial_config_freezes_data_and_matrix_boundaries(tmp_path: Path) -> None:
    config = load_active_access_config(CONFIG)
    assert config["source"]["fresh_evaluation_reopened"] is False
    assert config["matrix"]["expected_selection_rows"] == 248
    assert config["matrix"]["expected_audit_rows"] == 24
    assert config["selection"]["maximum_steady_sensing_ratio_to_all12"] == 2 / 3
    poisoned = yaml.safe_load(CONFIG.read_text())
    poisoned["source"]["fresh_evaluation_reopened"] = True
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_active_access_config(path)


def test_active_access_factorial_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_active_access_factorial.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    payload = json.loads(result.stdout)
    assert payload == {
        "audit_rows": 24,
        "fresh_year_reopened": False,
        "hardware": False,
        "ready": True,
        "scientific_run": False,
        "selection_rows": 248,
        "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
