from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS, load_beijing_pm25
from autorole.data.beijing_pm25_event import (
    ARM_NAMES,
    _timer_selection,
    fit_trigger_calibration,
    interval_indices,
    run_arm,
)
from autorole.data.beijing_pm25_event_frontier import (
    _coverage,
    load_event_frontier_config,
)
from autorole.data.beijing_pm25_state_space import ForecastModel
from autorole.data.paths import resolve_data_root


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_continuous_event_frontier.yaml"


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


def _trace(hours: int = 96) -> BeijingPM25Trace:
    start = datetime(2020, 1, 1)
    time = np.arange(hours, dtype=float)[:, None]
    node = np.arange(12, dtype=float)[None, :]
    common = np.sin(time * 0.17) + 0.35 * np.cos(time * 0.043)
    values = common + 0.15 * np.sin(time * 0.11 + node * 0.41) + node * 0.015
    observed = np.ones_like(values, dtype=bool)
    observed[13, 2] = False
    observed[41:44, 7] = False
    values[~observed] = np.nan
    values.setflags(write=False)
    observed.setflags(write=False)
    return BeijingPM25Trace(
        tuple(start + timedelta(hours=offset) for offset in range(hours)),
        STATIONS,
        values,
        observed,
        {"synthetic_fixture": True},
    )


def _calibration(trace: BeijingPM25Trace):
    return fit_trigger_calibration(
        trace,
        _model(),
        trace.timestamps[0],
        trace.timestamps[60],
        timer_bins=32,
    )


def test_config_locks_parallel_matrix_and_consumed_boundary() -> None:
    config = load_event_frontier_config(CONFIG)
    assert config["matrix"]["expected_rows"] == len(ARM_NAMES) == 27
    assert config["source"]["reserved_evaluation_opened"] is False
    assert config["limits"]["availability_signal_not_yet_priced"] is True
    assert config["task"]["split_reset"].startswith("one_charged_bootstrap")


@pytest.mark.parametrize("field", ["event_rates", "variants", "timer_bins"])
def test_config_rejects_mechanism_mutation(tmp_path: Path, field: str) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if isinstance(value["mechanisms"][field], list):
        value["mechanisms"][field] = value["mechanisms"][field][:-1]
    else:
        value["mechanisms"][field] += 1
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="matrix"):
        load_event_frontier_config(path)


def test_config_rejects_reserved_boundary_mutation(tmp_path: Path) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    value["source"]["reserved_evaluation_opened"] = True
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="reserved"):
        load_event_frontier_config(path)


def test_interval_must_be_a_contiguous_native_slice() -> None:
    trace = _trace()
    indices = interval_indices(trace, trace.timestamps[7], trace.timestamps[25])
    np.testing.assert_array_equal(indices, np.arange(7, 25))
    keep = np.r_[np.arange(20), np.arange(21, len(trace.timestamps))]
    broken = replace(
        trace,
        timestamps=trace.timestamps[:20] + trace.timestamps[21:],
        values=trace.values[keep],
        observed=trace.observed[keep],
    )
    with pytest.raises(ValueError, match="contiguous"):
        interval_indices(broken, broken.timestamps[7], broken.timestamps[24])


def test_trigger_fit_does_not_read_values_after_stop() -> None:
    trace = _trace()
    poison = trace.values.copy()
    poison[60:] = 1.0e6
    poison.setflags(write=False)
    changed = replace(trace, values=poison)
    left = _calibration(trace)
    right = _calibration(changed)
    for rate in left.thresholds:
        np.testing.assert_array_equal(left.thresholds[rate], right.thresholds[rate])
        np.testing.assert_array_equal(left.timer_edges[rate], right.timer_edges[rate])
        assert left.report_counts[rate] == right.report_counts[rate]


def test_every_arm_uses_the_same_native_target_denominator() -> None:
    trace, model = _trace(), _model()
    calibration = _calibration(trace)
    start, stop = trace.timestamps[10], trace.timestamps[80]
    expected_targets = int(trace.observed[11:80].sum())
    expected_sensing = int(trace.observed[10:79].sum())
    rows = {}
    for arm in ARM_NAMES:
        rows[arm], _ = run_arm(
            trace, model, start, stop, arm, calibration, (0, 4, 8),
            change_threshold=0.25, pollution_threshold=75.0,
        )
    assert {row["denominators"]["full"] for row in rows.values()} == {expected_targets}
    assert {row["sensing_ops"] for row in rows.values()} == {expected_sensing}
    assert all(np.isfinite(row["full_field_mse"]) for row in rows.values())
    assert max(rows["event_r16_silence_cap3"]["per_node_reports"].values()) > 0
    assert rows["event_r16_silence_cap3"]["steady_burst_max"] <= 3


def test_informative_silence_and_no_mixing_are_distinct_interventions() -> None:
    trace, model = _trace(), _model()
    calibration = _calibration(trace)
    kwargs = dict(
        trace=trace, model=model, start=trace.timestamps[10], stop=trace.timestamps[80],
        calibration=calibration, static_nodes=(0, 4, 8),
        change_threshold=0.25, pollution_threshold=75.0,
    )
    received, _ = run_arm(arm="event_r16_received", **kwargs)
    silence, _ = run_arm(arm="event_r16_silence", **kwargs)
    diagonal, _ = run_arm(arm="event_r16_silence_diagonal", **kwargs)
    assert received["action_sha256"] == silence["action_sha256"]
    assert received["reports"] == silence["reports"]
    assert received["full_field_mse"] != silence["full_field_mse"]
    assert diagonal["full_field_mse"] != silence["full_field_mse"]


def test_collision_timer_exposes_attempts_losses_and_listening() -> None:
    edges = np.linspace(0.0, 2.0, 33)
    edges[0], edges[-1] = -np.inf, np.inf
    urgency = np.ones(12)
    collision = _timer_selection((1, 2, 3, 4), urgency, edges, unique=False)
    unique = _timer_selection((1, 2, 3, 4), urgency, edges, unique=True)
    assert collision.delivered == ()
    assert collision.attempted_frames == collision.collided_frames == 4
    assert collision.listener_slot_node_units > 0
    assert unique.delivered == (1, 2, 3)
    assert unique.attempted_frames == 3
    assert unique.collided_frames == 0


def test_invalid_static_roster_fails_closed() -> None:
    trace = _trace()
    with pytest.raises(ValueError, match="invalid"):
        run_arm(
            trace, _model(), trace.timestamps[10], trace.timestamps[80],
            "static_k3", _calibration(trace), (0, 0, 8),
            change_threshold=0.25, pollution_threshold=75.0,
        )


def test_real_consumed_coverage_root_cause_when_source_is_available() -> None:
    archive = (
        resolve_data_root()
        / "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
    )
    if not archive.exists():
        pytest.skip("optional Beijing source archive is absent")
    start, stop = datetime(2015, 3, 1), datetime(2016, 3, 1)
    trace = load_beijing_pm25(archive, start=start, stop=stop)
    row = _coverage(trace, start, stop)
    assert row == {
        "native_hours": 8784,
        "observed_cells": 103287,
        "missing_cells": 2121,
        "complete_hours": 7299,
        "complete_segments": 416,
        "complete_segment_length_median_p90_max": [10.0, 43.5, 149],
        "legacy_complete_blocks": 163,
        "legacy_complete_hours_kept": 3912,
        "legacy_scored_station_hours": 43032,
        "legacy_free_bootstrap_values": 1956,
    }
    assert int(trace.observed[1:].sum()) == 103275


def test_runner_dry_run_does_not_compute_or_write() -> None:
    output = ROOT / "outputs/p1r_beijing/beijing_pm25_continuous_event_frontier_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_beijing_pm25_continuous_event_frontier.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    row = json.loads(completed.stdout)
    assert row == {
        "hardware": False,
        "matrix_rows": 27,
        "native_time_axis": True,
        "ready": True,
        "reserved_evaluation_opened": False,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before
