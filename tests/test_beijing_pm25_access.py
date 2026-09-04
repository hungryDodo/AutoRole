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
from autorole.data.beijing_pm25_access import (
    ACCESS_ARMS,
    AccessPlan,
    _event_plan,
    _record_work,
    _reference_plan,
    fit_shared_trigger,
    run_access_arm,
)
from autorole.data.beijing_pm25_state_space import ForecastModel
from autorole.data.beijing_pm25_access_frontier import load_access_frontier_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_priced_access_frontier.yaml"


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


def _trace(hours: int = 120) -> BeijingPM25Trace:
    start = datetime(2020, 1, 1)
    time = np.arange(hours, dtype=float)[:, None]
    node = np.arange(12, dtype=float)[None, :]
    values = (
        np.sin(time * 0.17)
        + 0.35 * np.cos(time * 0.043)
        + 0.15 * np.sin(time * 0.11 + node * 0.41)
        + node * 0.015
    )
    observed = np.ones_like(values, dtype=bool)
    observed[51, 2] = False
    observed[74:77, 7] = False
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


def _trigger(trace: BeijingPM25Trace):
    return fit_shared_trigger(
        trace,
        trace.timestamps[0],
        trace.timestamps[35],
        trace.timestamps[35],
        trace.timestamps[70],
        ridge=0.01,
    )


def test_access_config_locks_parallel_matrix_and_reserved_boundary() -> None:
    config = load_access_frontier_config(CONFIG)
    assert config["matrix"]["expected_rows"] == len(ACCESS_ARMS) == 20
    assert config["source"]["reserved_evaluation_opened"] is False
    assert config["logical_access"]["frame_overhead_bytes"] == 9
    assert config["task"]["shared_trigger_model"].startswith("one_train_fitted_scalar")


@pytest.mark.parametrize("section,field", [
    ("matrix", "diagnostics"),
    ("logical_access", "frame_overhead_bytes"),
    ("source", "reserved_evaluation_opened"),
])
def test_access_config_rejects_boundary_mutation(
    tmp_path: Path, section: str, field: str,
) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    current = value[section][field]
    if isinstance(current, list):
        value[section][field] = current[:-1]
    elif isinstance(current, bool):
        value[section][field] = not current
    else:
        value[section][field] = current + 1
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_access_frontier_config(path)


def test_shared_trigger_fit_is_scalar_and_prefix_only() -> None:
    trace = _trace()
    poison = trace.values.copy()
    poison[70:] = 1.0e6
    poison.setflags(write=False)
    changed = replace(trace, values=poison)
    left, right = _trigger(trace), _trigger(changed)
    assert left.weight == right.weight
    assert left.bias == right.bias
    assert left.residual_variance == right.residual_variance > 0
    assert left.thresholds == right.thresholds
    for rate in left.timer_edges:
        np.testing.assert_array_equal(left.timer_edges[rate], right.timer_edges[rate])
    assert set(left.thresholds) == {0.10, 0.16, 0.25}


def test_fixed_slots_price_missing_status_and_silence() -> None:
    trigger = _trigger(_trace())
    observed = np.ones(12, dtype=bool)
    observed[2] = False
    plan = _event_plan(
        "shared_r16_status_slots",
        10,
        observed,
        np.ones(12),
        {1, 5},
        trigger,
    )
    assert plan.delivered == (1, 5)
    assert plan.status == (2,)
    assert plan.silent == tuple(node for node in range(12) if node not in (1, 2, 5))
    assert plan.sink_listen_slots == 12
    assert plan.delay_slots == 6


def test_availability_aware_covariance_reference_pays_twelve_probes() -> None:
    observed = np.ones(12, dtype=bool)
    observed[[1, 8]] = False
    model = _model()
    plan = _reference_plan(
        "covariance_available_k3_probe_grant",
        3,
        observed,
        np.eye(12),
        model,
        (0, 4, 8),
    )
    assert plan.probes == tuple(range(12))
    assert plan.status == ()
    assert set(plan.delivered).isdisjoint({1, 8})
    assert len(plan.delivered) == 3
    assert plan.sink_listen_slots == 15
    assert plan.sensor_listen_slots == 12


def test_collision_attempts_are_charged_even_when_not_delivered() -> None:
    trigger = _trigger(_trace())
    observed = np.ones(12, dtype=bool)
    urgency = np.ones(12)
    plan = _event_plan(
        "shared_r25_status_timer32_collision",
        10,
        observed,
        urgency,
        {1, 2, 3, 4},
        trigger,
    )
    assert plan.delivered == ()
    assert plan.collided_frames == 4
    assert set(plan.attempted_measurements) == {1, 2, 3, 4}
    totals: dict[str, float | int] = {}
    per_node = np.zeros(12, dtype=int)
    _record_work(
        totals,
        plan,
        per_node,
        frame_overhead=9,
        measurement_bytes=2,
        status_bytes=1,
        bid_bytes=1,
        grant_bytes=2,
    )
    assert totals["measurement_frames"] == 0
    assert totals["attempted_measurement_frames"] == 4
    assert totals["tx_frame_bytes"] == 4 * 11
    assert int(per_node.sum()) == 4


def test_bid_cap_charges_bid_grant_and_measurement_phases() -> None:
    trigger = _trigger(_trace())
    observed = np.ones(12, dtype=bool)
    plan = _event_plan(
        "shared_r16_status_bid_cap3",
        20,
        observed,
        np.arange(12, dtype=float),
        {1, 3, 5, 7},
        trigger,
    )
    assert plan.bids == plan.grant_receivers == (1, 3, 5, 7)
    assert len(plan.delivered) == 3
    totals: dict[str, float | int] = {}
    _record_work(
        totals,
        plan,
        np.zeros(12, dtype=int),
        frame_overhead=9,
        measurement_bytes=2,
        status_bytes=1,
        bid_bytes=1,
        grant_bytes=2,
    )
    assert totals["bid_frames"] == 4
    assert totals["grant_frames"] == 1
    assert totals["attempted_measurement_frames"] == 3
    assert totals["origin_payload_bytes"] == 4 + 2 + 6


def test_all_parallel_access_arms_share_denominator_and_sensing() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    start, stop = trace.timestamps[70], trace.timestamps[115]
    expected_targets = int(trace.observed[71:115].sum())
    expected_sensing = int(trace.observed[70:114].sum())
    rows = {
        arm: run_access_arm(trace, model, trigger, start, stop, arm, (0, 4, 8))[0]
        for arm in ACCESS_ARMS
    }
    assert {row["denominators"]["full"] for row in rows.values()} == {expected_targets}
    assert {row["sensing_ops"] for row in rows.values()} == {expected_sensing}
    assert all(np.isfinite(row["full_field_mse"]) for row in rows.values())
    assert rows["shared_r16_status_rotate3"]["steady_burst_max"] <= 3
    assert rows["shared_r16_status_bid_cap3"]["steady_burst_max"] <= 3


def test_status_received_ablation_has_exact_candidate_network_work() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    args = (trace, model, trigger, trace.timestamps[70], trace.timestamps[115])
    candidate, _ = run_access_arm(*args, "shared_r25_status_slots", (0, 4, 8))
    received, _ = run_access_arm(*args, "shared_r25_status_received_slots", (0, 4, 8))
    for field in (
        "reports", "missing_status_frames", "total_tx_frames", "tx_frame_bytes",
        "rx_frame_bytes", "sink_listen_slots", "sensor_listen_slots",
        "maximum_node_tx_frames",
    ):
        assert candidate[field] == received[field]
    assert candidate["full_field_mse"] != received["full_field_mse"]


@pytest.mark.parametrize("nodes", [(0, 0, 8), (-1, 4, 8), (0, 4, 12), (0, 4)])
def test_invalid_static_roster_fails_closed(nodes: tuple[int, ...]) -> None:
    trace = _trace()
    with pytest.raises(ValueError, match="invalid"):
        run_access_arm(
            trace,
            _model(),
            _trigger(trace),
            trace.timestamps[70],
            trace.timestamps[115],
            "static_k3_slots",
            nodes,
        )


def test_access_runner_dry_run_does_not_compute_or_write() -> None:
    output = ROOT / "outputs/p1r_beijing/beijing_pm25_priced_access_frontier_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_beijing_pm25_priced_access_frontier.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(completed.stdout) == {
        "hardware": False,
        "matrix_rows": 20,
        "ready": True,
        "reserved_evaluation_opened": False,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before
