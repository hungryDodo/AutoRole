from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.room_climate import LOCATION_NODES, RoomClimateMeasurement
from autorole.data.room_climate_event_code import (
    EventCodePolicy,
    build_event_code_basis,
    decode_event_code,
    encode_event_code,
    fit_transition_hazard,
    hybrid_scales,
    load_event_code_config,
    rollout_event_code_policy,
    transition_recovery_target,
)
from autorole.data.room_climate_event_code_evaluation import (
    _incorrect_ages,
    run_event_code_matrix,
)
from autorole.data.room_climate_reporting import (
    fit_reporting_dynamics,
    load_reporting_config,
)
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_timing_content import EventFeatureTrace
from autorole.data.room_climate_timing_content_evaluation import _fit_local_evidence


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_event_code_selector_factorial.yaml"
REPORTING_CONFIG = ROOT / "configs/tasks/room_climate_native_reporting_matrix.yaml"


def _measurement(location: str, measurement_id: int, rows: int = 64) -> RoomClimateMeasurement:
    nodes = np.asarray(LOCATION_NODES[location], dtype=np.int64)
    node_id = np.resize(nodes, rows)
    phase = (np.arange(rows) + 3 * measurement_id) % 48
    occupancy = ((phase >= 10) & (phase < 34)).astype(np.int64)
    offset = node_id.astype(np.float64) * 0.07
    temperature = 20.0 + offset + 0.8 * occupancy + 0.05 * np.sin(np.arange(rows) / 4)
    humidity = 42.0 - offset + 1.5 * occupancy + 0.07 * np.cos(np.arange(rows) / 5)
    if location == "B":
        temperature += 0.3
        humidity -= 0.4
    return RoomClimateMeasurement(
        location=location,
        measurement_id=measurement_id,
        source_path=f"synthetic/{location}_{measurement_id:02d}.csv",
        source_sha256="0" * 64,
        source_git_blob_sha1="0" * 40,
        source_row_count=rows,
        exact_duplicate_rows_collapsed=0,
        event_id=np.arange(1, rows + 1, dtype=np.int64),
        absolute_time_ms=np.arange(rows, dtype=np.int64) * 1000 + measurement_id * 1_000_000,
        relative_time_s=np.arange(rows, dtype=np.int64),
        node_id=node_id,
        climate=np.column_stack((temperature, humidity)),
        occupancy_count=occupancy,
        activity=occupancy,
        door_open=np.zeros(rows, dtype=np.int64),
        window_open=np.zeros(rows, dtype=np.int64),
    )


def _roster() -> tuple[RoomClimateMeasurement, ...]:
    return tuple(
        [_measurement("A", value) for value in range(1, 61)]
        + [_measurement("B", value) for value in range(1, 45)]
    )


def _models(measurements, config):
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(parts["model_fit"], minimum_variance=1.0e-4)
    local = _fit_local_evidence(parts["model_fit"], dynamics, config)
    hazard = fit_transition_hazard(parts["model_fit"], dynamics, config)
    return parts, dynamics, local, hazard


def test_config_freezes_parallel_mechanisms_rates_and_one_byte_code() -> None:
    config = load_event_code_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["source"]["held_location_C_opened"] is False
    assert config["budget"]["report_rate_ceilings"] == [0.1, 0.16, 0.25]
    assert config["budget"]["payload_bytes_per_report"] == 1
    assert len(config["mechanisms"]["static_controls"]) == 2
    assert len(config["mechanisms"]["adaptive_families"]) == 5


def test_event_code_is_local_sign_and_direction_without_magnitude() -> None:
    config = load_event_code_config(CONFIG)
    measurements = _roster()
    parts, dynamics, local, hazard = _models(measurements, config)
    basis = build_event_code_basis(parts["validation"][0], dynamics, config, local, hazard)
    for state in (-1.0, 1.0):
        for direction in (-1.0, 0.0, 1.0):
            assert decode_event_code(encode_event_code(state, direction)) == (state, direction)
    assert basis.wire_code.dtype == np.uint8
    assert set(np.unique(basis.payload_values[:, 0])) <= {-1.0, 1.0}
    assert set(np.unique(basis.payload_values[:, 1])) <= {-1.0, 0.0, 1.0}
    for node in LOCATION_NODES["A"]:
        first = np.flatnonzero(basis.item.node_id == node)[0]
        assert basis.payload_values[first, 1] == 0.0


def test_future_climate_changes_cannot_rewrite_event_code_prefix() -> None:
    config = load_event_code_config(CONFIG)
    measurements = _roster()
    parts, dynamics, local, hazard = _models(measurements, config)
    item = parts["validation"][0]
    cutoff = 32
    climate = np.array(item.climate, copy=True)
    climate[cutoff:] += np.asarray([25.0, -30.0])
    altered = RoomClimateMeasurement(**{**item.__dict__, "climate": climate})
    left = build_event_code_basis(item, dynamics, config, local, hazard)
    right = build_event_code_basis(altered, dynamics, config, local, hazard)
    assert np.array_equal(left.wire_code[:cutoff], right.wire_code[:cutoff])
    assert np.array_equal(left.page_score[:cutoff], right.page_score[:cutoff])
    assert np.array_equal(left.hazard_score[:cutoff], right.hazard_score[:cutoff])


def test_transition_target_uses_only_current_and_past_label_regime() -> None:
    item = _measurement("A", 1)
    target = transition_recovery_target(item, 5.0)
    changed = np.flatnonzero(item.occupancy[1:] != item.occupancy[:-1]) + 1
    first = int(changed[0])
    assert not np.any(target[:first])
    assert target[first] == 1
    labels = np.array(item.occupancy_count, copy=True)
    labels[first + 10 :] = 1 - labels[first + 10 :]
    altered = RoomClimateMeasurement(**{**item.__dict__, "occupancy_count": labels})
    assert np.array_equal(
        transition_recovery_target(altered, 5.0)[: first + 10], target[: first + 10]
    )


def test_all_policies_share_code_and_respect_rate_ceiling() -> None:
    config = load_event_code_config(CONFIG)
    measurements = _roster()
    parts, dynamics, local, hazard = _models(measurements, config)
    bases = tuple(
        build_event_code_basis(item, dynamics, config, local, hazard)
        for item in parts["validation"][:2]
    )
    scales = hybrid_scales(bases, 0.75)
    policies = (
        EventCodePolicy("periodic_event_code", 0.25, phase=1),
        EventCodePolicy("page_event_code", 0.25, threshold=0.0),
        EventCodePolicy("state_change_age_event_code", 0.25, refresh_opportunities=8),
    )
    for basis in bases:
        traces = [rollout_event_code_policy(basis, policy, config, scales) for policy in policies]
        for trace in traces:
            assert trace.payload_bytes == trace.report_count
            assert trace.report_count <= int(np.ceil(0.25 * len(trace.labels))) + 4
            assert np.array_equal(
                trace.payload_values[trace.reports], basis.payload_values[trace.reports]
            )


def test_incorrect_age_resets_only_after_correct_prediction() -> None:
    trace = EventFeatureTrace(
        "A_01", "A", 1, np.ones((5, 1)), np.zeros(5, dtype=np.int8),
        np.asarray([1, 2, 3, 4, 1]), np.asarray([0, 1000, 3000, 6000, 10000]),
        np.zeros(5, dtype=bool), 0, 0, 0,
    )
    probabilities = np.asarray([0.9, 0.9, 0.1, 0.9, 0.9])
    assert np.array_equal(
        _incorrect_ages(trace, probabilities, 0.5),
        np.asarray([0.0, 1.0, 0.0, 0.0, 4.0]),
    )


def test_parallel_matrix_retains_complete_whole_arms_and_no_C() -> None:
    config = load_event_code_config(CONFIG)
    reporting = load_reporting_config(REPORTING_CONFIG)
    measurements = _roster()
    _, _, local, _ = _models(measurements, config)
    result = run_event_code_matrix(
        measurements, config, {"local_evidence_model": local.manifest()}, reporting
    )
    assert result["held_location_C_opened"] is False
    assert result["payload_code"] == {
        "bytes_per_report": 1,
        "fields": ["local_state_sign", "local_logit_change_sign"],
        "magnitude_transmitted": False,
    }
    assert len(result["selected_adaptive_on_A31_40"]) == 3
    assert len(result["arms"]) == 22
    for split in ("mechanism_select", "validation", "development_transfer"):
        assert set(result["results"][split]) == set(result["arms"])
        assert len({row["rows"] for row in result["results"][split].values()}) == 1
    for rate, rows in result["consumed_AB_gates"].items():
        assert rate in {"0.10", "0.16", "0.25"}
        assert set(rows) == {"validation", "development_transfer"}


def test_runner_dry_run_is_nonwriting() -> None:
    output = ROOT / "outputs/p1r_room_climate/room_climate_event_code_selector_factorial_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_room_climate_event_code_selector.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    value = json.loads(completed.stdout)
    assert value["ready"] is True
    assert value["scientific_run"] is False
    assert value["writes_output"] is False
    assert value["held_location_C_opened"] is False
    if before is None:
        assert not output.exists()
    else:
        assert output.read_bytes() == before
