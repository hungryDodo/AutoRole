from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.room_climate import LOCATION_NODES, RoomClimateMeasurement
from autorole.data.room_climate_matched_logit import (
    load_matched_logit_config,
    selected_parent_threshold,
    sparse_logit_from_reporting_policy,
)
from autorole.data.room_climate_matched_logit_evaluation import (
    run_matched_logit_matrix,
)
from autorole.data.room_climate_reporting import (
    ReportingPolicy,
    fit_reporting_dynamics,
    load_reporting_config,
    rollout_policy_set,
)
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_timing_content_evaluation import _fit_local_evidence


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_matched_logit_selector_matrix.yaml"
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


def _roster(rows: int = 64) -> tuple[RoomClimateMeasurement, ...]:
    return tuple(
        [_measurement("A", value, rows) for value in range(1, 61)]
        + [_measurement("B", value, rows) for value in range(1, 45)]
    )


def _timing_parent(config, reporting_config, measurements):
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(parts["model_fit"], minimum_variance=1.0e-4)
    local = _fit_local_evidence(parts["model_fit"], dynamics, config)
    rows = {
        "local_logit_innovation": [
            {
                "selection_macro_average_precision": 0.7,
                "selection_report_fraction": 0.2,
                "threshold": 0.2,
            },
            {
                "selection_macro_average_precision": 0.8,
                "selection_report_fraction": 0.1,
                "threshold": 0.4,
            },
        ],
        "local_logit_confidence": [
            {
                "selection_macro_average_precision": 0.75,
                "selection_report_fraction": 0.15,
                "threshold": 1.0,
            }
        ],
    }
    return {
        "local_evidence_model": local.manifest(),
        "fit_and_selection": {
            name: {"selection_rows": value} for name, value in rows.items()
        },
        "parent_result": {
            "page_policy": {"name": "reset_fast_page_innovation", "threshold": 0.2}
        },
    }


def test_config_freezes_matched_payload_and_demotes_unmodeled_switch_cost() -> None:
    config = load_matched_logit_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["date"] == "2026-09-04"
    assert config["source"]["held_location_C_opened"] is False
    assert config["budget"]["reporter_switches_are_diagnostic_not_work"] is True
    assert config["mechanisms"]["candidate"] == "local_logit_innovation"


def test_parent_threshold_selection_is_fit_selection_only_and_deterministic() -> None:
    parent = {
        "fit_and_selection": {
            "local_logit_innovation": {
                "selection_rows": [
                    {
                        "selection_macro_average_precision": 0.8,
                        "selection_report_fraction": 0.2,
                        "threshold": 0.1,
                    },
                    {
                        "selection_macro_average_precision": 0.8,
                        "selection_report_fraction": 0.1,
                        "threshold": 0.4,
                    },
                ]
            }
        }
    }
    assert selected_parent_threshold(parent, "local_logit_innovation") == 0.4


def test_reporting_schedule_changes_only_payload_representation() -> None:
    config = load_matched_logit_config(CONFIG)
    reporting_config = load_reporting_config(REPORTING_CONFIG)
    fit = tuple(_measurement("A", value) for value in range(1, 5))
    dynamics = fit_reporting_dynamics(fit, minimum_variance=1.0e-4)
    local = _fit_local_evidence(fit, dynamics, config)
    items = (_measurement("A", 41),)
    policy = ReportingPolicy("periodic_per_node", phase=2)
    original = rollout_policy_set(items, policy, dynamics, reporting_config)[0]
    matched = sparse_logit_from_reporting_policy(
        items, policy, dynamics, config, reporting_config, local
    )[0]
    assert np.array_equal(original.reports, matched.reports)
    assert matched.report_count == original.report_count
    assert matched.payload_bytes == 4 * matched.report_count
    assert np.all(matched.payload_values[~matched.reports] == 0.0)


def test_parallel_matrix_compares_complete_matched_logit_arms() -> None:
    config = load_matched_logit_config(CONFIG)
    reporting_config = load_reporting_config(REPORTING_CONFIG)
    measurements = _roster()
    parent = _timing_parent(config, reporting_config, measurements)
    result = run_matched_logit_matrix(
        measurements, config, parent, reporting_config
    )
    expected = {
        "all_report_logit",
        "fit_priority_logit",
        "periodic_logit",
        "page_logit",
        "local_logit_confidence",
        "local_logit_innovation",
        "innovation_timing_only",
        "innovation_payload_reverse",
    }
    for split in ("mechanism_select", "validation", "development_transfer"):
        assert set(result["results"][split]) == expected
        assert len({row["rows"] for row in result["results"][split].values()}) == 1
    assert result["strongest_matched_control_selected_on_A31_40"] in {
        "fit_priority_logit",
        "periodic_logit",
        "page_logit",
        "local_logit_confidence",
    }
    assert set(result["consumed_AB_gate"]["splits"]) == {
        "validation",
        "development_transfer",
    }
    assert result["local_evidence_model_exactly_reproduced_parent"] is True
    assert result["held_location_C_opened"] is False
    assert result["boundaries"]["reporter_switches_are_reported_but_not_a_resource_gate"] is True


def test_runner_dry_run_does_not_create_or_change_output() -> None:
    output = ROOT / "outputs/p1r_room_climate/room_climate_matched_logit_selector_matrix_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_room_climate_matched_logit_selector.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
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
