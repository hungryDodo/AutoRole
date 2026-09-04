from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.room_climate import LOCATION_NODES, RoomClimateMeasurement
from autorole.data.room_climate_reporting import (
    fit_reporting_dynamics,
    load_reporting_config,
)
from autorole.data.room_climate_reporting_models import fit_grouped_ridge_logistic
from autorole.data.room_climate_timing_content import (
    build_event_feature_trace,
    load_timing_content_config,
    policy_independent_local_features,
    rollout_local_evidence_policy,
    sparse_trace_from_reports,
)
from autorole.data.room_climate_timing_content_evaluation import (
    run_timing_content_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_reporting_timing_content_factorial.yaml"
PARENT_CONFIG = ROOT / "configs/tasks/room_climate_native_reporting_matrix.yaml"


def _measurement(location: str, measurement_id: int, rows: int = 64) -> RoomClimateMeasurement:
    nodes = np.asarray(LOCATION_NODES[location], dtype=np.int64)
    node_id = np.resize(nodes, rows)
    phase = (np.arange(rows) + 3 * measurement_id) % 48
    occupancy = ((phase >= 10) & (phase < 34)).astype(np.int64)
    node_offset = node_id.astype(np.float64) * 0.07
    temperature = 20.0 + node_offset + 0.8 * occupancy + 0.05 * np.sin(np.arange(rows) / 4)
    humidity = 42.0 - node_offset + 1.5 * occupancy + 0.07 * np.cos(np.arange(rows) / 5)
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


def _dynamics():
    parent = load_reporting_config(PARENT_CONFIG)
    fit = tuple(_measurement("A", value) for value in range(1, 5))
    return fit_reporting_dynamics(fit, minimum_variance=1.0e-4), parent


def _sparse(item: RoomClimateMeasurement):
    reports = np.arange(len(item.event_id)) % 5 == 4
    payload = np.column_stack((np.arange(len(reports)), -np.arange(len(reports))))
    return sparse_trace_from_reports(
        item,
        reports=reports,
        selector_scores=np.linspace(0.0, 1.0, len(reports)),
        payload_values=payload,
        payload_bytes_per_report=4,
    )


def test_config_freezes_received_event_semantics_and_held_location() -> None:
    config = load_timing_content_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["date"] == "2026-09-04"
    assert config["source"]["held_location_C_opened"] is False
    assert config["causal_semantics"]["sink_cut"].startswith("At any wall-clock query")
    assert config["factorial"]["sink_views"] == [
        "timing_only",
        "content_state_only",
        "timing_and_content",
    ]
    assert config["mechanisms"]["parallel_local_families"] == [
        "reset_page",
        "local_logit_innovation",
        "local_logit_confidence",
    ]


def test_suppressed_value_and_source_identity_are_not_sink_features() -> None:
    item = _measurement("A", 41)
    trace = _sparse(item)
    original = build_event_feature_trace(trace, "timing_and_content")
    payload = np.column_stack(
        (np.arange(len(trace.reports)), -np.arange(len(trace.reports)))
    ).astype(np.float64)
    payload[~trace.reports] = 1.0e9
    rebuilt = sparse_trace_from_reports(
        item,
        reports=trace.reports,
        selector_scores=trace.selector_scores,
        payload_values=payload,
        payload_bytes_per_report=4,
    )
    nodes = np.array(trace.native_node_id, copy=True)
    nodes[~trace.reports] = np.roll(nodes[~trace.reports], 1)
    changed = replace(rebuilt, native_node_id=nodes)
    modified = build_event_feature_trace(changed, "timing_and_content")
    assert np.array_equal(original.sink_features, modified.sink_features)


def test_timing_only_is_payload_invariant_and_future_safe() -> None:
    trace = _sparse(_measurement("A", 41))
    timing = build_event_feature_trace(trace, "timing_only")
    payload = np.array(trace.payload_values, copy=True)
    payload[30:] *= -100.0
    changed = replace(trace, payload_values=payload)
    modified = build_event_feature_trace(changed, "timing_only")
    full = build_event_feature_trace(changed, "timing_and_content")
    assert np.array_equal(timing.sink_features, modified.sink_features)
    assert np.array_equal(
        build_event_feature_trace(trace, "timing_and_content").sink_features[:30],
        full.sink_features[:30],
    )


def test_payload_reverse_preserves_trace_and_work_but_changes_content() -> None:
    trace = _sparse(_measurement("A", 41))
    original = build_event_feature_trace(trace, "timing_and_content")
    reversed_view = build_event_feature_trace(
        trace, "timing_and_content", reverse_payload_within_node=True
    )
    assert np.array_equal(original.reports, reversed_view.reports)
    assert original.payload_bytes == reversed_view.payload_bytes
    assert not np.array_equal(original.sink_features, reversed_view.sink_features)


def test_local_evidence_policy_is_causal_and_respects_each_node_budget() -> None:
    config = load_timing_content_config(CONFIG)
    dynamics, _ = _dynamics()
    fit = tuple(_measurement("A", value) for value in range(1, 5))
    features = np.concatenate(
        [policy_independent_local_features(item, dynamics, config) for item in fit]
    )
    labels = np.concatenate([item.occupancy.astype(np.int8) for item in fit])
    groups = np.concatenate(
        [np.full(len(item.event_id), index) for index, item in enumerate(fit)]
    )
    model = fit_grouped_ridge_logistic(
        features, labels, groups, ridge=0.01, maximum_iterations=30, tolerance=1e-7
    )
    item = _measurement("A", 41)
    trace = rollout_local_evidence_policy(
        item,
        dynamics,
        config,
        model,
        family="local_logit_innovation",
        threshold=0.05,
    )
    climate = np.array(item.climate, copy=True)
    climate[40:] += 100.0
    changed = replace(item, climate=climate)
    modified = rollout_local_evidence_policy(
        changed,
        dynamics,
        config,
        model,
        family="local_logit_innovation",
        threshold=0.05,
    )
    assert np.array_equal(trace.reports[:40], modified.reports[:40])
    for node in LOCATION_NODES["A"]:
        opportunities = int(np.count_nonzero(item.node_id == node))
        reports = int(np.count_nonzero(trace.reports & (item.node_id == node)))
        assert reports <= opportunities // 4


def test_parallel_factorial_runs_all_arms_on_one_full_denominator() -> None:
    config = load_timing_content_config(CONFIG)
    parent = {
        "config": load_reporting_config(PARENT_CONFIG),
        "fit_and_selection": {
            "reset_fast_page_innovation": {
                "policy": {"name": "reset_fast_page_innovation", "threshold": 0.2}
            },
            "periodic_per_node": {
                "policy": {"name": "periodic_per_node", "phase": 0}
            },
        },
    }
    result = run_timing_content_matrix(_roster(), config, parent)
    expected = {
        "page_timing_only",
        "page_content_state_only",
        "page_timing_and_content",
        "page_payload_reverse",
        "periodic_timing_only",
        "periodic_timing_and_content",
        "local_logit_innovation",
        "local_logit_confidence",
    }
    for split in ("mechanism_select", "validation", "development_transfer"):
        assert set(result["results"][split]) == expected
        assert len({row["rows"] for row in result["results"][split].values()}) == 1
    assert result["case_counts"] == {
        "model_fit": 30,
        "mechanism_select": 10,
        "validation": 20,
        "development_transfer": 44,
    }
    assert result["held_location_C_opened"] is False
    assert result["boundaries"]["no_suppressed_source_identity_or_payload_feature"] is True


def test_runner_dry_run_is_nonwriting() -> None:
    output = ROOT / "outputs/p1r_room_climate/room_climate_reporting_timing_content_factorial_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_room_climate_timing_content_factorial.py"],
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
