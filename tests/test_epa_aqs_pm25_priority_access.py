from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import ChangeCalibration, LabelData
from autorole.data.epa_aqs_pm25_priority_access import (
    MECHANISMS,
    _one_step,
    _payload,
    _slots,
    run_threshold_priority_access,
)
from autorole.data.epa_aqs_pm25_priority_access_experiment import (
    _two_way_interval,
    load_priority_access_config,
)


def _readonly(value) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def _fixture() -> tuple[EPAAQSFieldTrace, LabelData, ChangeCalibration]:
    hours, nodes = 72, 4
    node_ids = tuple(f"node-{index}" for index in range(nodes))
    timestamps = tuple(
        datetime(2023, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    observed = np.ones((hours, nodes), dtype=np.bool_)
    severity = np.full((hours, nodes), 0.25)
    for index in range(hours):
        high = index % 4
        if high:
            severity[index, :high] = 1.0 + 0.1 * np.arange(1, high + 1)
    extent = np.sum(severity >= 1.0, axis=1)
    label = LabelData(*tuple(_readonly(row) for row in (
        severity, observed, np.ones(hours, dtype=np.bool_), extent >= 2, extent,
    )))
    trace = EPAAQSFieldTrace(
        "chicago", 2023, timestamps, node_ids,
        _readonly(np.column_stack((np.arange(nodes), np.zeros(nodes)))),
        _readonly(np.zeros((hours, nodes))), _readonly(observed),
        _readonly(np.full((hours, nodes), "", dtype="<U1")),
        {"held_values_opened": False},
    )
    calibration = ChangeCalibration(
        "chicago", 2022, node_ids, _readonly(np.ones(nodes)),
        _readonly(np.zeros(nodes)), _readonly(np.ones(nodes)),
        (100,) * nodes, "a" * 64,
    )
    return trace, label, calibration


def test_unique_window_exactly_reproduces_two_crossing_semantics() -> None:
    trace, label, calibration = _fixture()
    result = run_threshold_priority_access(
        "fixture", trace, label, calibration, "threshold_unique_wn", 17
    )
    expected = label.field_event[list(result.decision_indices)]
    assert np.array_equal(result.detection_scores >= 1.0, expected)
    assert np.all(result.delivered_counts == np.minimum(result.high_node_counts, 2))
    assert not np.any(result.collision_slot_counts)
    assert result.work.access_underfilled_steps == 0
    assert result.work.attempted_frames == result.work.delivered_frames
    assert result.all_node_sensing_ops == 72 * 4
    assert result.all_node_priority_compute_ops == 72 * 4
    assert result.admission_eligible is False


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_public_slots_do_not_depend_on_peer_current_priority(mechanism: str) -> None:
    nodes = ("a", "b", "c", "d")
    payload = _payload("fixture", "2023-01-01T00:00:00+00:00", 31)
    first = _slots(
        mechanism, nodes, np.asarray([True, False, True, False]), payload,
        sift_alpha=0.8,
    )[0]
    changed = _slots(
        mechanism, nodes, np.asarray([True, True, True, True]), payload,
        sift_alpha=0.8,
    )[0]
    assert first[0] == changed[0]
    assert first[2] == changed[2]
    assert first[1] == -1 and changed[1] >= 0


def test_collision_underfill_and_close_accounting_are_explicit() -> None:
    nodes = ("a", "b", "c", "d")
    severity = np.asarray([1.4, 1.3, 1.2, 1.1])
    collision = None
    for seed in range(1, 1000):
        payload = _payload("fixture", "2023-01-01T00:00:00+00:00", seed)
        row = _one_step(
            nodes, severity, "threshold_hash_w8_one_shot", payload,
            threshold=1.0, maximum_reports=2, data_frame_bytes=13,
            frame_overhead_bytes=9, sift_alpha=0.8,
        )
        if row["collided"] and len(row["delivered"]) < 2:
            collision = row
            break
    assert collision is not None
    assert len(collision["attempted"]) == (
        len(collision["delivered"]) + len(collision["collided"])
    )
    assert collision["score"] == 0.0

    closed = None
    for seed in range(1, 1000):
        payload = _payload("fixture", "2023-01-01T01:00:00+00:00", seed)
        row = _one_step(
            nodes, severity, "threshold_unique_wn", payload,
            threshold=1.0, maximum_reports=2, data_frame_bytes=13,
            frame_overhead_bytes=9, sift_alpha=0.8,
        )
        if row["suppressed"]:
            closed = row
            break
    assert closed is not None
    assert closed["close_bytes"] == 10
    assert all(closed["rx_bytes"][node] >= 10 for node in closed["suppressed"])
    assert len(closed["delivered"]) == 2


def test_future_values_cannot_change_a_completed_prefix() -> None:
    trace, label, calibration = _fixture()
    baseline = run_threshold_priority_access(
        "fixture", trace, label, calibration, "threshold_sift32_one_shot", 41
    )
    severity = label.severity.copy()
    severity[40:] = 4.0
    changed = replace(label, severity=_readonly(severity))
    replay = run_threshold_priority_access(
        "fixture", trace, changed, calibration, "threshold_sift32_one_shot", 41
    )
    for name in (
        "detection_scores", "high_node_counts", "attempted_counts",
        "delivered_counts", "collision_slot_counts", "elapsed_minislots",
    ):
        assert np.array_equal(getattr(baseline, name)[:40], getattr(replay, name)[:40])
    assert baseline.trace_sha256 != replay.trace_sha256


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_replay_is_deterministic_json_safe_and_work_reconciles(mechanism: str) -> None:
    trace, label, calibration = _fixture()
    left = run_threshold_priority_access(
        "fixture", trace, label, calibration, mechanism, 53
    )
    right = run_threshold_priority_access(
        "fixture", trace, label, calibration, mechanism, 53
    )
    assert left.trace_sha256 == right.trace_sha256
    assert np.array_equal(left.detection_scores, right.detection_scores)
    work = left.work
    assert work.attempted_frames == work.delivered_frames + work.collided_frames
    assert work.gateway_listener_minislots == work.elapsed_minislots
    assert work.sensor_data_tx_bytes == work.attempted_frames * 13
    assert work.gateway_data_rx_bytes == work.delivered_frames * 13
    json.dumps(work.__dict__, allow_nan=False)


def test_invalid_information_and_access_parameters_fail_closed() -> None:
    trace, label, calibration = _fixture()
    severity = label.severity.copy()
    severity[3, 0] = np.nan
    poison = replace(label, severity=_readonly(severity))
    with pytest.raises(ValueError, match="unavailable"):
        run_threshold_priority_access(
            "fixture", trace, poison, calibration, "threshold_unique_wn", 1
        )
    with pytest.raises(ValueError, match="invalid"):
        run_threshold_priority_access(
            "fixture", trace, label, calibration, "threshold_unique_wn", 1,
            threshold=0.95,
        )


def test_config_freezes_parallel_matrix_and_rejects_drift(tmp_path: Path) -> None:
    config = load_priority_access_config()
    assert tuple(config["matrix"]["mechanisms"]) == MECHANISMS
    assert len(config["matrix"]["semantic_seeds"]) == 8
    assert config["matrix"]["expected_rows"] == 96
    assert config["source"]["held_values_opened"] is False
    poison = tmp_path / "poison.yaml"
    source = Path("configs/tasks/epa_aqs_pm25_threshold_priority_access.yaml").read_text()
    poison.write_text(source.replace("slots: 8", "slots: 9"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_priority_access_config(poison)


def test_two_way_bootstrap_is_deterministic_and_paired() -> None:
    values = np.asarray([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]])
    assert _two_way_interval(values, 1000, 71) == _two_way_interval(values, 1000, 71)
    assert _two_way_interval(values, 1000, 71)[0] > 0


def test_runner_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    output = Path("outputs/p1r_epa_aqs/epa_aqs_pm25_threshold_priority_access_v1.json")
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_priority_access.py",
         "--data-root", str(tmp_path)],
        check=True, capture_output=True, text=True,
    )
    status = json.loads(completed.stdout)
    assert status == {
        "actual": False,
        "expected_rows": 96,
        "mechanisms": 3,
        "opens_held_2024": False,
        "opens_parent_result": False,
        "opens_source": False,
        "ready": True,
        "semantic_seeds": 8,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
