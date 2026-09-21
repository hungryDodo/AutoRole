from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import (
    LabelData,
    average_precision,
    change_label,
    fit_change_calibration,
    load_event_profile_config,
)
from autorole.data.epa_aqs_pm25_sentinel_factorial import load_sentinel_factorial_config
from autorole.data.epa_aqs_pm25_sentinel_model import (
    build_sentinel_action,
    detect_sentinel_events,
    fit_detector_calibration,
    full_onset_risk,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots_experiment import (
    MECHANISMS,
    evaluate_task_conflict_slots,
    fit_assignments,
    load_task_conflict_slots_config,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots_metrics import (
    complete_observed_event_episodes,
    replay_row,
)


def _trace(deployment: str, year: int, *, seed: int) -> EPAAQSFieldTrace:
    hours, nodes = 8760, 4
    rng = np.random.default_rng(seed)
    time = np.arange(hours)
    common = np.sin(2 * np.pi * time / 24) + 0.5 * np.sin(2 * np.pi * time / 168)
    values = np.column_stack([
        8.0 + common * (1 + 0.08 * node) + rng.normal(0, 0.25, hours)
        for node in range(nodes)
    ])
    for ordinal, start in enumerate(range(36, hours - 2, 91)):
        changed = (ordinal % nodes, (ordinal + 1) % nodes, (ordinal + 2) % nodes)
        values[start, list(changed)] += np.asarray([4.0, 6.0, 8.0])
    observed = np.ones((hours, nodes), dtype=np.bool_)
    qualifiers = np.full((hours, nodes), "", dtype="<U1")
    coordinates = np.column_stack((
        np.linspace(39.0, 39.3, nodes), np.linspace(-75.3, -75.0, nodes)
    ))
    for array in (values, observed, qualifiers, coordinates):
        array.setflags(write=False)
    timestamps = tuple(
        datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    return EPAAQSFieldTrace(
        deployment, year, timestamps,
        tuple(f"{deployment}-{index}" for index in range(nodes)), coordinates,
        values, observed, qualifiers, {"held_values_opened": False},
    )


def _traces() -> dict[tuple[str, int], EPAAQSFieldTrace]:
    return {
        ("philadelphia", 2021): _trace("philadelphia", 2021, seed=1),
        ("philadelphia", 2022): _trace("philadelphia", 2022, seed=2),
        ("philadelphia", 2023): _trace("philadelphia", 2023, seed=3),
        ("chicago", 2022): _trace("chicago", 2022, seed=4),
        ("chicago", 2023): _trace("chicago", 2023, seed=5),
        ("minneapolis", 2022): _trace("minneapolis", 2022, seed=6),
        ("minneapolis", 2023): _trace("minneapolis", 2023, seed=7),
    }


def _calibration(trace: EPAAQSFieldTrace):
    label_config = load_event_profile_config()["labels"]["fit_ar95_spatial_change"]
    calibration = fit_change_calibration(
        trace, ridge=label_config["ridge"],
        quantile=label_config["absolute_residual_fit_quantile"],
    )
    label = change_label(
        trace, calibration, minimum_nodes=label_config["minimum_changing_nodes"]
    )
    return calibration, label


def _parent(traces: dict[tuple[str, int], EPAAQSFieldTrace]) -> dict[str, object]:
    config = load_task_conflict_slots_config()
    label_config = load_event_profile_config()["labels"]["fit_ar95_spatial_change"]
    detector_config = load_sentinel_factorial_config()["detector"]
    calibrations = {}
    comparisons, rows, cache = {}, [], {}
    identity = {
        "selector": "receiver_uncertainty_age_pair",
        "detector": "fit_logistic_order_statistics",
    }
    for row in config["source"]["fields"]:
        fit_key = row["fit_deployment"], row["fit_year"]
        if fit_key not in cache:
            fit = traces[fit_key]
            calibration, fit_label = _calibration(fit)
            detector = fit_detector_calibration(
                fit,
                fit_label,
                calibration,
                severity_clip=detector_config["severity_clip"],
                logistic_ridge=detector_config["logistic_ridge"],
                logistic_iterations=detector_config["logistic_newton_iterations"],
                extent_ridge=detector_config["extent_ridge"],
                negative_quantile=detector_config["negative_score_quantile_for_alert"],
            )
            cache[fit_key] = fit, fit_label, calibration, detector
            calibrations[f"{fit_key[0]}_{fit_key[1]}"] = {
                "change_calibration_sha256": calibration.sha256,
                "detector_calibration_sha256": detector.sha256,
            }
        fit, fit_label, calibration, detector = cache[fit_key]
        evaluation = traces[row["evaluation_deployment"], row["evaluation_year"]]
        label = change_label(
            evaluation, calibration, minimum_nodes=label_config["minimum_changing_nodes"]
        )
        action = build_sentinel_action(
            fit, fit_label, evaluation, label, calibration, identity["selector"]
        )
        detection = detect_sentinel_events(label, action, detector, identity["detector"])
        score = np.full(len(evaluation.timestamps_gmt), np.nan)
        score[list(action.decision_indices)] = detection.scores
        state_valid = label.node_valid.all(axis=1) & np.isfinite(score)
        risk, onset = full_onset_risk(label)
        onset_valid = risk & np.isfinite(score)
        onset_ap = average_precision(onset, score, onset_valid)
        comparisons[row["id"]] = {
            "threshold_unique_wn": {"reference_onset_average_precision": onset_ap}
        }
        rows.append({
            "field": row["id"],
            "mechanism": "threshold_unique_wn",
            "decision_hours": len(action.decision_indices),
            "event_positive_hours": int(np.sum(state_valid & label.field_event)),
            "onsets": int(np.sum(onset & onset_valid)),
            "change_calibration_sha256": calibration.sha256,
        })
    return {
        "calibrations": calibrations,
        "comparisons_to_parent_control": comparisons,
        "parent_control_identity": identity,
        "rows": rows,
    }


def test_config_freezes_fit_only_equal_budget_design(tmp_path: Path) -> None:
    config = load_task_conflict_slots_config()
    assert tuple(config["matrix"]["mechanisms"]) == MECHANISMS
    assert tuple(config["matrix"]["matched_controls"]) == ("geometry_far", "public_hash")
    assert config["role_fit"]["slot_count"] == "ceil_node_count_over_2"
    assert config["role_fit"]["fit_complete_hours_only"] is True
    assert config["source"]["held_values_opened"] is False
    assert config["boundaries"]["no_2024_outcome_access"] is True
    poison = tmp_path / "poison.yaml"
    source = Path("configs/tasks/epa_aqs_pm25_task_conflict_slots.yaml").read_text()
    poison.write_text(source.replace("minimum_fields_beating_both_controls: 3",
                                     "minimum_fields_beating_both_controls: 2"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_task_conflict_slots_config(poison)


def test_fit_assignments_ignore_evaluation_values_and_reuse_fit_identity() -> None:
    config = load_task_conflict_slots_config()
    fit = _trace("chicago", 2022, seed=31)
    evaluation = _trace("chicago", 2023, seed=32)
    _cal, fit_label = _calibration(fit)
    before = fit_assignments(fit, fit_label, config)
    values = evaluation.values.copy()
    values[100:] += 1000.0
    values.setflags(write=False)
    replace(evaluation, values=values)  # Poison exists but is outside the fitting API.
    after = fit_assignments(fit, fit_label, config)
    for mechanism in MECHANISMS:
        left = before["mechanisms"][mechanism]
        right = after["mechanisms"][mechanism]
        assert left["assignment_sha256"] == right["assignment_sha256"]
        assert np.array_equal(left["assignment"], right["assignment"])


def test_full_sourcefree_matrix_reconciles_roles_costs_and_boundaries() -> None:
    traces = _traces()
    result = evaluate_task_conflict_slots(
        traces, load_task_conflict_slots_config(), _parent(traces)
    )
    json.dumps(result, allow_nan=False)
    assert result["checks"]["rows"] == result["checks"]["expected_rows"] == 16
    assert result["checks"]["matched_slot_counts_and_loads"] is True
    assert result["checks"]["same_candidate_sensing_and_compute"] is True
    assert result["checks"]["same_valid_hours_payload_and_close_rule"] is True
    assert result["checks"]["all_role_switch_counts_zero"] is True
    assert result["checks"]["all_parent_controls_reproduced"] is True
    assert result["checks"]["all_arms_task_admission_ineligible"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert len(result["comparisons"]) == 4
    assert len(result["parent_control_reproductions"]) == 4
    assert all(
        row["reproduced"] is True
        and len(row["evaluation_masks_sha256"]) == 64
        for row in result["parent_control_reproductions"].values()
    )
    assert all(len(row["controls"]) == 2 for row in result["comparisons"].values())
    philly = result["assignments"]["philadelphia_2021"]["mechanisms"]
    rows = {
        (row["field"], row["mechanism"]): row for row in result["rows"]
    }
    for field in ("philadelphia_selection_2022", "philadelphia_temporal_replication_2023"):
        for mechanism in MECHANISMS:
            assert rows[field, mechanism]["assignment_sha256"] == philly[mechanism][
                "assignment_sha256"
            ]
    for row in result["rows"]:
        assert row["attempted_frames"] == row["delivered_frames"] + row["collided_frames"]
        assert row["role_switches"] == 0
        assert row["runtime_endpoint_bytes"] <= row["total_endpoint_bytes_including_setup"]


def test_parent_calibration_poison_is_rejected() -> None:
    traces = _traces()
    parent = deepcopy(_parent(traces))
    parent["calibrations"]["philadelphia_2021"]["change_calibration_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="no longer reproduces"):
        evaluate_task_conflict_slots(traces, load_task_conflict_slots_config(), parent)


def test_parent_evaluation_drift_is_rejected() -> None:
    traces = _traces()
    parent = deepcopy(_parent(traces))
    parent["comparisons_to_parent_control"]["philadelphia_selection_2022"][
        "threshold_unique_wn"
    ]["reference_onset_average_precision"] += 0.01
    with pytest.raises(ValueError, match="parent control no longer reproduces"):
        evaluate_task_conflict_slots(traces, load_task_conflict_slots_config(), parent)


@pytest.mark.parametrize(
    ("event", "complete", "expected", "censored"),
    [
        ((False, True, True, False), (True, True, True, True), ((1, 3),), 0),
        ((False, True, False, True, False), (True, True, False, True, True), (), 1),
        ((False, True, True), (True, True, True), (), 1),
        (
            (False, True, False, False, True, False),
            (True, True, True, True, True, True),
            ((1, 2), (4, 5)),
            0,
        ),
    ],
)
def test_episode_metrics_require_observed_onset_and_completion(
    event, complete, expected, censored,
) -> None:
    result, observed_censored = complete_observed_event_episodes(
        np.asarray(event, dtype=np.bool_), np.asarray(complete, dtype=np.bool_)
    )
    assert result == expected
    assert observed_censored == censored


def test_gateway_close_tx_does_not_depend_on_future_high_bit() -> None:
    hours, nodes = 6, 3
    timestamps = tuple(
        datetime(2023, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    severity = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (2.0, 2.0, 0.0),
            (0.0, 0.0, 0.0),
            (2.0, 2.0, 2.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        dtype=np.float64,
    )
    valid = np.ones((hours, nodes), dtype=np.bool_)
    event = np.sum(severity >= 1.0, axis=1) >= 2
    extent = np.sum(severity >= 1.0, axis=1)
    field_valid = np.ones(hours, dtype=np.bool_)
    values = np.zeros((hours, nodes), dtype=np.float64)
    qualifiers = np.full((hours, nodes), "", dtype="<U1")
    coordinates = np.column_stack((np.arange(nodes), np.zeros(nodes)))
    for array in (
        severity, valid, field_valid, event, extent, values, qualifiers, coordinates
    ):
        array.setflags(write=False)
    trace = EPAAQSFieldTrace(
        "philadelphia", 2023, timestamps, ("a", "b", "c"), coordinates,
        values, valid, qualifiers, {"held_values_opened": False},
    )
    label = LabelData(severity, valid, field_valid, event, extent)
    row, _ = replay_row(
        "fixture", "test", "fit_task_conflict", trace, label,
        np.asarray((0, 1, 2), dtype=np.int64), "a" * 64,
        load_task_conflict_slots_config(),
    )
    assert row["early_close_rounds"] == 2
    assert row["gateway_close_tx_bytes"] == 20
    assert row["suppressed_high_nodes"] == 1
    assert row["sensor_close_rx_bytes"] == 10


def test_runner_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    output = Path("outputs/p1r_epa_aqs/epa_aqs_pm25_task_conflict_slots_v1.json")
    before = hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None
    absent = tmp_path / "absent-data-root"
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_task_conflict_slots.py",
         "--data-root", str(absent)],
        check=True, capture_output=True, text=True,
    )
    status = json.loads(completed.stdout)
    assert status["actual"] is False and status["ready"] is True
    assert status["opens_source"] is False
    assert status["opens_parent_result"] is False
    assert status["opens_held_2024"] is False
    assert status["writes_output"] is False
    assert status["mechanisms"] == 4 and status["expected_rows"] == 16
    assert status["projected_upper_seconds"] < status["maximum_pilot_seconds"]
    assert not absent.exists()
    assert (hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None) == before
