"""Frozen EPA threshold-priority access matrix and task/work attribution."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT, EPAAQSFieldTrace, load_boundary, load_development_fields,
)
from autorole.data.epa_aqs_pm25_event_profile import (
    DEVELOPMENT_BOUNDARY,
    LabelData,
    average_precision,
    change_label,
    fit_change_calibration,
    load_event_profile_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS
from autorole.data.epa_aqs_pm25_priority_access import (
    MECHANISMS, PriorityAccessTrace, run_threshold_priority_access,
)
from autorole.data.epa_aqs_pm25_sentinel_factorial import load_sentinel_factorial_config
from autorole.data.epa_aqs_pm25_sentinel_model import (
    SentinelDetection, build_sentinel_action, detect_sentinel_events,
    fit_detector_calibration, full_onset_risk,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_threshold_priority_access.yaml"
PARENT_RESULT = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_sentinel_role_factorial_v1.json"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_priority_access_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA priority-access config differs from canonical")
    source = _mapping(config.get("source"), "source")
    task = _mapping(config.get("task"), "task")
    matrix = _mapping(config.get("matrix"), "matrix")
    access = _mapping(config.get("access"), "access")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    fields = source.get("fields")
    seeds = tuple(matrix.get("semantic_seeds", ()))
    if not isinstance(fields, list):
        raise ValueError("EPA priority-access fields are missing")
    unique = _mapping(access.get("threshold_unique_wn"), "unique access")
    sift = _mapping(access.get("threshold_sift32_one_shot"), "Sift access")
    hashed = _mapping(access.get("threshold_hash_w8_one_shot"), "hash access")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_threshold_priority_access"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_threshold_priority_access_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_threshold_priority_access_v1.json"
        or source.get("development_boundary") != str(DEVELOPMENT_BOUNDARY.relative_to(ROOT))
        or source.get("development_boundary_sha256") != sha256_path(DEVELOPMENT_BOUNDARY)
        or source.get("parent_result") != str(PARENT_RESULT.relative_to(ROOT))
        or len(str(source.get("parent_result_sha256", ""))) != 64
        or source.get("held_year") != 2024
        or source.get("held_values_opened") is not False
        or tuple(_mapping(row, "field").get("id") for row in fields) != FIELD_IDS
        or tuple(_mapping(row, "field").get("role") for row in fields)
        != ("mechanism_selection", "temporal_replication",
            "cross_geometry_replication", "cross_geometry_replication")
        or task.get("label") != "fit_ar95_spatial_change"
        or float(task.get("semantic_crossing_threshold", 0)) != 1.0
        or task.get("field_event") != "at_least_two_local_threshold_crossings"
        or int(task.get("maximum_useful_reports", 0)) != 2
        or task.get("all_nodes_sense_and_compute_local_priority") is not True
        or int(task.get("score_and_value_payload_bytes", 0)) != 4
        or task.get("actor_never_sees_peer_priority_or_event_label") is not True
        or tuple(matrix.get("mechanisms", ())) != MECHANISMS
        or len(seeds) != 8 or len(set(seeds)) != 8
        or any(not isinstance(seed, int) or seed < 1 for seed in seeds)
        or int(matrix.get("expected_rows", 0)) != len(FIELD_IDS) * len(MECHANISMS) * len(seeds)
        or matrix.get("parent_control")
        != "receiver_uncertainty_age_pair__fit_logistic_order_statistics"
        or matrix.get("parent_ideal_ceiling")
        != "ideal_current_local_top2__direct_min_confirmation"
        or access.get("public_hourly_round_start") is not True
        or int(access.get("frame_overhead_bytes", 0)) != 9
        or unique.get("slots") != "node_count"
        or int(sift.get("slots", 0)) != 32 or float(sift.get("alpha", 0)) != 0.8
        or int(hashed.get("slots", 0)) != 8
        or access.get("early_close_after_two_singleton_deliveries") is not True
        or access.get("no_link_loss_capture_retry_queue_or_hidden_terminal_model") is not True
        or int(statistics.get("paired_seed_month_bootstrap_samples", 0)) < 1000
        or int(statistics.get("bootstrap_seed", 0)) != 2026090721
        or int(statistics.get("minimum_onsets_per_month", 0)) < 1
        or tuple(statistics.get("onset_detection_hours", ())) != (0, 3, 6)
        or decision.get("require_unique_onset_and_state_ap_exactly_one") is not True
        or float(decision.get("minimum_randomized_fraction_of_parent_ideal_gap_recovered", 0)) != 0.90
        or int(decision.get("minimum_randomized_seeds_meeting_gap", 0)) != 6
        or float(decision.get("minimum_positive_month_fraction", 0)) != 2 / 3
        or decision.get("require_seed_month_bootstrap_lower_above_zero") is not True
        or decision.get("require_all_field_replications") is not True
        or decision.get("require_same_all_node_sensing_and_compute") is not True
        or decision.get("randomized_candidate_must_reduce_sensor_listener_minislots_vs_unique") is not True
        or boundaries.get("task_and_abstract_contention_only") is not True
        or boundaries.get("one_shot_Sift_variant_is_not_full_published_Sift") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA priority-access boundary changed")
    return dict(config)


def load_parent_result(config: Mapping[str, object]) -> dict[str, object]:
    source = _mapping(config["source"], "source")
    if sha256_path(PARENT_RESULT) != source["parent_result_sha256"]:
        raise ValueError("EPA priority-access parent identity changed")
    parent = _mapping(json.loads(PARENT_RESULT.read_text(encoding="utf-8")), "parent")
    checks = _mapping(parent.get("checks"), "parent checks")
    if (
        parent.get("schema") != "autorole.epa_aqs_pm25_sentinel_role_factorial_result"
        or parent.get("decision")
        != "EPA_AQS_FAST_LOCAL_CONTENTION_CEILING_ONLY__REJECT_SLOW_ROLE_AND_TEST_PAID_ACCESS"
        or _mapping(parent.get("strongest_control_identity"), "control identity")
        != {"selector": "receiver_uncertainty_age_pair", "detector": "fit_logistic_order_statistics"}
        or _mapping(parent.get("selected_fast_coordination_identity"), "ideal identity")
        != {"selector": "ideal_current_local_top2", "detector": "direct_min_confirmation"}
        or checks.get("fast_coordination_ceiling_passes") is not True
        or checks.get("held_2024_values_opened") is not False
    ):
        raise ValueError("EPA priority-access parent decision changed")
    return dict(parent)


def _score_vector(length: int, indices: Sequence[int], scores: np.ndarray) -> np.ndarray:
    result = np.full(length, np.nan)
    result[list(indices)] = scores
    return result


def _runs(event: np.ndarray, valid: np.ndarray) -> tuple[tuple[int, int], ...]:
    rows, start = [], None
    for index, (active, usable) in enumerate(zip(event, valid)):
        if active and usable and start is None:
            start = index
        if start is not None and (not active or not usable or index == len(event) - 1):
            stop = index if not active or not usable else index + 1
            rows.append((start, stop))
            start = None
    return tuple(rows)


def _row(
    field: str,
    role: str,
    trace: EPAAQSFieldTrace,
    label: LabelData,
    access: PriorityAccessTrace,
    detection_hours: Sequence[int],
) -> dict[str, object]:
    score = _score_vector(len(trace.timestamps_gmt), access.decision_indices, access.detection_scores)
    state_valid = label.node_valid.all(axis=1) & np.isfinite(score)
    risk, onset = full_onset_risk(label)
    onset_valid = risk & np.isfinite(score)
    triggered = score >= 1.0
    episodes = _runs(label.field_event, state_valid)
    delays = []
    for start, stop in episodes:
        seen = np.flatnonzero(triggered[start:stop])
        delays.append(None if not len(seen) else int(seen[0]))
    state_triggered = triggered & state_valid
    onset_triggered = triggered & onset_valid
    state_positive = label.field_event & state_valid
    onset_positive = onset & onset_valid
    work = access.work
    return {
        "field": field,
        "role": role,
        "mechanism": access.mechanism,
        "semantic_seed": access.semantic_seed,
        "trace_sha256": access.trace_sha256,
        "change_calibration_sha256": access.change_calibration_sha256,
        "decision_hours": len(access.decision_indices),
        "event_positive_hours": int(state_positive.sum()),
        "onsets": int(onset_positive.sum()),
        "event_state_average_precision": average_precision(label.field_event, score, state_valid),
        "onset_average_precision": average_precision(onset, score, onset_valid),
        "event_precision_at_semantic_threshold": float(
            np.sum(state_triggered & label.field_event) / max(int(state_triggered.sum()), 1)
        ),
        "event_recall_at_semantic_threshold": float(
            np.sum(state_triggered & label.field_event) / int(state_positive.sum())
        ),
        "event_false_alarm_rate_at_semantic_threshold": float(
            np.sum(state_triggered & ~label.field_event) / int(np.sum(state_valid & ~label.field_event))
        ),
        "onset_precision_at_semantic_threshold": float(
            np.sum(onset_triggered & onset) / max(int(onset_triggered.sum()), 1)
        ),
        "onset_recall_at_semantic_threshold": float(
            np.sum(onset_triggered & onset) / int(onset_positive.sum())
        ),
        "onset_false_alarm_rate_at_semantic_threshold": float(
            np.sum(onset_triggered & ~onset) / int(np.sum(onset_valid & ~onset))
        ),
        "independent_complete_field_episodes": len(episodes),
        "episodes_detected_at_hours": {
            str(hour): sum(delay is not None and delay <= hour for delay in delays)
            for hour in detection_hours
        },
        "episodes_never_detected": sum(delay is None for delay in delays),
        "high_node_rounds": int(access.high_node_counts.sum()),
        "attempted_frames": work.attempted_frames,
        "delivered_frames": work.delivered_frames,
        "collided_frames": work.collided_frames,
        "collision_slots": int(access.collision_slot_counts.sum()),
        "access_underfilled_event_steps": work.access_underfilled_steps,
        "suppressed_high_nodes": work.suppressed_high_nodes,
        "elapsed_minislots": work.elapsed_minislots,
        "sensor_listener_minislots": work.sensor_listener_minislots,
        "gateway_listener_minislots": work.gateway_listener_minislots,
        "sensor_data_tx_bytes": work.sensor_data_tx_bytes,
        "gateway_data_rx_bytes": work.gateway_data_rx_bytes,
        "peer_data_rx_bytes": work.peer_data_rx_bytes,
        "gateway_close_tx_bytes": work.gateway_close_tx_bytes,
        "sensor_close_rx_bytes": work.sensor_close_rx_bytes,
        "total_endpoint_bytes": work.total_endpoint_bytes,
        "maximum_sensor_tx_bytes": work.maximum_sensor_tx_bytes,
        "maximum_sensor_rx_bytes": work.maximum_sensor_rx_bytes,
        "maximum_sensor_listener_minislots": work.maximum_sensor_listener_minislots,
        "per_node_attempted_frames": list(work.per_node_attempted_frames),
        "per_node_delivered_frames": list(work.per_node_delivered_frames),
        "per_node_listener_minislots": list(work.per_node_listener_minislots),
        "all_node_sensing_ops": access.all_node_sensing_ops,
        "all_node_priority_compute_ops": access.all_node_priority_compute_ops,
        "task_admission_eligible": access.admission_eligible,
    }


def _monthly_ap(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    score: np.ndarray,
    minimum_onsets: int,
) -> dict[str, float]:
    risk, onset = full_onset_risk(label)
    keys = tuple((stamp.year, stamp.month) for stamp in trace.timestamps_gmt)
    result = {}
    for key in sorted(set(keys)):
        month = np.asarray([value == key for value in keys])
        valid = risk & month & np.isfinite(score)
        if int(np.sum(onset & valid)) < minimum_onsets or int(np.sum(~onset & valid)) < 1:
            continue
        result[f"{key[0]:04d}-{key[1]:02d}"] = average_precision(onset, score, valid)
    if len(result) < 3:
        raise ValueError("EPA priority-access comparison has too few months")
    return result


def _seed(base: int, mechanism: str, field: str) -> int:
    return base + int.from_bytes(hashlib.sha256(f"{mechanism}/{field}".encode()).digest()[:4], "big")


def _two_way_interval(matrix: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError("EPA priority-access bootstrap matrix is too small")
    rng = np.random.default_rng(seed)
    values = np.empty(samples)
    for index in range(samples):
        rows = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
        columns = rng.integers(0, matrix.shape[1], size=matrix.shape[1])
        values[index] = matrix[np.ix_(rows, columns)].mean()
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _find_parent_row(
    parent: Mapping[str, object], field: str, identity: Mapping[str, object],
) -> Mapping[str, object]:
    matches = [
        _mapping(row, "parent row") for row in parent["rows"]  # type: ignore[index]
        if row["field"] == field and row["selector"] == identity["selector"]
        and row["detector"] == identity["detector"]
    ]
    if len(matches) != 1:
        raise ValueError("EPA priority-access parent row is not unique")
    return matches[0]


def _comparison(
    field: str,
    trace: EPAAQSFieldTrace,
    label: LabelData,
    candidate_traces: Sequence[PriorityAccessTrace],
    candidate_rows: Sequence[Mapping[str, object]],
    reference: SentinelDetection,
    ideal: SentinelDetection,
    parent_reference: Mapping[str, object],
    *,
    minimum_onsets: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    minimum_gap: float,
) -> dict[str, object]:
    reference_score = _score_vector(
        len(trace.timestamps_gmt), reference.action.decision_indices, reference.scores
    )
    ideal_score = _score_vector(
        len(trace.timestamps_gmt), ideal.action.decision_indices, ideal.scores
    )
    if any(row.decision_indices != reference.action.decision_indices for row in candidate_traces):
        raise ValueError("EPA priority-access comparison environments differ")
    risk, onset = full_onset_risk(label)
    reference_ap = average_precision(onset, reference_score, risk & np.isfinite(reference_score))
    ideal_ap = average_precision(onset, ideal_score, risk & np.isfinite(ideal_score))
    if not math.isclose(reference_ap, float(parent_reference["onset_average_precision"]), abs_tol=1e-12):
        raise ValueError("EPA priority-access parent reference no longer reproduces")
    if not math.isclose(ideal_ap, 1.0, abs_tol=1e-12) or ideal_ap <= reference_ap:
        raise ValueError("EPA priority-access ideal ceiling no longer reproduces")
    reference_month = _monthly_ap(trace, label, reference_score, minimum_onsets)
    candidate_months = [
        _monthly_ap(
            trace, label,
            _score_vector(len(trace.timestamps_gmt), row.decision_indices, row.detection_scores),
            minimum_onsets,
        )
        for row in candidate_traces
    ]
    if any(tuple(row) != tuple(reference_month) for row in candidate_months):
        raise ValueError("EPA priority-access monthly comparisons are not paired")
    months = tuple(reference_month)
    differences = np.asarray([
        [row[month] - reference_month[month] for month in months]
        for row in candidate_months
    ])
    candidate_ap = np.asarray([float(row["onset_average_precision"]) for row in candidate_rows])
    gap = (candidate_ap - reference_ap) / (ideal_ap - reference_ap)
    interval = _two_way_interval(differences, bootstrap_samples, bootstrap_seed)
    return {
        "mechanism": candidate_traces[0].mechanism,
        "reference": "receiver_uncertainty_age_pair__fit_logistic_order_statistics",
        "ideal": "ideal_current_local_top2__direct_min_confirmation",
        "seeds": [row.semantic_seed for row in candidate_traces],
        "candidate_mean_onset_average_precision": float(candidate_ap.mean()),
        "candidate_min_onset_average_precision": float(candidate_ap.min()),
        "reference_onset_average_precision": reference_ap,
        "ideal_onset_average_precision": ideal_ap,
        "mean_fraction_of_parent_ideal_gap_recovered": float(gap.mean()),
        "minimum_fraction_of_parent_ideal_gap_recovered": float(gap.min()),
        "seeds_meeting_gap": int(np.sum(gap >= minimum_gap)),
        "paired_seed_month_mean_ap_difference_bootstrap_95": list(interval),
        "positive_seed_month_cells": int(np.sum(differences > 0)),
        "seed_month_cells": int(differences.size),
        "positive_seed_month_fraction": float(np.mean(differences > 0)),
        "positive_month_fraction_after_seed_average": float(np.mean(differences.mean(axis=0) > 0)),
        "paired_month_mean_differences": {
            month: float(differences[:, index].mean()) for index, month in enumerate(months)
        },
        "mean_event_state_average_precision": float(np.mean([
            float(row["event_state_average_precision"]) for row in candidate_rows
        ])),
        "mean_access_underfilled_event_steps": float(np.mean([
            int(row["access_underfilled_event_steps"]) for row in candidate_rows
        ])),
        "mean_sensor_listener_minislots": float(np.mean([
            int(row["sensor_listener_minislots"]) for row in candidate_rows
        ])),
        "mean_gateway_listener_minislots": float(np.mean([
            int(row["gateway_listener_minislots"]) for row in candidate_rows
        ])),
        "mean_total_endpoint_bytes": float(np.mean([
            int(row["total_endpoint_bytes"]) for row in candidate_rows
        ])),
        "same_all_node_sensing_and_compute": len({
            (int(row["all_node_sensing_ops"]), int(row["all_node_priority_compute_ops"]))
            for row in candidate_rows
        }) == 1,
    }


def evaluate_priority_access(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    source = _mapping(config["source"], "source")
    matrix = _mapping(config["matrix"], "matrix")
    task = _mapping(config["task"], "task")
    access_config = _mapping(config["access"], "access")
    sift_config = _mapping(access_config["threshold_sift32_one_shot"], "Sift access")
    statistics = _mapping(config["statistics"], "statistics")
    decision_config = _mapping(config["decision"], "decision")
    event_config = load_event_profile_config()
    change_config = _mapping(_mapping(event_config["labels"], "labels")[
        "fit_ar95_spatial_change"
    ], "change label")
    sentinel_config = load_sentinel_factorial_config()
    detector_config = _mapping(sentinel_config["detector"], "detector")
    control_identity = _mapping(parent["strongest_control_identity"], "control identity")
    ideal_identity = _mapping(parent["selected_fast_coordination_identity"], "ideal identity")
    rows, access_traces, labels, references, calibration_output, cache = [], {}, {}, {}, {}, {}
    for raw in source["fields"]:  # type: ignore[index]
        field_row = _mapping(raw, "field")
        field, role = str(field_row["id"]), str(field_row["role"])
        fit_key = str(field_row["fit_deployment"]), int(field_row["fit_year"])
        evaluation_key = str(field_row["evaluation_deployment"]), int(field_row["evaluation_year"])
        if fit_key not in cache:
            fit = traces[fit_key]
            calibration = fit_change_calibration(
                fit, ridge=float(change_config["ridge"]),
                quantile=float(change_config["absolute_residual_fit_quantile"]),
            )
            fit_label = change_label(
                fit, calibration, minimum_nodes=int(change_config["minimum_changing_nodes"])
            )
            detector = fit_detector_calibration(
                fit, fit_label, calibration,
                severity_clip=float(detector_config["severity_clip"]),
                logistic_ridge=float(detector_config["logistic_ridge"]),
                logistic_iterations=int(detector_config["logistic_newton_iterations"]),
                extent_ridge=float(detector_config["extent_ridge"]),
                negative_quantile=float(detector_config["negative_score_quantile_for_alert"]),
            )
            cache[fit_key] = fit, fit_label, calibration, detector
            calibration_output[f"{fit_key[0]}_{fit_key[1]}"] = {
                "change_calibration_sha256": calibration.sha256,
                "detector_calibration_sha256": detector.sha256,
            }
        fit, fit_label, calibration, detector = cache[fit_key]
        parent_calibrations = _mapping(parent["calibrations"], "parent calibrations")
        expected = _mapping(parent_calibrations[f"{fit_key[0]}_{fit_key[1]}"], "parent calibration")
        if calibration.sha256 != expected["change_calibration_sha256"] or detector.sha256 != expected["detector_calibration_sha256"]:
            raise ValueError("EPA priority-access calibration no longer reproduces parent")
        evaluation = traces[evaluation_key]
        label = change_label(
            evaluation, calibration, minimum_nodes=int(change_config["minimum_changing_nodes"])
        )
        labels[field] = evaluation, label
        control_action = build_sentinel_action(
            fit, fit_label, evaluation, label, calibration, str(control_identity["selector"])
        )
        ideal_action = build_sentinel_action(
            fit, fit_label, evaluation, label, calibration, str(ideal_identity["selector"])
        )
        references[field] = (
            detect_sentinel_events(label, control_action, detector, str(control_identity["detector"])),
            detect_sentinel_events(label, ideal_action, detector, str(ideal_identity["detector"])),
        )
        for mechanism in MECHANISMS:
            for semantic_seed in matrix["semantic_seeds"]:  # type: ignore[index]
                access = run_threshold_priority_access(
                    field, evaluation, label, calibration, mechanism, int(semantic_seed),
                    threshold=float(task["semantic_crossing_threshold"]),
                    maximum_reports=int(task["maximum_useful_reports"]),
                    payload_bytes=int(task["score_and_value_payload_bytes"]),
                    frame_overhead_bytes=int(access_config["frame_overhead_bytes"]),
                    sift_alpha=float(sift_config["alpha"]),
                )
                key = field, mechanism, int(semantic_seed)
                access_traces[key] = access
                rows.append(_row(
                    field, role, evaluation, label, access,
                    tuple(int(value) for value in statistics["onset_detection_hours"]),
                ))
    row_lookup = {
        (str(row["field"]), str(row["mechanism"]), int(row["semantic_seed"])): row
        for row in rows
    }
    comparisons = {}
    for field in FIELD_IDS:
        trace, label = labels[field]
        control, ideal = references[field]
        parent_reference = _find_parent_row(parent, field, control_identity)
        comparisons[field] = {}
        for mechanism in MECHANISMS:
            keys = [(field, mechanism, int(seed)) for seed in matrix["semantic_seeds"]]  # type: ignore[index]
            comparisons[field][mechanism] = _comparison(
                field, trace, label, [access_traces[key] for key in keys],
                [row_lookup[key] for key in keys], control, ideal, parent_reference,
                minimum_onsets=int(statistics["minimum_onsets_per_month"]),
                bootstrap_samples=int(statistics["paired_seed_month_bootstrap_samples"]),
                bootstrap_seed=_seed(int(statistics["bootstrap_seed"]), mechanism, field),
                minimum_gap=float(decision_config[
                    "minimum_randomized_fraction_of_parent_ideal_gap_recovered"
                ]),
            )
        unique_listener = float(comparisons[field][MECHANISMS[0]]["mean_sensor_listener_minislots"])
        for mechanism in MECHANISMS[1:]:
            comparisons[field][mechanism]["sensor_listener_ratio_vs_unique"] = float(
                comparisons[field][mechanism]["mean_sensor_listener_minislots"]
            ) / unique_listener
    unique_pass = all(
        math.isclose(float(row["onset_average_precision"]), 1.0, abs_tol=1e-12)
        and math.isclose(float(row["event_state_average_precision"]), 1.0, abs_tol=1e-12)
        and float(row["event_recall_at_semantic_threshold"]) == 1.0
        and int(row["collided_frames"]) == 0
        and int(row["access_underfilled_event_steps"]) == 0
        for row in rows if row["mechanism"] == MECHANISMS[0]
    )
    randomized_pass = {}
    for mechanism in MECHANISMS[1:]:
        randomized_pass[mechanism] = all(
            float(comparisons[field][mechanism]["mean_fraction_of_parent_ideal_gap_recovered"])
            >= float(decision_config["minimum_randomized_fraction_of_parent_ideal_gap_recovered"])
            and int(comparisons[field][mechanism]["seeds_meeting_gap"])
            >= int(decision_config["minimum_randomized_seeds_meeting_gap"])
            and float(comparisons[field][mechanism]["positive_seed_month_fraction"])
            >= float(decision_config["minimum_positive_month_fraction"])
            and float(comparisons[field][mechanism][
                "paired_seed_month_mean_ap_difference_bootstrap_95"
            ][0]) > 0
            and comparisons[field][mechanism]["same_all_node_sensing_and_compute"] is True
            and float(comparisons[field][mechanism]["sensor_listener_ratio_vs_unique"]) < 1.0
            for field in FIELD_IDS
        )
    passing = [mechanism for mechanism in MECHANISMS[1:] if randomized_pass[mechanism]]
    selected = min(
        passing,
        key=lambda mechanism: (
            sum(float(comparisons[field][mechanism]["mean_sensor_listener_minislots"])
                for field in FIELD_IDS),
            sum(float(comparisons[field][mechanism]["mean_total_endpoint_bytes"])
                for field in FIELD_IDS),
            mechanism,
        ),
    ) if passing else MECHANISMS[0] if unique_pass else None
    status = (
        "EPA_AQS_RANDOMIZED_THRESHOLD_ACCESS_PASSES__TRANSFER_TO_PHYSICAL_SOURCE"
        if passing else
        "EPA_AQS_UNIQUE_THRESHOLD_ACCESS_ONLY__TRANSFER_SEMANTIC_MECHANISM_TO_PHYSICAL_SOURCE"
        if unique_pass else
        "EPA_AQS_THRESHOLD_ACCESS_FAIL__CLOSE_ROUTE_AND_PIVOT"
    )
    expected_rows = len(FIELD_IDS) * len(MECHANISMS) * len(tuple(matrix["semantic_seeds"]))  # type: ignore[arg-type]
    return {
        "schema": "autorole.epa_aqs_pm25_threshold_priority_access_result",
        "schema_version": 1,
        "id": config["id"],
        "decision": status,
        "selected_mechanism": selected,
        "parent_control_identity": dict(control_identity),
        "parent_ideal_identity": dict(ideal_identity),
        "calibrations": calibration_output,
        "rows": rows,
        "comparisons_to_parent_control": comparisons,
        "checks": {
            "rows": len(rows),
            "expected_rows": expected_rows,
            "unique_threshold_access_exact": unique_pass,
            "randomized_mechanism_passes": randomized_pass,
            "same_candidate_sensing_and_compute": len({
                (row["field"], row["all_node_sensing_ops"], row["all_node_priority_compute_ops"])
                for row in rows
            }) == len(FIELD_IDS),
            "all_arms_task_admission_ineligible": all(
                row["task_admission_eligible"] is False for row in rows
            ),
            "parent_control_and_ideal_reproduced": True,
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_priority_access_experiment(
    *, config_path: str | Path = DEFAULT_CONFIG, data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_priority_access_config(config_path)
    parent = load_parent_result(config)
    traces = load_development_fields(
        load_boundary(DEVELOPMENT_BOUNDARY), root=data_root, years=(2021, 2022, 2023)
    )
    result = evaluate_priority_access(traces, config, parent)
    result["config_sha256"] = sha256_path(config_path)
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    result["parent_artifact_sha256"] = _mapping(config["source"], "source")[
        "parent_result_sha256"
    ]
    return result


__all__ = [
    "DEFAULT_CONFIG", "PARENT_RESULT", "evaluate_priority_access",
    "load_parent_result", "load_priority_access_config", "run_priority_access_experiment",
]
