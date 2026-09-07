"""Development-only EPA AQS sentinel-role and fast-contention factorial."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    EPAAQSFieldTrace,
    load_boundary,
    load_development_fields,
)
from autorole.data.epa_aqs_pm25_event_profile import (
    DEVELOPMENT_BOUNDARY,
    average_precision,
    change_label,
    fit_change_calibration,
    load_event_profile_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS
from autorole.data.epa_aqs_pm25_sentinel_model import (
    CONTROLS,
    DETECTORS,
    FAST_COORDINATION_CEILING,
    SELECTORS,
    SLOW_ROLE_CANDIDATES,
    SentinelActionTrace,
    SentinelDetection,
    build_sentinel_action,
    detect_sentinel_events,
    fit_detector_calibration,
    full_onset_risk,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_sentinel_role_factorial.yaml"
PARENT_PROFILE = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_pollution_event_profile_v1.json"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_sentinel_factorial_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA sentinel factorial config differs from canonical")
    source = _mapping(config.get("source"), "source")
    task = _mapping(config.get("task"), "task")
    matrix = _mapping(config.get("matrix"), "matrix")
    detector = _mapping(config.get("detector"), "detector")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    fields = source.get("fields")
    if not isinstance(fields, list):
        raise ValueError("EPA sentinel factorial fields are missing")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_sentinel_role_factorial"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_sentinel_role_factorial_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_sentinel_role_factorial_v1.json"
        or source.get("development_boundary") != str(DEVELOPMENT_BOUNDARY.relative_to(ROOT))
        or source.get("development_boundary_sha256") != sha256_path(DEVELOPMENT_BOUNDARY)
        or source.get("parent_profile") != str(PARENT_PROFILE.relative_to(ROOT))
        or len(str(source.get("parent_profile_sha256", ""))) != 64
        or source.get("held_year") != 2024
        or source.get("held_values_opened") is not False
        or tuple(_mapping(row, "field").get("id") for row in fields) != FIELD_IDS
        or tuple(_mapping(row, "field").get("role") for row in fields)
        != ("mechanism_selection", "temporal_replication",
            "cross_geometry_replication", "cross_geometry_replication")
        or task.get("label") != "fit_ar95_spatial_change"
        or task.get("fit_label_config_reused_exactly") is not True
        or task.get("score_hours_require_all_nodes_current_and_previous_available") is not True
        or task.get("all_nodes_sense_current_value_in_every_arm") is not True
        or task.get("pre_current_roles_score_only_the_two_selected_reporters") is not True
        or task.get("current_top2_scores_all_nodes_and_accounts_for_that_compute") is not True
        or task.get("every_score_uses_the_same_fit_only_local_AR95_model") is not True
        or task.get("exactly_two_current_score_value_reports") is not True
        or task.get("event_label_and_unreported_values_evaluator_only") is not True
        or task.get("report_transport") != "ideal_no_loss_no_latency_task_factorization"
        or tuple(matrix.get("selectors", ())) != SELECTORS
        or tuple(matrix.get("controls", ())) != CONTROLS
        or tuple(matrix.get("slow_role_candidates", ())) != SLOW_ROLE_CANDIDATES
        or matrix.get("fast_coordination_ceiling") != FAST_COORDINATION_CEILING
        or tuple(matrix.get("detectors", ())) != DETECTORS
        or matrix.get("action_trace_built_once_then_replayed_across_detectors") is not True
        or int(matrix.get("expected_rows", 0)) != len(FIELD_IDS) * len(SELECTORS) * len(DETECTORS)
        or detector.get("fit_all_pairs_not_selector_specific") is not True
        or tuple(detector.get("order_statistic_features", ()))
        != ("intercept", "log1p_max", "log1p_min", "log1p_max_times_log1p_min")
        or int(detector.get("logistic_newton_iterations", 0)) < 5
        or float(detector.get("severity_clip", 0)) != 8.0
        or float(detector.get("logistic_ridge", 0)) != 0.01
        or float(detector.get("extent_ridge", 0)) != 0.01
        or float(detector.get("negative_score_quantile_for_alert", 0)) != 0.95
        or int(statistics.get("paired_month_bootstrap_samples", 0)) < 1000
        or int(statistics.get("bootstrap_seed", 0)) != 2026090701
        or int(statistics.get("minimum_onsets_per_month", 0)) < 1
        or tuple(statistics.get("onset_detection_hours", ())) != (0, 3, 6)
        or decision.get("selection_field") != FIELD_IDS[0]
        or float(decision.get("minimum_slow_role_relative_onset_ap_gain", 0)) != 0.10
        or float(decision.get("minimum_fast_ceiling_relative_onset_ap_gain", 0)) != 0.15
        or decision.get("require_positive_gain_in_all_replication_fields") is not True
        or decision.get("require_paired_month_bootstrap_lower_above_zero") is not True
        or decision.get("require_exact_sensing_and_report_parity") is not True
        or boundaries.get("ideal_current_top2_uses_only_each_nodes_own_current_score_but_unpaid_global_arbitration") is not True
        or boundaries.get("all_node_sensing_means_no_sensing_or_energy_savings_claim") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA sentinel factorial boundary changed")
    return dict(config)


def load_parent_profile(config: Mapping[str, object]) -> dict[str, object]:
    source = _mapping(config["source"], "source")
    if sha256_path(PARENT_PROFILE) != source["parent_profile_sha256"]:
        raise ValueError("EPA sentinel parent profile identity changed")
    result = _mapping(json.loads(PARENT_PROFILE.read_text(encoding="utf-8")), "parent")
    checks = _mapping(result.get("checks"), "parent checks")
    if (
        result.get("schema") != "autorole.epa_aqs_pm25_pollution_event_profile_result"
        or result.get("selected_task_label") != "fit_ar95_spatial_change"
        or result.get("decision")
        != "EPA_AQS_EVENT_TASK_PROFILE_READY__BUILD_PARALLEL_SENTINEL_MATRIX"
        or checks.get("held_2024_values_opened") is not False
    ):
        raise ValueError("EPA sentinel parent profile decision changed")
    return dict(result)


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


def _score_vector(length: int, detection: SentinelDetection) -> np.ndarray:
    score = np.full(length, np.nan)
    score[list(detection.action.decision_indices)] = detection.scores
    return score


def _row(
    field: str,
    role: str,
    trace: EPAAQSFieldTrace,
    label,
    detection: SentinelDetection,
    detection_hours: Sequence[int],
) -> dict[str, object]:
    action = detection.action
    score = _score_vector(len(trace.timestamps_gmt), detection)
    extent = np.full(len(score), np.nan)
    extent[list(action.decision_indices)] = detection.extent_predictions
    state_valid = label.node_valid.all(axis=1) & np.isfinite(score)
    risk, onset = full_onset_risk(label)
    onset_valid = risk & np.isfinite(score)
    trigger = np.isfinite(score) & (score > detection.threshold)
    negative = onset_valid & ~onset
    true_positive = int(np.sum(trigger & onset))
    triggered = int(np.sum(trigger & onset_valid))
    episodes = _runs(label.field_event, state_valid)
    delays = []
    for start, stop in episodes:
        seen = np.flatnonzero(trigger[start:stop])
        delays.append(None if not len(seen) else int(seen[0]))
    extent_error = (extent - label.extent) ** 2
    event_valid = state_valid & label.field_event
    return {
        "field": field,
        "role": role,
        "selector": action.selector,
        "detector": detection.detector,
        "action_sha256": action.action_sha256,
        "change_calibration_sha256": action.change_calibration_sha256,
        "detector_calibration_sha256": detection.detector_calibration_sha256,
        "decision_hours": len(action.decision_indices),
        "event_state_hours": int(state_valid.sum()),
        "event_positive_hours": int(np.sum(state_valid & label.field_event)),
        "onset_risk_hours": int(onset_valid.sum()),
        "onsets": int(np.sum(onset & onset_valid)),
        "event_state_average_precision": average_precision(
            label.field_event, score, state_valid
        ),
        "onset_average_precision": average_precision(onset, score, onset_valid),
        "fit_negative_p95_threshold": detection.threshold,
        "precision_at_fit_threshold": true_positive / max(triggered, 1),
        "recall_at_fit_threshold": true_positive / int(np.sum(onset & onset_valid)),
        "false_alarm_rate_at_fit_threshold": float(
            np.sum(trigger & negative) / int(negative.sum())
        ),
        "independent_complete_field_episodes": len(episodes),
        "episodes_detected_at_hours": {
            str(hour): sum(delay is not None and delay <= hour for delay in delays)
            for hour in detection_hours
        },
        "episodes_never_detected": sum(delay is None for delay in delays),
        "extent_rmse_all_complete_hours": float(math.sqrt(np.mean(extent_error[state_valid]))),
        "extent_rmse_event_hours": float(math.sqrt(np.mean(extent_error[event_valid]))),
        "reports": action.reports,
        "all_node_sensing_ops": action.all_node_sensing_ops,
        "local_score_compute_ops": action.local_score_compute_ops,
        "role_switches": action.role_switches,
        "dwell_hours_mean": action.dwell_hours_mean,
        "dwell_hours_max": action.dwell_hours_max,
        "per_node_reports": list(action.per_node_reports),
        "report_concentration_hhi": float(np.sum(
            (np.asarray(action.per_node_reports, dtype=np.float64) / action.reports) ** 2
        )),
        "uses_current_scores_for_selection": action.uses_current_scores_for_selection,
        "ideal_unpaid_arbitration": action.ideal_unpaid_arbitration,
        "task_admission_eligible": action.admission_eligible,
    }


def _monthly_ap(
    trace: EPAAQSFieldTrace, label, detection: SentinelDetection, minimum_onsets: int,
) -> dict[str, float]:
    score = _score_vector(len(trace.timestamps_gmt), detection)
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
        raise ValueError("EPA sentinel factorial has too few comparable months")
    return result


def _seed(base: int, candidate: str, field: str) -> int:
    digest = hashlib.sha256(f"{candidate}/{field}".encode()).digest()
    return base + int.from_bytes(digest[:4], "big")


def _comparison(
    field: str,
    trace: EPAAQSFieldTrace,
    label,
    candidate: SentinelDetection,
    reference: SentinelDetection,
    rows: Mapping[tuple[str, str, str], Mapping[str, object]],
    *,
    minimum_onsets: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    if candidate.action.decision_indices != reference.action.decision_indices:
        raise ValueError("EPA sentinel comparison environments differ")
    left = rows[(field, candidate.action.selector, candidate.detector)]
    right = rows[(field, reference.action.selector, reference.detector)]
    candidate_month = _monthly_ap(trace, label, candidate, minimum_onsets)
    reference_month = _monthly_ap(trace, label, reference, minimum_onsets)
    if tuple(candidate_month) != tuple(reference_month):
        raise ValueError("EPA sentinel monthly comparison is not paired")
    keys = tuple(candidate_month)
    differences = np.asarray([
        candidate_month[key] - reference_month[key] for key in keys
    ])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(bootstrap_samples, len(differences)))
    boot = differences[picks].mean(axis=1)
    reference_ap = float(right["onset_average_precision"])
    if reference_ap <= 0:
        raise ValueError("EPA sentinel reference AP must be positive")
    return {
        "candidate": f"{candidate.action.selector}__{candidate.detector}",
        "reference": f"{reference.action.selector}__{reference.detector}",
        "candidate_onset_average_precision": float(left["onset_average_precision"]),
        "reference_onset_average_precision": reference_ap,
        "relative_onset_ap_gain": float(left["onset_average_precision"]) / reference_ap - 1.0,
        "absolute_onset_ap_gain": float(left["onset_average_precision"]) - reference_ap,
        "candidate_event_state_average_precision": float(left["event_state_average_precision"]),
        "reference_event_state_average_precision": float(right["event_state_average_precision"]),
        "paired_month_ap": {
            key: {
                "candidate": candidate_month[key],
                "reference": reference_month[key],
                "difference": candidate_month[key] - reference_month[key],
            }
            for key in keys
        },
        "paired_month_mean_ap_difference_bootstrap_95": [
            float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        ],
        "positive_months": int(np.sum(differences > 0)),
        "months": len(differences),
        "positive_month_fraction": float(np.mean(differences > 0)),
        "same_sensing_ops": left["all_node_sensing_ops"] == right["all_node_sensing_ops"],
        "same_reports": left["reports"] == right["reports"],
        "candidate_compute_ops": left["local_score_compute_ops"],
        "reference_compute_ops": right["local_score_compute_ops"],
    }


def _identity(row: Mapping[str, object]) -> tuple[str, str]:
    return str(row["selector"]), str(row["detector"])


def _best(rows: Sequence[Mapping[str, object]]) -> tuple[str, str]:
    row = min(rows, key=lambda value: (
        -float(value["onset_average_precision"]),
        -float(value["event_state_average_precision"]),
        float(value["false_alarm_rate_at_fit_threshold"]),
        int(value["role_switches"]),
        str(value["selector"]), str(value["detector"]),
    ))
    return _identity(row)


def _passes(
    comparisons: Mapping[str, Mapping[str, object]],
    rows: Mapping[tuple[str, str, str], Mapping[str, object]],
    identity: tuple[str, str],
    decision: Mapping[str, object],
    *,
    minimum_gain: float,
    slow: bool,
) -> bool:
    if float(comparisons[FIELD_IDS[0]]["relative_onset_ap_gain"]) < minimum_gain:
        return False
    if any(float(comparisons[field]["relative_onset_ap_gain"]) <= 0 for field in FIELD_IDS):
        return False
    fraction = float(decision["minimum_positive_month_fraction"])
    for field in FIELD_IDS:
        comparison = comparisons[field]
        interval = comparison["paired_month_mean_ap_difference_bootstrap_95"]
        if (
            comparison["same_sensing_ops"] is not True
            or comparison["same_reports"] is not True
            or float(comparison["positive_month_fraction"]) < fraction
            or float(interval[0]) <= 0  # type: ignore[index]
        ):
            return False
    if slow:
        limit = int(decision[
            "maximum_seasonal_role_switches_per_year"
            if identity[0] == "fit_seasonal_pair"
            else "maximum_monthly_role_switches_per_year"
        ])
        if any(int(rows[(field, *identity)]["role_switches"]) > limit for field in FIELD_IDS):
            return False
    return True


def evaluate_sentinel_factorial(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    if (
        parent.get("selected_task_label") != "fit_ar95_spatial_change"
        or _mapping(parent["checks"], "parent checks").get("held_2024_values_opened") is not False
    ):
        raise ValueError("EPA sentinel parent is not eligible")
    event_config = load_event_profile_config()
    change_config = _mapping(_mapping(event_config["labels"], "labels")[
        "fit_ar95_spatial_change"
    ], "change label")
    detector_config = _mapping(config["detector"], "detector")
    statistics = _mapping(config["statistics"], "statistics")
    rows, row_lookup, detections, labels = [], {}, {}, {}
    calibration_output, cache = {}, {}
    for raw in _mapping(config["source"], "source")["fields"]:  # type: ignore[index]
        field_row = _mapping(raw, "field")
        field = str(field_row["id"])
        fit_key = str(field_row["fit_deployment"]), int(field_row["fit_year"])
        evaluation_key = (
            str(field_row["evaluation_deployment"]), int(field_row["evaluation_year"])
        )
        if fit_key not in cache:
            fit = traces[fit_key]
            change_calibration = fit_change_calibration(
                fit, ridge=float(change_config["ridge"]),
                quantile=float(change_config["absolute_residual_fit_quantile"]),
            )
            fit_label = change_label(
                fit, change_calibration,
                minimum_nodes=int(change_config["minimum_changing_nodes"]),
            )
            detector_calibration = fit_detector_calibration(
                fit, fit_label, change_calibration,
                severity_clip=float(detector_config["severity_clip"]),
                logistic_ridge=float(detector_config["logistic_ridge"]),
                logistic_iterations=int(detector_config["logistic_newton_iterations"]),
                extent_ridge=float(detector_config["extent_ridge"]),
                negative_quantile=float(detector_config["negative_score_quantile_for_alert"]),
            )
            cache[fit_key] = fit, fit_label, change_calibration, detector_calibration
            calibration_output[f"{fit_key[0]}_{fit_key[1]}"] = {
                "change_calibration_sha256": change_calibration.sha256,
                "detector_calibration_sha256": detector_calibration.sha256,
                "fit_risk_hours": detector_calibration.fit_risk_hours,
                "fit_onsets": detector_calibration.fit_onsets,
                "fit_pair_rows": detector_calibration.fit_pair_rows,
                "thresholds": dict(detector_calibration.thresholds),
            }
        fit, fit_label, change_calibration, detector_calibration = cache[fit_key]
        parent_calibration = _mapping(_mapping(parent["calibrations"], "calibrations")[
            field
        ], "parent calibration")
        if change_calibration.sha256 != parent_calibration["change_calibration_sha256"]:
            raise ValueError("EPA sentinel change calibration no longer reproduces parent")
        evaluation = traces[evaluation_key]
        label = change_label(
            evaluation, change_calibration,
            minimum_nodes=int(change_config["minimum_changing_nodes"]),
        )
        labels[field] = evaluation, label
        role = str(field_row["role"])
        for selector in SELECTORS:
            action = build_sentinel_action(
                fit, fit_label, evaluation, label, change_calibration, selector
            )
            for detector in DETECTORS:
                detection = detect_sentinel_events(
                    label, action, detector_calibration, detector
                )
                output = _row(
                    field, role, evaluation, label, detection,
                    tuple(int(value) for value in statistics["onset_detection_hours"]),
                )
                key = field, selector, detector
                rows.append(output)
                row_lookup[key] = output
                detections[key] = detection
    selection = str(_mapping(config["decision"], "decision")["selection_field"])
    reference = _best([
        row_lookup[(selection, selector, detector)]
        for selector in CONTROLS for detector in DETECTORS
    ])
    slow_identity = _best([
        row_lookup[(selection, selector, detector)]
        for selector in SLOW_ROLE_CANDIDATES for detector in DETECTORS
    ])
    fast_identity = _best([
        row_lookup[(selection, FAST_COORDINATION_CEILING, detector)]
        for detector in DETECTORS
    ])
    comparison_output = {}
    base_seed = int(statistics["bootstrap_seed"])
    for name, identity in (("slow_role", slow_identity), ("fast_coordination", fast_identity)):
        comparison_output[name] = {}
        for field in FIELD_IDS:
            trace, label = labels[field]
            comparison_output[name][field] = _comparison(
                field, trace, label, detections[(field, *identity)],
                detections[(field, *reference)], row_lookup,
                minimum_onsets=int(statistics["minimum_onsets_per_month"]),
                bootstrap_samples=int(statistics["paired_month_bootstrap_samples"]),
                seed=_seed(base_seed, name, field),
            )
    decision = _mapping(config["decision"], "decision")
    slow_pass = _passes(
        comparison_output["slow_role"], row_lookup, slow_identity, decision,
        minimum_gain=float(decision["minimum_slow_role_relative_onset_ap_gain"]), slow=True,
    )
    fast_pass = _passes(
        comparison_output["fast_coordination"], row_lookup, fast_identity, decision,
        minimum_gain=float(decision["minimum_fast_ceiling_relative_onset_ap_gain"]), slow=False,
    )
    status = (
        "EPA_AQS_SLOW_SENTINEL_ROLE_PASSES__DESIGN_PAID_ROLE_UPDATE"
        if slow_pass else
        "EPA_AQS_FAST_LOCAL_CONTENTION_CEILING_ONLY__REJECT_SLOW_ROLE_AND_TEST_PAID_ACCESS"
        if fast_pass else
        "EPA_AQS_SENTINEL_AND_FAST_CONTENTION_FAIL__PIVOT_TASK_OR_SOURCE"
    )
    return {
        "schema": "autorole.epa_aqs_pm25_sentinel_role_factorial_result",
        "schema_version": 1,
        "id": config["id"],
        "decision": status,
        "strongest_control_identity": {
            "selector": reference[0], "detector": reference[1]
        },
        "selected_slow_role_identity": {
            "selector": slow_identity[0], "detector": slow_identity[1]
        },
        "selected_fast_coordination_identity": {
            "selector": fast_identity[0], "detector": fast_identity[1]
        },
        "calibrations": calibration_output,
        "rows": rows,
        "comparisons_to_strongest_control": comparison_output,
        "checks": {
            "rows": len(rows),
            "expected_rows": len(FIELD_IDS) * len(SELECTORS) * len(DETECTORS),
            "actions_built_once_and_replayed_across_detectors": all(
                len({row_lookup[(field, selector, detector)]["action_sha256"]
                     for detector in DETECTORS}) == 1
                for field in FIELD_IDS for selector in SELECTORS
            ),
            "same_all_node_sensing_and_exact_k2_reports": all(
                comparison_output[name][field]["same_sensing_ops"] is True
                and comparison_output[name][field]["same_reports"] is True
                for name in comparison_output for field in FIELD_IDS
            ),
            "slow_role_passes": slow_pass,
            "fast_coordination_ceiling_passes": fast_pass,
            "all_arms_task_admission_ineligible": all(
                row["task_admission_eligible"] is False for row in rows
            ),
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_sentinel_factorial(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_sentinel_factorial_config(config_path)
    parent = load_parent_profile(config)
    traces = load_development_fields(
        load_boundary(DEVELOPMENT_BOUNDARY), root=data_root, years=(2021, 2022, 2023)
    )
    result = evaluate_sentinel_factorial(traces, config, parent)
    result["config_sha256"] = sha256_path(config_path)
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    result["parent_artifact_sha256"] = _mapping(config["source"], "source")[
        "parent_profile_sha256"
    ]
    return result


__all__ = [
    "DEFAULT_CONFIG", "PARENT_PROFILE", "evaluate_sentinel_factorial",
    "load_parent_profile", "load_sentinel_factorial_config", "run_sentinel_factorial",
]
