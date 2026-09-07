"""Development-only task profile for sparse EPA AQS pollution-event monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
from itertools import combinations
import json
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
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS
from autorole.data.epa_aqs_pm25_qualifier_sensitivity import EVENT_CODES, qualifier_masks


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_pollution_event_profile.yaml"
DEVELOPMENT_BOUNDARY = ROOT / "configs/tasks/epa_aqs_pm25_development_boundary.yaml"
LABELS = (
    "who_24h_spatial_exceedance",
    "fit_ar95_spatial_change",
    "official_event_qualifier",
)
CANDIDATE_LABELS = LABELS[:2]
def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_event_profile_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical")
    if config != canonical:
        raise ValueError("EPA AQS event profile config differs from canonical")
    source = _mapping(config.get("source"), "source")
    parents = _mapping(config.get("parents"), "parents")
    labels = _mapping(config.get("labels"), "labels")
    sentinel = _mapping(config.get("sentinel_profile"), "sentinel profile")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    fields = source.get("fields")
    if not isinstance(fields, list):
        raise ValueError("EPA AQS event profile fields are missing")
    who = _mapping(labels.get(LABELS[0]), LABELS[0])
    change = _mapping(labels.get(LABELS[1]), LABELS[1])
    qualifier = _mapping(labels.get(LABELS[2]), LABELS[2])
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_pollution_event_profile"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_pollution_event_profile_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_pollution_event_profile_v1.json"
        or source.get("development_boundary") != str(DEVELOPMENT_BOUNDARY.relative_to(ROOT))
        or source.get("development_boundary_sha256") != sha256_path(DEVELOPMENT_BOUNDARY)
        or source.get("held_year") != 2024
        or source.get("held_values_opened") is not False
        or tuple(_mapping(row, "field").get("id") for row in fields) != FIELD_IDS
        or set(labels) != set(LABELS)
        or float(who.get("threshold_ug_m3", 0)) != 15.0
        or int(who.get("trailing_window_hours", 0)) != 24
        or int(who.get("minimum_observed_hours", 0)) != 18
        or int(who.get("minimum_exceeding_nodes", 0)) != 2
        or change.get("local_model") != "per_node_AR1_with_intercept"
        or float(change.get("absolute_residual_fit_quantile", 0)) != 0.95
        or int(change.get("minimum_changing_nodes", 0)) != 2
        or change.get("threshold_fit_year_only") is not True
        or tuple(qualifier.get("codes", ())) != EVENT_CODES
        or qualifier.get("role") != "evaluator_only_stratum_not_primary_label"
        or int(sentinel.get("continuous_fit_selected_sentinels", 0)) != 2
        or sentinel.get("pair_selection_objective") != "fit_year_onset_average_precision"
        or sentinel.get("same_cut_current_values_available_only_at_selected_sentinels") is not True
        or tuple(decision.get("candidate_labels", ())) != CANDIDATE_LABELS
        or decision.get("require_all_four_development_fields") is not True
        or boundaries.get("profile_only_no_policy_or_system_admission") is not True
        or boundaries.get("labels_and_thresholds_never_actor_visible") is not True
        or boundaries.get("qualifier_is_not_primary_event_ground_truth") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA AQS event profile boundary changed")
    for row in parents.values():
        parent = _mapping(row, "parent")
        relative, expected = Path(str(parent.get("path"))), str(parent.get("sha256"))
        if relative.is_absolute() or ".." in relative.parts or len(expected) != 64:
            raise ValueError("EPA AQS event profile parent identity is invalid")
    return dict(config)
def verify_parent_artifacts(config: Mapping[str, object]) -> None:
    for row in _mapping(config["parents"], "parents").values():
        parent = _mapping(row, "parent")
        if sha256_path(ROOT / str(parent["path"])) != parent["sha256"]:
            raise ValueError("EPA AQS event profile parent identity changed")
def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result
@dataclass(frozen=True)
class ChangeCalibration:
    deployment: str
    fit_year: int
    node_ids: tuple[str, ...]
    slopes: np.ndarray
    intercepts: np.ndarray
    absolute_thresholds: np.ndarray
    fit_pairs: tuple[int, ...]
    sha256: str

    def __post_init__(self) -> None:
        count = len(self.node_ids)
        if (
            count < 3
            or any(row.shape != (count,) for row in (
                self.slopes, self.intercepts, self.absolute_thresholds
            ))
            or any(row.flags.writeable for row in (
                self.slopes, self.intercepts, self.absolute_thresholds
            ))
            or len(self.fit_pairs) != count
            or min(self.fit_pairs) < 48
            or np.any(~np.isfinite(self.slopes))
            or np.any(~np.isfinite(self.intercepts))
            or np.any(~np.isfinite(self.absolute_thresholds))
            or np.any(self.absolute_thresholds <= 0)
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid EPA AQS change calibration")


def fit_change_calibration(
    trace: EPAAQSFieldTrace, *, ridge: float, quantile: float,
) -> ChangeCalibration:
    if ridge <= 0 or not 0 < quantile < 1:
        raise ValueError("invalid EPA AQS change fit parameters")
    slopes, intercepts, thresholds, counts = [], [], [], []
    for node in range(len(trace.node_ids)):
        paired = trace.observed[:-1, node] & trace.observed[1:, node]
        left, right = trace.values[:-1, node][paired], trace.values[1:, node][paired]
        if len(left) < 48:
            raise ValueError("EPA AQS change fit has too few pairs")
        design = np.column_stack((left, np.ones(len(left))))
        coefficient = np.linalg.solve(
            design.T @ design + np.diag((ridge, 0.0)), design.T @ right
        )
        residual = np.abs(right - design @ coefficient)
        slopes.append(float(coefficient[0]))
        intercepts.append(float(coefficient[1]))
        thresholds.append(float(np.quantile(residual, quantile)))
        counts.append(len(left))
    arrays = tuple(_readonly(np.asarray(row, dtype=np.float64)) for row in (
        slopes, intercepts, thresholds
    ))
    digest = hashlib.sha256()
    digest.update(f"{trace.deployment}/{trace.year}/{ridge}/{quantile}".encode())
    digest.update(json.dumps(trace.node_ids, separators=(",", ":")).encode())
    for row in arrays:
        digest.update(row.tobytes())
    return ChangeCalibration(
        trace.deployment, trace.year, trace.node_ids, *arrays, tuple(counts), digest.hexdigest()
    )


@dataclass(frozen=True)
class LabelData:
    severity: np.ndarray
    node_valid: np.ndarray
    field_valid: np.ndarray
    field_event: np.ndarray
    extent: np.ndarray

    def __post_init__(self) -> None:
        shape = self.severity.shape
        if (
            len(shape) != 2 or self.node_valid.shape != shape
            or self.field_valid.shape != (shape[0],)
            or self.field_event.shape != (shape[0],)
            or self.extent.shape != (shape[0],)
            or any(row.flags.writeable for row in (
                self.severity, self.node_valid, self.field_valid,
                self.field_event, self.extent,
            ))
            or np.any(self.field_event & ~self.field_valid)
        ):
            raise ValueError("invalid EPA AQS event label data")


def _label_data(severity: np.ndarray, valid: np.ndarray, minimum_nodes: int) -> LabelData:
    if severity.shape != valid.shape or minimum_nodes < 1:
        raise ValueError("invalid EPA AQS event label inputs")
    extent = np.sum(valid & (severity >= 1.0), axis=1)
    field_valid = np.sum(valid, axis=1) >= minimum_nodes
    field_event = field_valid & (extent >= minimum_nodes)
    return LabelData(*tuple(_readonly(row) for row in (
        severity, valid, field_valid, field_event, extent,
    )))


def who_rolling_label(
    trace: EPAAQSFieldTrace, *, threshold: float, window: int,
    minimum_observed: int, minimum_nodes: int,
) -> LabelData:
    if threshold <= 0 or not 1 <= minimum_observed <= window:
        raise ValueError("invalid EPA AQS WHO rolling label")
    count = len(trace.node_ids)
    sums = np.vstack((np.zeros((1, count)), np.cumsum(
        np.where(trace.observed, trace.values, 0.0), axis=0
    )))
    counts = np.vstack((np.zeros((1, count), dtype=np.int64), np.cumsum(
        trace.observed, axis=0
    )))
    severity = np.full(trace.values.shape, np.nan)
    valid = np.zeros(trace.observed.shape, dtype=np.bool_)
    for index in range(window - 1, len(trace.timestamps_gmt)):
        observed = counts[index + 1] - counts[index + 1 - window]
        total = sums[index + 1] - sums[index + 1 - window]
        usable = observed >= minimum_observed
        severity[index, usable] = total[usable] / observed[usable] / threshold
        valid[index] = usable
    return _label_data(severity, valid, minimum_nodes)


def change_label(
    trace: EPAAQSFieldTrace, calibration: ChangeCalibration, *, minimum_nodes: int,
) -> LabelData:
    if trace.deployment != calibration.deployment or trace.node_ids != calibration.node_ids:
        raise ValueError("EPA AQS change label is not bound to calibration")
    severity = np.full(trace.values.shape, np.nan)
    valid = np.zeros(trace.observed.shape, dtype=np.bool_)
    paired = trace.observed[:-1] & trace.observed[1:]
    predicted = (
        trace.values[:-1] * calibration.slopes[None, :]
        + calibration.intercepts[None, :]
    )
    normalized = np.abs(trace.values[1:] - predicted) / calibration.absolute_thresholds[None, :]
    severity[1:][paired] = normalized[paired]
    valid[1:] = paired
    return _label_data(severity, valid, minimum_nodes)


def qualifier_label(trace: EPAAQSFieldTrace) -> LabelData:
    event = qualifier_masks(trace.qualifiers)["event_qualified"]
    severity = event.astype(np.float64)
    valid = trace.observed.copy()
    return _label_data(severity, valid, 1)


def average_precision(labels: np.ndarray, scores: np.ndarray, valid: np.ndarray) -> float:
    selected = np.asarray(valid, dtype=np.bool_) & np.isfinite(scores)
    truth = np.asarray(labels, dtype=np.bool_)[selected]
    values = np.asarray(scores, dtype=np.float64)[selected]
    positives = int(truth.sum())
    if positives == 0 or positives == len(truth):
        raise ValueError("average precision requires positive and negative examples")
    order = np.argsort(-values, kind="stable")
    truth, values = truth[order], values[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(values) - 1]
    true_positive = np.cumsum(truth)[ends]
    recall = true_positive / positives
    precision = true_positive / (ends + 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _onset_risk(label: LabelData) -> tuple[np.ndarray, np.ndarray]:
    risk = np.zeros(label.field_valid.shape, dtype=np.bool_)
    risk[1:] = label.field_valid[1:] & label.field_valid[:-1] & ~label.field_event[:-1]
    return risk, risk & label.field_event


def _score_for_nodes(label: LabelData, nodes: Sequence[int]) -> np.ndarray:
    selected = np.asarray(tuple(nodes), dtype=np.int64)
    masked = np.where(label.node_valid[:, selected], label.severity[:, selected], -np.inf)
    score = np.max(masked, axis=1)
    score[~np.isfinite(score)] = np.nan
    return score


def _full_score(label: LabelData, minimum_nodes: int) -> np.ndarray:
    masked = np.where(label.node_valid, label.severity, -np.inf)
    ordered = np.sort(masked, axis=1)
    score = ordered[:, -minimum_nodes]
    score[~label.field_valid] = np.nan
    return score


def select_sentinel_pair(label: LabelData) -> tuple[tuple[int, int], float]:
    risk, onset = _onset_risk(label)
    best: tuple[tuple[float, int, int], tuple[int, int], float] | None = None
    for pair in combinations(range(label.severity.shape[1]), 2):
        score = _score_for_nodes(label, pair)
        usable = risk & np.isfinite(score)
        metric = average_precision(onset, score, usable)
        candidate = ((metric, -pair[0], -pair[1]), pair, metric)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        raise ValueError("EPA AQS event label has no sentinel pair")
    return best[1], best[2]


def _runs(event: np.ndarray, valid: np.ndarray) -> tuple[tuple[int, int], ...]:
    result, start = [], None
    for index, (active, usable) in enumerate(zip(event, valid)):
        if active and usable and start is None:
            start = index
        if start is not None and (not active or not usable or index == len(event) - 1):
            stop = index if not active or not usable else index + 1
            result.append((start, stop))
            start = None
    return tuple(result)


def _quantiles(values: Sequence[int]) -> list[float | int]:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return []
    return [float(np.quantile(array, 0.5)), float(np.quantile(array, 0.9)), int(array.max())]


def _calendar_scores(
    fit: EPAAQSFieldTrace, fit_label: LabelData,
    evaluation: EPAAQSFieldTrace, evaluation_label: LabelData,
) -> np.ndarray:
    risk, onset = _onset_risk(fit_label)
    total_positive, total = int(onset.sum()), int(risk.sum())
    table: dict[tuple[int, int], tuple[int, int]] = {}
    for index in np.flatnonzero(risk):
        stamp = fit.timestamps_gmt[int(index)]
        key = stamp.month, stamp.hour
        positives, count = table.get(key, (0, 0))
        table[key] = positives + int(onset[index]), count + 1
    fallback = (total_positive + 1) / (total + 2)
    values = []
    for stamp in evaluation.timestamps_gmt:
        positives, count = table.get((stamp.month, stamp.hour), (0, 0))
        values.append((positives + 1) / (count + 2) if count else fallback)
    return np.asarray(values, dtype=np.float64)


def _base_profile(trace: EPAAQSFieldTrace, label: LabelData) -> dict[str, object]:
    runs = _runs(label.field_event, label.field_valid)
    onsets = tuple(start for start, _ in runs)
    durations = tuple(stop - start for start, stop in runs)
    positive_extent = label.extent[label.field_event]
    months = {trace.timestamps_gmt[index].strftime("%Y-%m") for index in onsets}
    return {
        "valid_hours": int(label.field_valid.sum()),
        "positive_hours": int(label.field_event.sum()),
        "prevalence": float(label.field_event.sum() / label.field_valid.sum()),
        "independent_episodes": len(runs),
        "episode_months": len(months),
        "duration_hours_p50_p90_max": _quantiles(durations),
        "spatial_extent_nodes_p50_p90_max": _quantiles(positive_extent.tolist()),
    }


def _sentinel_profile(
    fit: EPAAQSFieldTrace, fit_label: LabelData,
    evaluation: EPAAQSFieldTrace, label: LabelData,
    *, minimum_nodes: int, false_alarm_quantile: float,
) -> dict[str, object]:
    pair, fit_ap = select_sentinel_pair(fit_label)
    score = _score_for_nodes(label, pair)
    previous = np.r_[np.nan, score[:-1]]
    risk, onset = _onset_risk(label)
    common = risk & np.isfinite(score) & np.isfinite(previous)
    full = _full_score(label, minimum_nodes)
    previous_full = np.r_[np.nan, full[:-1]]
    calendar = _calendar_scores(fit, fit_label, evaluation, label)
    current_ap = average_precision(onset, score, common)
    previous_ap = average_precision(onset, previous, common)
    full_ap = average_precision(onset, full, risk & np.isfinite(full))
    previous_full_ap = average_precision(
        onset, previous_full, risk & np.isfinite(previous_full)
    )
    calendar_ap = average_precision(onset, calendar, risk)
    fit_risk, fit_onset = _onset_risk(fit_label)
    fit_score = _score_for_nodes(fit_label, pair)
    negatives = fit_score[fit_risk & ~fit_onset & np.isfinite(fit_score)]
    threshold = float(np.quantile(negatives, false_alarm_quantile, method="higher"))
    triggered = score > threshold
    negative = risk & ~onset
    month_differences = []
    for key in sorted({(row.year, row.month) for row in evaluation.timestamps_gmt}):
        month = np.asarray([
            (row.year, row.month) == key for row in evaluation.timestamps_gmt
        ])
        usable = common & month
        if int((onset & usable).sum()) and int((~onset & usable).sum()):
            month_differences.append(
                average_precision(onset, score, usable)
                - average_precision(onset, previous, usable)
            )
    detected_delays = []
    for start, stop in _runs(label.field_event, label.field_valid):
        seen = np.flatnonzero(triggered[start:stop])
        detected_delays.append(None if not len(seen) else int(seen[0]))
    return {
        "sentinel_pair_indices": list(pair),
        "sentinel_pair_node_ids": [evaluation.node_ids[index] for index in pair],
        "fit_onset_average_precision": fit_ap,
        "evaluation_onset_average_precision": current_ap,
        "previous_pair_onset_average_precision": previous_ap,
        "current_minus_previous_pair_onset_ap": current_ap - previous_ap,
        "previous_full_onset_average_precision": previous_full_ap,
        "fit_calendar_onset_average_precision": calendar_ap,
        "full_current_onset_average_precision": full_ap,
        "full_current_onset_ap_gap": full_ap - current_ap,
        "positive_months_current_over_previous": sum(row > 0 for row in month_differences),
        "comparable_months": len(month_differences),
        "positive_month_fraction_current_over_previous": (
            sum(row > 0 for row in month_differences) / len(month_differences)
        ),
        "fit_negative_p95_threshold": threshold,
        "evaluation_precision_at_fit_threshold": float(
            np.sum(triggered & onset) / max(int(np.sum(triggered & risk)), 1)
        ),
        "evaluation_recall_at_fit_threshold": float(
            np.sum(triggered & onset) / int(onset.sum())
        ),
        "evaluation_false_alarm_rate_at_fit_threshold": float(
            np.sum(triggered & negative) / int(negative.sum())
        ),
        "episodes_detected_at_0h_3h_6h": [
            sum(row is not None and row <= horizon for row in detected_delays)
            for horizon in (0, 3, 6)
        ],
        "episodes_never_detected": sum(row is None for row in detected_delays),
    }


def evaluate_event_profile(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
) -> dict[str, object]:
    labels_config = _mapping(config["labels"], "labels")
    source = _mapping(config["source"], "source")
    sentinel = _mapping(config["sentinel_profile"], "sentinel")
    decision = _mapping(config["decision"], "decision")
    fields, calibrations = {}, {}
    for raw in source["fields"]:  # type: ignore[index]
        row = _mapping(raw, "field")
        fit = traces[(str(row["fit_deployment"]), int(row["fit_year"]))]
        evaluation = traces[(str(row["evaluation_deployment"]), int(row["evaluation_year"]))]
        change_cfg = _mapping(labels_config[LABELS[1]], LABELS[1])
        calibration = fit_change_calibration(
            fit, ridge=float(change_cfg["ridge"]),
            quantile=float(change_cfg["absolute_residual_fit_quantile"]),
        )
        who_cfg = _mapping(labels_config[LABELS[0]], LABELS[0])
        fit_labels = {
            LABELS[0]: who_rolling_label(
                fit, threshold=float(who_cfg["threshold_ug_m3"]),
                window=int(who_cfg["trailing_window_hours"]),
                minimum_observed=int(who_cfg["minimum_observed_hours"]),
                minimum_nodes=int(who_cfg["minimum_exceeding_nodes"]),
            ),
            LABELS[1]: change_label(
                fit, calibration, minimum_nodes=int(change_cfg["minimum_changing_nodes"])
            ),
            LABELS[2]: qualifier_label(fit),
        }
        evaluation_labels = {
            LABELS[0]: who_rolling_label(
                evaluation, threshold=float(who_cfg["threshold_ug_m3"]),
                window=int(who_cfg["trailing_window_hours"]),
                minimum_observed=int(who_cfg["minimum_observed_hours"]),
                minimum_nodes=int(who_cfg["minimum_exceeding_nodes"]),
            ),
            LABELS[1]: change_label(
                evaluation, calibration,
                minimum_nodes=int(change_cfg["minimum_changing_nodes"]),
            ),
            LABELS[2]: qualifier_label(evaluation),
        }
        field_id = str(row["id"])
        fields[field_id] = {}
        for label_id in LABELS:
            profile = _base_profile(evaluation, evaluation_labels[label_id])
            if label_id in CANDIDATE_LABELS:
                minimum_nodes = int(_mapping(labels_config[label_id], label_id)[
                    "minimum_exceeding_nodes" if label_id == LABELS[0]
                    else "minimum_changing_nodes"
                ])
                profile["sentinel"] = _sentinel_profile(
                    fit, fit_labels[label_id], evaluation, evaluation_labels[label_id],
                    minimum_nodes=minimum_nodes,
                    false_alarm_quantile=float(sentinel["false_alarm_quantile_fit_only"]),
                )
            fields[field_id][label_id] = profile
        calibrations[field_id] = {
            "fit_deployment": calibration.deployment,
            "fit_year": calibration.fit_year,
            "change_calibration_sha256": calibration.sha256,
            "fit_pairs_min_max": [min(calibration.fit_pairs), max(calibration.fit_pairs)],
            "change_thresholds_ug_m3_min_median_max": [
                float(calibration.absolute_thresholds.min()),
                float(np.median(calibration.absolute_thresholds)),
                float(calibration.absolute_thresholds.max()),
            ],
        }
    checks = {}
    for label_id in CANDIDATE_LABELS:
        per_field = {}
        for field_id in FIELD_IDS:
            profile = fields[field_id][label_id]
            sentinel_row = _mapping(profile["sentinel"], "sentinel result")
            extent = profile["spatial_extent_nodes_p50_p90_max"]
            passed = (
                int(profile["independent_episodes"]) >= int(decision["minimum_independent_episodes"])
                and int(profile["episode_months"]) >= int(decision["minimum_episode_months"])
                and float(extent[1]) - float(extent[0])
                >= float(decision["minimum_spatial_extent_p90_minus_p50"])
                and float(sentinel_row["evaluation_onset_average_precision"])
                >= float(decision["minimum_same_cut_pair_onset_average_precision"])
                and float(sentinel_row["current_minus_previous_pair_onset_ap"])
                >= float(decision["minimum_pair_onset_ap_lift_over_previous_pair"])
                and float(sentinel_row["positive_month_fraction_current_over_previous"])
                >= float(decision["minimum_positive_month_fraction_for_current_over_previous"])
                and float(sentinel_row["full_current_onset_ap_gap"])
                >= float(decision["minimum_full_current_onset_ap_gap"])
            )
            per_field[field_id] = passed
        checks[label_id] = per_field
    viable = [label for label in CANDIDATE_LABELS if all(checks[label].values())]
    selected = None
    if viable:
        selected = max(viable, key=lambda label: (
            min(float(fields[field][label]["sentinel"]["evaluation_onset_average_precision"])
                for field in FIELD_IDS),
            min(float(fields[field][label]["sentinel"]["current_minus_previous_pair_onset_ap"])
                for field in FIELD_IDS),
            label,
        ))
    return {
        "schema": "autorole.epa_aqs_pm25_pollution_event_profile_result",
        "schema_version": 1,
        "id": config["id"],
        "config_sha256": sha256_path(DEFAULT_CONFIG),
        "development_boundary_sha256": sha256_path(DEVELOPMENT_BOUNDARY),
        "parent_artifact_sha256": {
            key: value["sha256"] for key, value in _mapping(config["parents"], "parents").items()
        },
        "calibrations": calibrations,
        "fields": fields,
        "checks": {
            "label_pass_by_field": checks,
            "viable_candidate_labels": viable,
            "qualifier_evaluator_only": True,
            "held_2024_values_opened": False,
        },
        "selected_task_label": selected,
        "decision": (
            "EPA_AQS_EVENT_TASK_PROFILE_READY__BUILD_PARALLEL_SENTINEL_MATRIX"
            if selected else "EPA_AQS_EVENT_TASK_PROFILE_REJECTED__PIVOT_SOURCE"
        ),
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_event_profile(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_event_profile_config(config_path)
    verify_parent_artifacts(config)
    traces = load_development_fields(
        load_boundary(), root=data_root, years=(2021, 2022, 2023)
    )
    result = evaluate_event_profile(traces, config)
    if result["checks"]["held_2024_values_opened"] is not False:  # type: ignore[index]
        raise ValueError("EPA AQS event profile opened held outcomes")
    return result


__all__ = [
    "CANDIDATE_LABELS", "DEFAULT_CONFIG", "LABELS", "ChangeCalibration", "LabelData",
    "average_precision", "change_label", "evaluate_event_profile",
    "fit_change_calibration", "load_event_profile_config", "qualifier_label",
    "run_event_profile", "select_sentinel_pair", "sha256_path", "who_rolling_label",
    "verify_parent_artifacts",
]
