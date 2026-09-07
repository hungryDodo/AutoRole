"""Reporter-role actions and common detectors for EPA spatial-change events."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import (
    ChangeCalibration,
    LabelData,
    average_precision,
    select_sentinel_pair,
)


SELECTORS = (
    "fit_static_pair",
    "public_round_robin_pair",
    "receiver_uncertainty_age_pair",
    "fit_seasonal_pair",
    "fit_monthly_pair",
    "ideal_current_local_top2",
)
CONTROLS = SELECTORS[:3]
SLOW_ROLE_CANDIDATES = SELECTORS[3:5]
FAST_COORDINATION_CEILING = SELECTORS[5]
DETECTORS = (
    "direct_max_alert",
    "direct_min_confirmation",
    "fit_logistic_order_statistics",
)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def full_onset_risk(label: LabelData) -> tuple[np.ndarray, np.ndarray]:
    full = label.node_valid.all(axis=1)
    risk = np.zeros(full.shape, dtype=np.bool_)
    risk[1:] = full[1:] & full[:-1] & ~label.field_event[:-1]
    return risk, risk & label.field_event


def _pair_values(label: LabelData, pair: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(tuple(pair), dtype=np.int64)
    if selected.shape != (2,) or len(set(selected.tolist())) != 2:
        raise ValueError("EPA sentinel pair must contain two distinct nodes")
    values = label.severity[:, selected]
    valid = label.node_valid[:, selected].all(axis=1)
    maximum = np.where(valid, np.max(values, axis=1), np.nan)
    minimum = np.where(valid, np.min(values, axis=1), np.nan)
    return maximum, minimum


def _features(maximum: np.ndarray, minimum: np.ndarray, clip: float) -> np.ndarray:
    if clip <= 1 or np.any(maximum[np.isfinite(maximum)] < 0) or np.any(minimum[np.isfinite(minimum)] < 0):
        raise ValueError("invalid EPA sentinel detector feature input")
    high = np.log1p(np.minimum(maximum, clip))
    low = np.log1p(np.minimum(minimum, clip))
    return np.column_stack((np.ones(len(high)), high, low, high * low))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class SentinelDetectorCalibration:
    deployment: str
    fit_year: int
    node_ids: tuple[str, ...]
    change_calibration_sha256: str
    severity_clip: float
    logistic_coefficients: np.ndarray
    extent_coefficients: np.ndarray
    thresholds: tuple[tuple[str, float], ...]
    fit_risk_hours: int
    fit_onsets: int
    fit_pair_rows: int
    sha256: str

    def __post_init__(self) -> None:
        if (
            len(self.node_ids) < 3
            or self.severity_clip <= 1
            or self.logistic_coefficients.shape != (4,)
            or self.extent_coefficients.shape != (4,)
            or self.logistic_coefficients.flags.writeable
            or self.extent_coefficients.flags.writeable
            or tuple(row[0] for row in self.thresholds) != DETECTORS
            or any(not np.isfinite(row[1]) for row in self.thresholds)
            or self.fit_risk_hours < 48
            or not 0 < self.fit_onsets < self.fit_risk_hours
            or self.fit_pair_rows != self.fit_risk_hours * len(tuple(combinations(
                range(len(self.node_ids)), 2
            )))
            or len(self.change_calibration_sha256) != 64
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid EPA sentinel detector calibration")

    def threshold(self, detector: str) -> float:
        try:
            return dict(self.thresholds)[detector]
        except KeyError as error:
            raise ValueError(f"unsupported EPA sentinel detector: {detector}") from error


def fit_detector_calibration(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    change_calibration: ChangeCalibration,
    *,
    severity_clip: float,
    logistic_ridge: float,
    logistic_iterations: int,
    extent_ridge: float,
    negative_quantile: float,
) -> SentinelDetectorCalibration:
    if (
        trace.deployment != change_calibration.deployment
        or trace.year != change_calibration.fit_year
        or trace.node_ids != change_calibration.node_ids
        or logistic_ridge <= 0
        or logistic_iterations < 5
        or extent_ridge <= 0
        or not 0 < negative_quantile < 1
    ):
        raise ValueError("invalid EPA sentinel detector fit")
    risk, onset = full_onset_risk(label)
    pairs = tuple(combinations(range(len(trace.node_ids)), 2))
    fit_indices = np.flatnonzero(risk)
    rows, labels, extents, raw_scores = [], [], [], {name: [] for name in DETECTORS[:2]}
    for pair in pairs:
        maximum, minimum = _pair_values(label, pair)
        rows.append(_features(maximum[fit_indices], minimum[fit_indices], severity_clip))
        labels.append(onset[fit_indices].astype(np.float64))
        extents.append(label.extent[fit_indices].astype(np.float64))
        raw_scores[DETECTORS[0]].append(maximum[fit_indices])
        raw_scores[DETECTORS[1]].append(minimum[fit_indices])
    design = np.vstack(rows)
    target = np.concatenate(labels)
    extent_target = np.concatenate(extents)
    positives, negatives = float(target.sum()), float(len(target) - target.sum())
    if positives <= 0 or negatives <= 0:
        raise ValueError("EPA sentinel detector fit lacks both onset classes")
    sample_weight = np.where(target > 0, negatives / positives, 1.0)
    coefficient = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.eye(design.shape[1]) * logistic_ridge
    penalty[0, 0] = 0.0
    for _ in range(logistic_iterations):
        probability = _sigmoid(design @ coefficient)
        gradient = design.T @ (sample_weight * (probability - target)) + penalty @ coefficient
        curvature = sample_weight * probability * (1.0 - probability)
        hessian = design.T @ (curvature[:, None] * design) + penalty
        step = np.linalg.solve(hessian, gradient)
        coefficient -= step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    extent_penalty = np.eye(design.shape[1]) * extent_ridge
    extent_penalty[0, 0] = 0.0
    extent_coefficient = np.linalg.solve(
        design.T @ design + extent_penalty, design.T @ extent_target
    )
    logistic_score = _sigmoid(design @ coefficient)
    negative = target == 0
    thresholds = []
    for detector in DETECTORS:
        if detector == DETECTORS[2]:
            score = logistic_score
        else:
            score = np.concatenate(raw_scores[detector])
        thresholds.append((detector, float(np.quantile(
            score[negative], negative_quantile, method="higher"
        ))))
    coefficients = tuple(_readonly(row) for row in (coefficient, extent_coefficient))
    digest = hashlib.sha256()
    digest.update(change_calibration.sha256.encode())
    digest.update(json.dumps({
        "clip": severity_clip,
        "logistic_ridge": logistic_ridge,
        "iterations": logistic_iterations,
        "extent_ridge": extent_ridge,
        "negative_quantile": negative_quantile,
        "thresholds": thresholds,
    }, sort_keys=True, separators=(",", ":")).encode())
    for row in coefficients:
        digest.update(row.tobytes())
    return SentinelDetectorCalibration(
        trace.deployment,
        trace.year,
        trace.node_ids,
        change_calibration.sha256,
        severity_clip,
        *coefficients,
        tuple(thresholds),
        len(fit_indices),
        int(onset[fit_indices].sum()),
        len(fit_indices) * len(pairs),
        digest.hexdigest(),
    )


def _group_key(month: int, selector: str) -> int:
    if selector == "fit_monthly_pair":
        return month
    if selector == "fit_seasonal_pair":
        return (month % 12) // 3
    raise ValueError("EPA sentinel selector has no calendar group")


def _best_pair_for_mask(
    label: LabelData, mask: np.ndarray, fallback: tuple[int, int],
) -> tuple[int, int]:
    risk, onset = full_onset_risk(label)
    selected_risk = risk & mask
    if int((onset & selected_risk).sum()) < 2 or int((~onset & selected_risk).sum()) < 2:
        return fallback
    best: tuple[tuple[float, int, int], tuple[int, int]] | None = None
    for pair in combinations(range(label.severity.shape[1]), 2):
        maximum, _ = _pair_values(label, pair)
        usable = selected_risk & np.isfinite(maximum)
        metric = average_precision(onset, maximum, usable)
        candidate = ((metric, -pair[0], -pair[1]), pair)
        if best is None or candidate[0] > best[0]:
            best = candidate
    return fallback if best is None else best[1]


def fit_calendar_pairs(
    trace: EPAAQSFieldTrace, label: LabelData, selector: str,
) -> Mapping[int, tuple[int, int]]:
    if selector not in SLOW_ROLE_CANDIDATES:
        raise ValueError("EPA sentinel calendar selector is invalid")
    fallback, _ = select_sentinel_pair(label)
    groups = np.asarray([_group_key(row.month, selector) for row in trace.timestamps_gmt])
    expected = range(1, 13) if selector == "fit_monthly_pair" else range(4)
    return {
        group: _best_pair_for_mask(label, groups == group, fallback)
        for group in expected
    }


@dataclass(frozen=True)
class SentinelActionTrace:
    deployment: str
    year: int
    selector: str
    change_calibration_sha256: str
    decision_indices: tuple[int, ...]
    selected: tuple[tuple[int, int], ...]
    reports: int
    all_node_sensing_ops: int
    local_score_compute_ops: int
    role_switches: int
    dwell_hours_mean: float
    dwell_hours_max: int
    per_node_reports: tuple[int, ...]
    uses_current_scores_for_selection: bool
    ideal_unpaid_arbitration: bool
    admission_eligible: bool
    action_sha256: str

    def __post_init__(self) -> None:
        steps, nodes = len(self.decision_indices), len(self.per_node_reports)
        if (
            self.selector not in SELECTORS
            or steps < 48
            or len(self.selected) != steps
            or any(len(row) != 2 or len(set(row)) != 2 for row in self.selected)
            or self.reports != 2 * steps
            or self.all_node_sensing_ops != nodes * steps
            or self.local_score_compute_ops != (
                nodes * steps if self.selector == FAST_COORDINATION_CEILING else 2 * steps
            )
            or sum(self.per_node_reports) != self.reports
            or self.role_switches != sum(
                left != right for left, right in zip(self.selected, self.selected[1:])
            )
            or self.dwell_hours_mean <= 0
            or self.dwell_hours_max < 1
            or self.uses_current_scores_for_selection != (
                self.selector == FAST_COORDINATION_CEILING
            )
            or self.ideal_unpaid_arbitration != (
                self.selector == FAST_COORDINATION_CEILING
            )
            or self.admission_eligible
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid EPA sentinel action trace")


def _dwell(selected: Sequence[tuple[int, int]]) -> tuple[float, int]:
    runs, length = [], 1
    for left, right in zip(selected, selected[1:]):
        if left == right:
            length += 1
        else:
            runs.append(length)
            length = 1
    runs.append(length)
    return float(np.mean(runs)), max(runs)


def build_sentinel_action(
    fit_trace: EPAAQSFieldTrace,
    fit_label: LabelData,
    evaluation: EPAAQSFieldTrace,
    label: LabelData,
    change_calibration: ChangeCalibration,
    selector: str,
) -> SentinelActionTrace:
    if (
        selector not in SELECTORS
        or fit_trace.deployment != evaluation.deployment
        or fit_trace.node_ids != evaluation.node_ids
        or change_calibration.deployment != evaluation.deployment
        or change_calibration.node_ids != evaluation.node_ids
    ):
        raise ValueError("EPA sentinel action is not bound to one deployment")
    indices = tuple(np.flatnonzero(label.node_valid.all(axis=1)).tolist())
    count = len(evaluation.node_ids)
    static, _ = select_sentinel_pair(fit_label)
    calendar = (
        fit_calendar_pairs(fit_trace, fit_label, selector)
        if selector in SLOW_ROLE_CANDIDATES else {}
    )
    selected, ages = [], np.full(count, count, dtype=np.int64)
    previous_index = None
    for ordinal, index in enumerate(indices):
        if selector == "fit_static_pair":
            pair = static
        elif selector == "public_round_robin_pair":
            pair = tuple(sorted(((2 * index) % count, (2 * index + 1) % count)))
        elif selector == "receiver_uncertainty_age_pair":
            if previous_index is None or index != previous_index + 1:
                ages[:] = count
            ages += 1
            scores = change_calibration.absolute_thresholds**2 * ages
            pair = tuple(sorted(np.argsort(-scores, kind="stable")[:2].tolist()))
            ages[list(pair)] = 0
        elif selector in SLOW_ROLE_CANDIDATES:
            pair = calendar[_group_key(evaluation.timestamps_gmt[index].month, selector)]
        else:
            scores = label.severity[index]
            pair = tuple(sorted(np.argsort(-scores, kind="stable")[:2].tolist()))
        selected.append(pair)
        previous_index = index
    selected_tuple = tuple(selected)
    per_node = np.zeros(count, dtype=np.int64)
    for pair in selected_tuple:
        per_node[list(pair)] += 1
    mean_dwell, max_dwell = _dwell(selected_tuple)
    digest = hashlib.sha256()
    digest.update(change_calibration.sha256.encode())
    digest.update(selector.encode())
    digest.update(json.dumps(indices, separators=(",", ":")).encode())
    digest.update(json.dumps(selected_tuple, separators=(",", ":")).encode())
    steps = len(indices)
    return SentinelActionTrace(
        evaluation.deployment,
        evaluation.year,
        selector,
        change_calibration.sha256,
        indices,
        selected_tuple,
        2 * steps,
        count * steps,
        (count if selector == FAST_COORDINATION_CEILING else 2) * steps,
        sum(left != right for left, right in zip(selected_tuple, selected_tuple[1:])),
        mean_dwell,
        max_dwell,
        tuple(per_node.tolist()),
        selector == FAST_COORDINATION_CEILING,
        selector == FAST_COORDINATION_CEILING,
        False,
        digest.hexdigest(),
    )


@dataclass(frozen=True)
class SentinelDetection:
    action: SentinelActionTrace
    detector: str
    detector_calibration_sha256: str
    scores: np.ndarray
    extent_predictions: np.ndarray
    threshold: float

    def __post_init__(self) -> None:
        steps = len(self.action.decision_indices)
        if (
            self.detector not in DETECTORS
            or self.scores.shape != (steps,)
            or self.extent_predictions.shape != (steps,)
            or self.scores.flags.writeable
            or self.extent_predictions.flags.writeable
            or np.any(~np.isfinite(self.scores))
            or np.any(~np.isfinite(self.extent_predictions))
            or not np.isfinite(self.threshold)
            or len(self.detector_calibration_sha256) != 64
        ):
            raise ValueError("invalid EPA sentinel detection")


def detect_sentinel_events(
    label: LabelData,
    action: SentinelActionTrace,
    calibration: SentinelDetectorCalibration,
    detector: str,
) -> SentinelDetection:
    if (
        detector not in DETECTORS
        or action.deployment != calibration.deployment
        or action.change_calibration_sha256 != calibration.change_calibration_sha256
    ):
        raise ValueError("EPA sentinel detector is not bound to action")
    maxima, minima = [], []
    for index, pair in zip(action.decision_indices, action.selected):
        values = label.severity[index, list(pair)]
        if not np.isfinite(values).all():
            raise ValueError("EPA sentinel action read an unavailable severity")
        maxima.append(float(np.max(values)))
        minima.append(float(np.min(values)))
    maximum = np.asarray(maxima)
    minimum = np.asarray(minima)
    features = _features(maximum, minimum, calibration.severity_clip)
    if detector == "direct_max_alert":
        scores = maximum
    elif detector == "direct_min_confirmation":
        scores = minimum
    else:
        scores = _sigmoid(features @ calibration.logistic_coefficients)
    extent = np.clip(
        features @ calibration.extent_coefficients, 0.0, len(action.per_node_reports)
    )
    return SentinelDetection(
        action,
        detector,
        calibration.sha256,
        _readonly(scores),
        _readonly(extent),
        calibration.threshold(detector),
    )


__all__ = [
    "CONTROLS", "DETECTORS", "FAST_COORDINATION_CEILING", "SELECTORS",
    "SLOW_ROLE_CANDIDATES", "SentinelActionTrace", "SentinelDetection",
    "SentinelDetectorCalibration", "build_sentinel_action", "detect_sentinel_events",
    "fit_calendar_pairs", "fit_detector_calibration", "full_onset_risk",
]
