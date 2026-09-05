"""Fit-only contextual and task-value-weighted Beijing wake triggers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import SharedTrigger
from autorole.data.beijing_pm25_active_access import (
    AccessCondition,
    ActiveStep,
    run_active_access_arm,
)
from autorole.data.beijing_pm25_event import _update_full, interval_indices
from autorole.data.beijing_pm25_persistence_hazard import _auc
from autorole.data.beijing_pm25_state_space import ForecastModel


MODEL_MODES = ("contextual_report", "task_value_weighted")
FEATURE_NAMES = (
    "log_event_severity", "signed_sqrt_event_severity", "prior_report_run",
    "intervening_nonreport_age", "current_normalized_pm25", "last_reported_normalized_pm25",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
    *(f"station_{node}" for node in range(11)),
)
RUN_CAP = 4
AGE_CAP = 24
VALUE_WEIGHT_CAP = 10.0
CALIBRATION_BLOCK_STEPS = 24 * 28


@dataclass(frozen=True)
class WakeValueModel:
    mode: str
    coefficients: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    ridge: float
    fit_examples: int
    fit_positive_fraction: float
    fit_auc: float
    fit_brier: float
    positive_value_median: float
    mean_positive_weight: float
    fit_task_value_positive_fraction: float
    positive_label_nonpositive_value_fraction: float
    sha256: str

    def __post_init__(self) -> None:
        numeric = self.coefficients + self.feature_mean + self.feature_scale
        if (
            self.mode not in MODEL_MODES
            or len(self.coefficients) != len(FEATURE_NAMES) + 1
            or len(self.feature_mean) != len(FEATURE_NAMES)
            or len(self.feature_scale) != len(FEATURE_NAMES)
            or not all(math.isfinite(value) for value in numeric)
            or any(value <= 0 for value in self.feature_scale)
            or self.ridge <= 0
            or self.fit_examples < 100
            or not 0 < self.fit_positive_fraction < 1
            or not 0.5 <= self.fit_auc <= 1
            or not 0 <= self.fit_brier <= 1
            or self.positive_value_median <= 0
            or self.mean_positive_weight < 1
            or not 0 <= self.fit_task_value_positive_fraction <= 1
            or not 0 <= self.positive_label_nonpositive_value_fraction <= 1
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid Beijing wake-value model")

    def score(self, features: Sequence[float]) -> float:
        if len(features) != len(FEATURE_NAMES) or not all(
            math.isfinite(value) for value in features
        ):
            raise ValueError("invalid Beijing wake-value features")
        standardized = [
            (value - mean) / scale
            for value, mean, scale in zip(features, self.feature_mean, self.feature_scale)
        ]
        logit = self.coefficients[0] + sum(
            weight * value for weight, value in zip(self.coefficients[1:], standardized)
        )
        return 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))


@dataclass(frozen=True)
class WakeCalibration:
    mode: str
    cutoff: float
    sensing_ratio_cap: float
    overall_fit_sensing_ratio: float
    maximum_block_sensing_ratio: float
    minimum_block_sensing_ratio: float
    block_steps: int
    candidate_cutoffs: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.mode not in MODEL_MODES
            or not 0 <= self.cutoff <= 1
            or not 0 < self.sensing_ratio_cap < 1
            or not 0 < self.overall_fit_sensing_ratio <= self.sensing_ratio_cap
            or not 0 < self.minimum_block_sensing_ratio
            <= self.maximum_block_sensing_ratio <= self.sensing_ratio_cap
            or self.block_steps < 2
            or self.candidate_cutoffs < 2
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid Beijing wake calibration")


@dataclass(frozen=True)
class WakeActionTrace:
    policy: str
    kind: str
    threshold_scale: float
    steps: tuple[ActiveStep, ...]
    action_sha256: str
    wake_model_sha256: str
    wake_cutoff: float
    scored_reports: int
    extra_wakes: int
    admission_eligible: bool = True

    def __post_init__(self) -> None:
        if (
            self.policy not in ("contextual_report_wake", "task_value_weighted_wake")
            or self.kind != "event"
            or not math.isfinite(self.threshold_scale)
            or self.threshold_scale <= 0
            or len(self.steps) < 2
            or len(self.action_sha256) != 64
            or len(self.wake_model_sha256) != 64
            or not 0 <= self.wake_cutoff <= 1
            or self.scored_reports < self.extra_wakes
            or self.scored_reports < 0
            or not self.admission_eligible
        ):
            raise ValueError("invalid Beijing wake action trace")


def _feature(
    node: int, current: np.ndarray, cache: np.ndarray, report_run: np.ndarray,
    nonreport_age: np.ndarray, timestamp, trigger: SharedTrigger, event_threshold: float,
) -> tuple[float, ...]:
    center = cache[node] * trigger.weight + trigger.bias
    delta = float(current[node] - center)
    severity = max(delta * delta / trigger.residual_variance / event_threshold, 1.0)
    hour = timestamp.hour + timestamp.minute / 60.0
    day = timestamp.timetuple().tm_yday
    stations = [0.0] * 11
    if node < 11:
        stations[node] = 1.0
    return (
        math.log(severity), math.copysign(math.sqrt(severity), delta),
        float(min(int(report_run[node]), RUN_CAP)),
        float(min(int(nonreport_age[node]), AGE_CAP)),
        float(current[node]), float(cache[node]),
        math.sin(2.0 * math.pi * hour / 24.0), math.cos(2.0 * math.pi * hour / 24.0),
        math.sin(2.0 * math.pi * day / 365.25), math.cos(2.0 * math.pi * day / 365.25),
        *stations,
    )


def _task_marginals(
    trace: BeijingPM25Trace, forecast: ForecastModel, source_actions,
) -> dict[tuple[int, int], float]:
    state, covariance = np.zeros(12), np.eye(12)
    result: dict[tuple[int, int], float] = {}
    for position, step in enumerate(source_actions.steps):
        current, target = trace.values[step.current_index], trace.values[step.target_index]
        mask = trace.observed[step.target_index]
        prior = forecast.predict(state)
        prior_covariance = forecast.weights.T @ covariance @ forecast.weights + forecast.process_covariance
        nodes = np.asarray(step.measurements, dtype=np.int64)
        state_after, covariance_after = _update_full(
            prior, prior_covariance, nodes, current[nodes], forecast.measurement_variance[nodes],
        )
        full = forecast.predict(state_after)
        full_sse = float(((full[mask] - target[mask]) ** 2).sum())
        for node in step.measurements:
            others = np.asarray([value for value in step.measurements if value != node], dtype=np.int64)
            without, _ = _update_full(
                prior, prior_covariance, others, current[others],
                forecast.measurement_variance[others],
            )
            prediction = forecast.predict(without)
            result[(position, node)] = float(
                ((prediction[mask] - target[mask]) ** 2).sum() - full_sse
            )
        state, covariance = state_after, covariance_after
    return result


def _records(
    trace: BeijingPM25Trace, trigger: SharedTrigger, source_actions,
    marginals: dict[tuple[int, int], float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        getattr(source_actions, "policy", None) != "local_burst1"
        or getattr(source_actions, "kind", None) != "event"
        or not getattr(source_actions, "admission_eligible", False)
    ):
        raise ValueError("wake-value fitting requires a legal local-burst1 trace")
    event_threshold = trigger.thresholds[0.25] * float(source_actions.threshold_scale)
    cache = np.full(12, np.nan)
    report_run = np.zeros(12, dtype=np.int64)
    nonreport_age = np.full(12, AGE_CAP, dtype=np.int64)
    features, labels, values = [], [], []
    for position, step in enumerate(source_actions.steps[:-1]):
        if step.position != position:
            raise ValueError("wake-value source action is not contiguous")
        current = trace.values[step.current_index]
        next_measurements = set(source_actions.steps[position + 1].measurements)
        for node in step.measurements:
            if position and math.isfinite(cache[node]):
                features.append(_feature(
                    node, current, cache, report_run, nonreport_age,
                    trace.timestamps[step.current_index], trigger, event_threshold,
                ))
                labels.append(float(node in next_measurements))
                values.append(max(0.0, (marginals or {}).get((position + 1, node), 0.0)))
        nonreport_age = np.minimum(nonreport_age + 1, AGE_CAP)
        absent = set(range(12)) - set(step.measurements)
        if absent:
            report_run[list(absent)] = 0
        for node in step.measurements:
            report_run[node] += 1
            nonreport_age[node] = 0
        if step.measurements:
            selected = np.asarray(step.measurements, dtype=np.int64)
            cache[selected] = current[selected]
    return np.asarray(features), np.asarray(labels), np.asarray(values)


def _fit_logistic(design: np.ndarray, labels: np.ndarray, weights: np.ndarray, ridge: float) -> np.ndarray:
    coefficients = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    for _ in range(60):
        logits = np.clip(design @ coefficients, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        curvature = probabilities * (1.0 - probabilities) * weights
        hessian = design.T @ (design * curvature[:, None]) + penalty
        gradient = design.T @ ((probabilities - labels) * weights) + penalty @ coefficients
        update = np.linalg.solve(hessian, gradient)
        coefficients -= update
        if float(np.max(np.abs(update))) < 1.0e-9:
            break
    return coefficients


def fit_wake_value_model(
    trace: BeijingPM25Trace, trigger: SharedTrigger, forecast: ForecastModel,
    source_actions, *, mode: str, ridge: float = 0.05,
) -> WakeValueModel:
    if mode not in MODEL_MODES or ridge <= 0:
        raise ValueError("invalid wake-value fit request")
    marginals = _task_marginals(trace, forecast, source_actions)
    features, labels, values = _records(trace, trigger, source_actions, marginals)
    means, scales = features.mean(axis=0), features.std(axis=0)
    scales[scales < 1.0e-9] = 1.0
    design = np.column_stack((np.ones(len(features)), (features - means) / scales))
    positive_values = values[(labels == 1) & (values > 0)]
    if not len(positive_values):
        raise ValueError("wake-value fit has no positive task marginals")
    median = float(np.median(positive_values))
    weights = np.ones(len(labels))
    if mode == "task_value_weighted":
        positive = labels == 1
        weights[positive] = 1.0 + np.minimum(values[positive] / median, VALUE_WEIGHT_CAP)
    coefficients = _fit_logistic(design, labels, weights, ridge)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(design @ coefficients, -30.0, 30.0)))
    public = {
        "schema": "autorole.beijing_pm25.wake_value_model.v1",
        "mode": mode,
        "feature_names": FEATURE_NAMES,
        "coefficients": coefficients.tolist(),
        "feature_mean": means.tolist(),
        "feature_scale": scales.tolist(),
        "ridge": ridge,
        "fit_examples": len(labels),
        "fit_positive_fraction": float(labels.mean()),
        "fit_auc": _auc(labels, probabilities),
        "fit_brier": float(np.mean((probabilities - labels) ** 2)),
        "positive_value_median": median,
        "mean_positive_weight": float(weights[labels == 1].mean()),
        "fit_task_value_positive_fraction": float(np.mean(values > 0)),
        "positive_label_nonpositive_value_fraction": float(
            np.mean(values[labels == 1] <= 0)
        ),
    }
    raw = json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return WakeValueModel(
        mode, tuple(map(float, coefficients)), tuple(map(float, means)),
        tuple(map(float, scales)), float(ridge), len(labels), float(labels.mean()),
        public["fit_auc"], public["fit_brier"], median,
        public["mean_positive_weight"], public["fit_task_value_positive_fraction"],
        public["positive_label_nonpositive_value_fraction"], hashlib.sha256(raw).hexdigest(),
    )


def _digest(policy: str, scale: float, model: WakeValueModel, cutoff: float, steps) -> str:
    public = {
        "schema": "autorole.beijing_pm25.wake_value_action.v1",
        "policy": policy,
        "threshold_scale": scale,
        "wake_model_sha256": model.sha256,
        "wake_cutoff": cutoff,
        "steps": [step.__dict__ for step in steps],
    }
    raw = json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def freeze_wake_value_actions(
    trace: BeijingPM25Trace, trigger: SharedTrigger, model: WakeValueModel,
    start: datetime, stop: datetime, *, threshold_scale: float, wake_cutoff: float,
) -> WakeActionTrace:
    if threshold_scale <= 0 or not 0 <= wake_cutoff <= 1:
        raise ValueError("invalid wake-value action request")
    indices = interval_indices(trace, start, stop)
    event_threshold = trigger.thresholds[0.25] * threshold_scale
    cache = np.full(12, np.nan)
    lease = np.zeros(12, dtype=np.int64)
    report_run = np.zeros(12, dtype=np.int64)
    nonreport_age = np.full(12, AGE_CAP, dtype=np.int64)
    rows, scored, wakes = [], 0, 0
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        periodic = {node for node in range(12) if (position + node) % 4 == 0}
        active = tuple(range(12)) if position == 0 else tuple(
            sorted(periodic | {int(node) for node in np.flatnonzero(lease > 0)})
        )
        observed, current = trace.observed[current_index], trace.values[current_index]
        available = tuple(node for node in active if observed[node])
        statuses = tuple(node for node in active if not observed[node])
        measurements, silent, score_rows = [], [], []
        for node in available:
            if position == 0 or not math.isfinite(cache[node]):
                measurements.append(node)
                continue
            center = cache[node] * trigger.weight + trigger.bias
            event_score = (current[node] - center) ** 2 / trigger.residual_variance
            if event_score >= event_threshold:
                measurements.append(node)
                score_rows.append((node, model.score(_feature(
                    node, current, cache, report_run, nonreport_age,
                    trace.timestamps[current_index], trigger, event_threshold,
                ))))
            else:
                silent.append(node)
        rows.append(ActiveStep(
            position, int(current_index), int(target_index), active,
            tuple(measurements), statuses, tuple(silent), False,
        ))
        lease = np.maximum(lease - 1, 0)
        for node, score in score_rows:
            scored += 1
            if score >= wake_cutoff:
                lease[node] = 1
                wakes += 1
        nonreport_age = np.minimum(nonreport_age + 1, AGE_CAP)
        absent = set(range(12)) - set(measurements)
        if absent:
            report_run[list(absent)] = 0
        for node in measurements:
            report_run[node] += 1
            nonreport_age[node] = 0
        if measurements:
            selected = np.asarray(measurements, dtype=np.int64)
            cache[selected] = current[selected]
    frozen = tuple(rows)
    policy = "contextual_report_wake" if model.mode == "contextual_report" else "task_value_weighted_wake"
    return WakeActionTrace(
        policy, "event", float(threshold_scale), frozen,
        _digest(policy, float(threshold_scale), model, float(wake_cutoff), frozen),
        model.sha256, float(wake_cutoff), scored, wakes,
    )


def _sensing_ratios(candidate: WakeActionTrace, reference, block_steps: int) -> tuple[float, ...]:
    candidate_rows = [len(step.active) for step in candidate.steps[1:]]
    reference_rows = [len(step.active) for step in reference.steps[1:]]
    if (
        len(candidate_rows) != len(reference_rows)
        or block_steps < 2
        or any(
            (left.position, left.current_index, left.target_index)
            != (right.position, right.current_index, right.target_index)
            for left, right in zip(candidate.steps, reference.steps)
        )
    ):
        raise ValueError("wake calibration traces are not paired")
    return tuple(
        sum(candidate_rows[start:start + block_steps])
        / sum(reference_rows[start:start + block_steps])
        for start in range(0, len(candidate_rows), block_steps)
    )


def fit_robust_wake_cutoff(
    trace: BeijingPM25Trace, trigger: SharedTrigger, model: WakeValueModel,
    source_actions, start: datetime, stop: datetime, *, threshold_scale: float,
    sensing_ratio_cap: float = 0.85, block_steps: int = CALIBRATION_BLOCK_STEPS,
    quantile_count: int = 100,
) -> tuple[WakeCalibration, WakeActionTrace]:
    if not 0 < sensing_ratio_cap < 1 or quantile_count < 10:
        raise ValueError("invalid wake calibration request")
    features, _, _ = _records(trace, trigger, source_actions)
    scores = np.asarray([model.score(row) for row in features])
    cutoffs = tuple(sorted({
        *map(float, np.quantile(scores, np.linspace(0.05, 0.99, quantile_count))),
        1.0,
    }))
    candidates = []
    for cutoff in cutoffs:
        action = freeze_wake_value_actions(
            trace, trigger, model, start, stop,
            threshold_scale=threshold_scale, wake_cutoff=cutoff,
        )
        ratios = _sensing_ratios(action, source_actions, block_steps)
        overall = sum(len(step.active) for step in action.steps[1:]) / sum(
            len(step.active) for step in source_actions.steps[1:]
        )
        if max(ratios) <= sensing_ratio_cap:
            candidates.append((abs(overall - sensing_ratio_cap), cutoff, overall, ratios, action))
    if not candidates:
        raise ValueError("no wake cutoff satisfies the fit-only block sensing cap")
    _, cutoff, overall, ratios, action = min(candidates, key=lambda row: (row[0], row[1]))
    calibration = WakeCalibration(
        model.mode, cutoff, sensing_ratio_cap, overall, max(ratios), min(ratios),
        block_steps, len(cutoffs), action.action_sha256,
    )
    return calibration, action


def run_wake_value_arm(
    trace: BeijingPM25Trace, forecast: ForecastModel, trigger: SharedTrigger,
    actions: WakeActionTrace, condition: AccessCondition, decoder: str, *,
    transport_seed: int, outcome_namespace: str,
) -> tuple[dict[str, object], list[float]]:
    row, days = run_active_access_arm(
        trace, forecast, trigger, actions, condition, decoder,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
    )
    row.update({
        "wake_model_sha256": actions.wake_model_sha256,
        "wake_cutoff": actions.wake_cutoff,
        "scored_reports": actions.scored_reports,
        "extra_wakes": actions.extra_wakes,
        "admission_eligible": bool(row["admission_eligible"]) and actions.admission_eligible,
    })
    return row, days


__all__ = [
    "AGE_CAP", "CALIBRATION_BLOCK_STEPS", "FEATURE_NAMES", "MODEL_MODES", "RUN_CAP",
    "VALUE_WEIGHT_CAP", "WakeActionTrace", "WakeCalibration", "WakeValueModel",
    "fit_robust_wake_cutoff", "fit_wake_value_model", "freeze_wake_value_actions",
    "run_wake_value_arm",
]
