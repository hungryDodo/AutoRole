"""Fit-only next-cut persistence hazards for Beijing active sensing."""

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
from autorole.data.beijing_pm25_event import interval_indices
from autorole.data.beijing_pm25_state_space import ForecastModel


HAZARD_MODES = ("severity_only", "severity_run")
PROBABILITY_CUTOFF = 0.5
RUN_CAP = 4


@dataclass(frozen=True)
class PersistenceHazardModel:
    mode: str
    coefficients: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    ridge: float
    probability_cutoff: float
    fit_examples: int
    fit_positive_fraction: float
    fit_auc: float
    fit_brier: float
    sha256: str

    def __post_init__(self) -> None:
        width = 1 if self.mode == "severity_only" else 2
        numeric = self.coefficients + self.feature_mean + self.feature_scale
        if (
            self.mode not in HAZARD_MODES
            or len(self.coefficients) != width + 1
            or len(self.feature_mean) != width
            or len(self.feature_scale) != width
            or not all(math.isfinite(value) for value in numeric)
            or any(value <= 0 for value in self.feature_scale)
            or self.ridge <= 0
            or self.probability_cutoff != PROBABILITY_CUTOFF
            or self.fit_examples < 100
            or not 0 < self.fit_positive_fraction < 1
            or not 0.5 <= self.fit_auc <= 1
            or not 0 <= self.fit_brier <= 1
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid Beijing persistence hazard model")

    def probability(self, severity_ratio: float, prior_run: int) -> float:
        if not math.isfinite(severity_ratio) or severity_ratio < 1 or prior_run < 0:
            raise ValueError("hazard features are outside the fitted event domain")
        raw = [math.log(severity_ratio)]
        if self.mode == "severity_run":
            raw.append(float(min(prior_run, RUN_CAP)))
        standardized = [
            (value - mean) / scale
            for value, mean, scale in zip(raw, self.feature_mean, self.feature_scale)
        ]
        logit = self.coefficients[0] + sum(
            weight * value for weight, value in zip(self.coefficients[1:], standardized)
        )
        return 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))


@dataclass(frozen=True)
class HazardActionTrace:
    policy: str
    kind: str
    threshold_scale: float
    steps: tuple[ActiveStep, ...]
    action_sha256: str
    hazard_model_sha256: str
    hazard_decisions: int
    wake_decisions: int
    mean_hazard_probability: float
    admission_eligible: bool = True

    def __post_init__(self) -> None:
        if (
            self.policy not in ("hazard_severity_p50", "hazard_severity_run_p50")
            or self.kind != "event"
            or not math.isfinite(self.threshold_scale)
            or self.threshold_scale <= 0
            or len(self.steps) < 2
            or len(self.hazard_model_sha256) != 64
            or self.hazard_decisions < self.wake_decisions
            or self.hazard_decisions < 0
            or not 0 <= self.mean_hazard_probability <= 1
            or not self.admission_eligible
        ):
            raise ValueError("invalid Beijing hazard action trace")


@dataclass(frozen=True)
class PersistenceOracleTrace:
    policy: str
    kind: str
    threshold_scale: float
    steps: tuple[ActiveStep, ...]
    action_sha256: str
    source_action_sha256: str
    privileged: bool = True
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        if (
            self.policy != "future_next_report_oracle"
            or self.kind != "event"
            or not math.isfinite(self.threshold_scale)
            or self.threshold_scale <= 0
            or len(self.steps) < 2
            or len(self.action_sha256) != 64
            or len(self.source_action_sha256) != 64
            or not self.privileged
            or self.admission_eligible
        ):
            raise ValueError("invalid Beijing persistence oracle trace")


def _auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    order = np.argsort(probabilities, kind="stable")
    ranks = np.empty(len(order), dtype=float)
    position = 0
    while position < len(order):
        stop = position + 1
        while (
            stop < len(order)
            and probabilities[order[stop]] == probabilities[order[position]]
        ):
            stop += 1
        ranks[order[position:stop]] = (position + 1 + stop) / 2.0
        position = stop
    positive = labels == 1
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    if not n_positive or not n_negative:
        raise ValueError("hazard fit needs both label classes")
    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )


def _fit_records(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    source_actions,
) -> tuple[np.ndarray, np.ndarray]:
    if (
        getattr(source_actions, "policy", None) != "local_burst1"
        or getattr(source_actions, "kind", None) != "event"
        or not getattr(source_actions, "admission_eligible", False)
    ):
        raise ValueError("hazard fitting requires a legal local-burst1 trace")
    threshold = trigger.thresholds[0.25] * float(source_actions.threshold_scale)
    cache = np.full(12, np.nan)
    prior_run = np.zeros(12, dtype=np.int64)
    features: list[tuple[float, float]] = []
    labels: list[int] = []
    for position, step in enumerate(source_actions.steps[:-1]):
        if step.position != position:
            raise ValueError("hazard fit source action is not contiguous")
        current = trace.values[step.current_index]
        next_measurements = set(source_actions.steps[position + 1].measurements)
        for node in step.measurements:
            if position and math.isfinite(cache[node]):
                center = cache[node] * trigger.weight + trigger.bias
                score = (current[node] - center) ** 2 / trigger.residual_variance
                severity = max(float(score / threshold), 1.0)
                features.append((math.log(severity), float(min(prior_run[node], RUN_CAP))))
                labels.append(int(node in next_measurements))
            prior_run[node] += 1
        absent = set(range(12)) - set(step.measurements)
        if absent:
            prior_run[list(absent)] = 0
        if step.measurements:
            selected = np.asarray(step.measurements, dtype=np.int64)
            cache[selected] = current[selected]
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def fit_persistence_hazard(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    source_actions,
    *,
    mode: str,
    ridge: float = 0.01,
) -> PersistenceHazardModel:
    if mode not in HAZARD_MODES or ridge <= 0:
        raise ValueError("invalid persistence hazard fit request")
    full_features, labels = _fit_records(trace, trigger, source_actions)
    features = full_features[:, :1] if mode == "severity_only" else full_features
    means, scales = features.mean(axis=0), features.std(axis=0)
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("hazard fit features are degenerate")
    standardized = (features - means) / scales
    design = np.column_stack((np.ones(len(standardized)), standardized))
    coefficients = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    for _ in range(50):
        logits = np.clip(design @ coefficients, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        weights = probabilities * (1.0 - probabilities)
        hessian = design.T @ (design * weights[:, None]) + penalty
        gradient = design.T @ (probabilities - labels) + penalty @ coefficients
        update = np.linalg.solve(hessian, gradient)
        coefficients -= update
        if float(np.max(np.abs(update))) < 1.0e-10:
            break
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(design @ coefficients, -30.0, 30.0)))
    public = {
        "schema": "autorole.beijing_pm25.persistence_hazard.v1",
        "mode": mode,
        "coefficients": coefficients.tolist(),
        "feature_mean": means.tolist(),
        "feature_scale": scales.tolist(),
        "ridge": ridge,
        "probability_cutoff": PROBABILITY_CUTOFF,
        "fit_examples": len(labels),
        "fit_positive_fraction": float(labels.mean()),
        "fit_auc": _auc(labels, probabilities),
        "fit_brier": float(np.mean((probabilities - labels) ** 2)),
    }
    raw = json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return PersistenceHazardModel(
        mode, tuple(map(float, coefficients)), tuple(map(float, means)),
        tuple(map(float, scales)), float(ridge), PROBABILITY_CUTOFF, len(labels),
        float(labels.mean()), public["fit_auc"], public["fit_brier"],
        hashlib.sha256(raw).hexdigest(),
    )


def _action_digest(
    policy: str, scale: float, model_sha256: str, steps: Sequence[ActiveStep],
) -> str:
    payload = {
        "schema": "autorole.beijing_pm25.persistence_hazard_action.v1",
        "policy": policy,
        "threshold_scale": scale,
        "hazard_model_sha256": model_sha256,
        "steps": [step.__dict__ for step in steps],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def freeze_hazard_actions(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    model: PersistenceHazardModel,
    start: datetime,
    stop: datetime,
    *,
    threshold_scale: float,
) -> HazardActionTrace:
    if not math.isfinite(threshold_scale) or threshold_scale <= 0:
        raise ValueError("invalid hazard action threshold")
    indices = interval_indices(trace, start, stop)
    threshold = trigger.thresholds[0.25] * threshold_scale
    cache = np.full(12, np.nan)
    lease = np.zeros(12, dtype=np.int64)
    prior_run = np.zeros(12, dtype=np.int64)
    rows, probabilities = [], []
    wake_decisions = 0
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        if position == 0:
            active = tuple(range(12))
        else:
            scheduled = {node for node in range(12) if (position + node) % 4 == 0}
            active = tuple(sorted(scheduled | set(map(int, np.flatnonzero(lease > 0)))))
        observed, current = trace.observed[current_index], trace.values[current_index]
        available = tuple(node for node in active if observed[node])
        statuses = tuple(node for node in active if not observed[node])
        measurements, silent = [], []
        decision_probability: dict[int, float] = {}
        for node in available:
            if position == 0 or not math.isfinite(cache[node]):
                measurements.append(node)
                continue
            center = cache[node] * trigger.weight + trigger.bias
            score = (current[node] - center) ** 2 / trigger.residual_variance
            if score >= threshold:
                measurements.append(node)
                probability = model.probability(float(score / threshold), int(prior_run[node]))
                decision_probability[node] = probability
                probabilities.append(probability)
            else:
                silent.append(node)
        rows.append(ActiveStep(
            position, int(current_index), int(target_index), active,
            tuple(measurements), statuses, tuple(silent), False,
        ))
        lease = np.maximum(lease - 1, 0)
        for node, probability in decision_probability.items():
            if probability >= model.probability_cutoff:
                lease[node] = 1
                wake_decisions += 1
        absent = set(range(12)) - set(measurements)
        if absent:
            prior_run[list(absent)] = 0
        for node in measurements:
            prior_run[node] += 1
        if measurements:
            selected = np.asarray(measurements, dtype=np.int64)
            cache[selected] = current[selected]
    frozen = tuple(rows)
    policy = "hazard_severity_p50" if model.mode == "severity_only" else "hazard_severity_run_p50"
    return HazardActionTrace(
        policy, "event", float(threshold_scale), frozen,
        _action_digest(policy, float(threshold_scale), model.sha256, frozen), model.sha256,
        len(probabilities), wake_decisions,
        float(np.mean(probabilities)) if probabilities else 0.0,
    )


def freeze_future_next_report_oracle(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    source_actions,
) -> PersistenceOracleTrace:
    """Keep only fixed-burst wakes whose current sample will really report.

    The current measurement set is consulted before constructing the active
    roster, so this is an explicitly privileged action-space ceiling.
    """

    if (
        getattr(source_actions, "policy", None) != "local_burst1"
        or getattr(source_actions, "kind", None) != "event"
        or not getattr(source_actions, "admission_eligible", False)
        or len(getattr(source_actions, "action_sha256", "")) != 64
    ):
        raise ValueError("future-report oracle requires a legal local-burst1 trace")
    threshold = trigger.thresholds[0.25] * float(source_actions.threshold_scale)
    cache = np.full(12, np.nan)
    rows = []
    for position, source in enumerate(source_actions.steps):
        if source.position != position:
            raise ValueError("future-report oracle source trace is not contiguous")
        if position == 0:
            active = tuple(range(12))
        else:
            periodic = {node for node in range(12) if (position + node) % 4 == 0}
            active = tuple(sorted(periodic | set(source.measurements)))
        observed, current = trace.observed[source.current_index], trace.values[source.current_index]
        available = tuple(node for node in active if observed[node])
        statuses = tuple(node for node in active if not observed[node])
        measurements, silent = [], []
        for node in available:
            if position == 0 or not math.isfinite(cache[node]):
                measurements.append(node)
                continue
            center = cache[node] * trigger.weight + trigger.bias
            score = (current[node] - center) ** 2 / trigger.residual_variance
            (measurements if score >= threshold else silent).append(node)
        row = ActiveStep(
            position, source.current_index, source.target_index, active,
            tuple(measurements), statuses, tuple(silent), False,
        )
        if row.measurements != source.measurements:
            raise AssertionError("future-report oracle did not preserve fixed-burst reports")
        rows.append(row)
        if measurements:
            selected = np.asarray(measurements, dtype=np.int64)
            cache[selected] = current[selected]
    frozen = tuple(rows)
    policy = "future_next_report_oracle"
    digest = _action_digest(
        policy, float(source_actions.threshold_scale), source_actions.action_sha256, frozen,
    )
    return PersistenceOracleTrace(
        policy, "event", float(source_actions.threshold_scale), frozen,
        digest, source_actions.action_sha256,
    )


def run_hazard_arm(
    trace: BeijingPM25Trace,
    forecast: ForecastModel,
    trigger: SharedTrigger,
    actions: HazardActionTrace,
    condition: AccessCondition,
    decoder: str,
    *,
    transport_seed: int,
    outcome_namespace: str,
) -> tuple[dict[str, object], list[float]]:
    row, days = run_active_access_arm(
        trace, forecast, trigger, actions, condition, decoder,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
    )
    row.update({
        "hazard_model_sha256": actions.hazard_model_sha256,
        "hazard_decisions": actions.hazard_decisions,
        "wake_decisions": actions.wake_decisions,
        "mean_hazard_probability": actions.mean_hazard_probability,
        "admission_eligible": bool(row["admission_eligible"]) and actions.admission_eligible,
    })
    return row, days


def run_persistence_oracle_arm(
    trace: BeijingPM25Trace,
    forecast: ForecastModel,
    trigger: SharedTrigger,
    actions: PersistenceOracleTrace,
    condition: AccessCondition,
    decoder: str,
    *,
    transport_seed: int,
    outcome_namespace: str,
) -> tuple[dict[str, object], list[float]]:
    row, days = run_active_access_arm(
        trace, forecast, trigger, actions, condition, decoder,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
    )
    row.update({
        "source_action_sha256": actions.source_action_sha256,
        "privileged": True,
        "admission_eligible": False,
    })
    return row, days


__all__ = [
    "HAZARD_MODES", "PROBABILITY_CUTOFF", "RUN_CAP", "HazardActionTrace",
    "PersistenceHazardModel", "PersistenceOracleTrace", "fit_persistence_hazard",
    "freeze_future_next_report_oracle", "freeze_hazard_actions", "run_hazard_arm",
    "run_persistence_oracle_arm",
]
