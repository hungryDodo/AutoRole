"""Small deterministic models and metrics for FoG-STAR expert routing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import NODE_NAMES
from autorole.train.fogstar_event_features import FogStarWindows
from autorole.train.fogstar_event_opportunity import (
    RidgeLogisticModel, _sigmoid, _subject_weights,
)


@dataclass(frozen=True)
class WeightedLogistic:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    iterations: int
    converged: bool

    def predict(self, features: np.ndarray) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("FoG-STAR correctness-model feature shape changed")
        design = np.concatenate((
            (features.astype(np.float64) - self.mean) / self.scale,
            np.ones((len(features), 1), dtype=np.float64),
        ), axis=1)
        logits = design @ self.coefficients
        result = np.empty_like(logits)
        positive = logits >= 0
        result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exponential = np.exp(logits[~positive])
        result[~positive] = exponential / (1.0 + exponential)
        return np.clip(result, 1e-6, 0.999999)


def fit_stable_ridge_logistic(
    features: np.ndarray, labels: np.ndarray, subjects: np.ndarray, *,
    ridge: float, maximum_iterations: int, tolerance: float,
    armijo: float, minimum_step: float,
) -> RidgeLogisticModel:
    """Solve the parent's exact ridge-logistic objective with damped Newton steps."""
    if (
        features.ndim != 2 or labels.shape != (len(features),)
        or subjects.shape != (len(features),) or len(features) < 2
        or not np.all(np.isfinite(features)) or not np.all(np.isin(labels, (0, 1)))
        or len(np.unique(labels)) != 2 or ridge <= 0 or maximum_iterations < 1
        or tolerance <= 0 or not 0 < armijo < 1 or not 0 < minimum_step < 1
    ):
        raise ValueError("FoG-STAR stable rich-model inputs are invalid")
    values = features.astype(np.float64)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.concatenate(((values - mean) / scale, np.ones((len(values), 1))), axis=1)
    weights = _subject_weights(subjects)
    prevalence = float(np.average(labels, weights=weights))
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    coefficients[-1] = np.log(prevalence / (1.0 - prevalence))
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0

    def objective(candidate: np.ndarray) -> float:
        logits = design @ candidate
        return float(
            np.sum(weights * (np.logaddexp(0.0, logits) - labels * logits))
            + 0.5 * np.sum(penalty * np.square(candidate))
        )

    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        probabilities = _sigmoid(design @ coefficients)
        gradient = design.T @ (weights * (probabilities - labels)) + penalty * coefficients
        curvature = weights * np.maximum(probabilities * (1.0 - probabilities), 1e-12)
        hessian = design.T @ (curvature[:, None] * design)
        hessian[np.diag_indices_from(hessian)] += penalty
        step = np.linalg.solve(hessian, gradient)
        prior = objective(coefficients)
        predicted_reduction = float(gradient @ step)
        multiplier = 1.0
        while multiplier >= minimum_step:
            proposed = coefficients - multiplier * step
            if objective(proposed) <= prior - armijo * multiplier * predicted_reduction:
                break
            multiplier *= 0.5
        if multiplier < minimum_step:
            raise RuntimeError("FoG-STAR stable rich-model line search failed")
        coefficients = proposed
        if float(np.max(np.abs(multiplier * step))) <= tolerance:
            converged = True
            break
    if not converged or not np.all(np.isfinite(coefficients)):
        raise RuntimeError("FoG-STAR stable rich model did not converge")
    return RidgeLogisticModel(mean, scale, coefficients, iteration, True)


def fit_weighted_logistic(
    features: np.ndarray, labels: np.ndarray, weights: np.ndarray, *,
    ridge: float, maximum_iterations: int, tolerance: float,
) -> WeightedLogistic:
    if (
        features.ndim != 2 or features.shape[1] < 1
        or labels.shape != (len(features),) or weights.shape != (len(features),)
        or len(features) < 2 or not np.all(np.isfinite(features))
        or not np.all(np.isfinite(weights)) or np.any(weights <= 0)
        or not np.all(np.isin(labels, (0, 1))) or ridge <= 0
        or maximum_iterations < 1 or tolerance <= 0
    ):
        raise ValueError("FoG-STAR weighted logistic inputs are invalid")
    weights = weights.astype(np.float64) / float(np.mean(weights))
    values = features.astype(np.float64)
    mean = np.average(values, axis=0, weights=weights)
    variance = np.average(np.square(values - mean), axis=0, weights=weights)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.0
    prevalence = float(np.clip(np.average(labels, weights=weights), 1e-6, 0.999999))
    coefficients = np.zeros(features.shape[1] + 1, dtype=np.float64)
    coefficients[-1] = np.log(prevalence / (1.0 - prevalence))
    if len(np.unique(labels)) == 1:
        return WeightedLogistic(mean, scale, coefficients, 0, True)
    design = np.concatenate(((values - mean) / scale, np.ones((len(values), 1))), axis=1)
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0
    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        probabilities = WeightedLogistic(mean, scale, coefficients, 0, False).predict(values)
        gradient = design.T @ (weights * (probabilities - labels)) + penalty * coefficients
        curvature = weights * np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        hessian = design.T @ (curvature[:, None] * design)
        hessian[np.diag_indices_from(hessian)] += penalty
        step = np.linalg.solve(hessian, gradient)
        coefficients -= step
        if float(np.max(np.abs(step))) <= tolerance:
            converged = True
            break
    if not converged or not np.all(np.isfinite(coefficients)):
        raise RuntimeError("FoG-STAR weighted logistic did not converge")
    return WeightedLogistic(mean, scale, coefficients, iteration, True)


def fit_expert_models(
    features: np.ndarray, correctness: np.ndarray, weights: np.ndarray, *,
    ridge: float, maximum_iterations: int, tolerance: float,
) -> tuple[WeightedLogistic, ...]:
    if correctness.ndim != 2 or correctness.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR expert-correctness targets changed shape")
    if features.ndim not in (2, 3) or len(features) != len(correctness):
        raise ValueError("FoG-STAR expert-correctness features changed shape")
    if features.ndim == 3 and features.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR local expert features changed shape")
    return tuple(
        fit_weighted_logistic(
            features if features.ndim == 2 else features[:, node],
            correctness[:, node], weights, ridge=ridge,
            maximum_iterations=maximum_iterations, tolerance=tolerance,
        )
        for node in range(len(NODE_NAMES))
    )


def predict_expert_models(
    models: tuple[WeightedLogistic, ...], features: np.ndarray,
) -> np.ndarray:
    if len(models) != len(NODE_NAMES) or features.ndim not in (2, 3):
        raise ValueError("FoG-STAR expert model bundle changed")
    if features.ndim == 3 and features.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR local expert features changed shape")
    return np.stack([
        model.predict(features if features.ndim == 2 else features[:, node])
        for node, model in enumerate(models)
    ], axis=1)


def expert_models_sha256(models: tuple[WeightedLogistic, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([len(models)], dtype="<i8").tobytes())
    for model in models:
        digest.update(np.asarray([len(model.mean)], dtype="<i8").tobytes())
        for value in (model.mean, model.scale, model.coefficients):
            digest.update(np.asarray(value, dtype="<f8").tobytes())
    return digest.hexdigest()


def task_balanced_weights(labels: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    result = np.zeros(len(labels), dtype=np.float64)
    unique = np.unique(subjects)
    for subject in unique:
        subject_rows = subjects == subject
        classes = np.unique(labels[subject_rows])
        for label in classes:
            chosen = subject_rows & (labels == label)
            result[chosen] = 1.0 / (len(unique) * len(classes) * np.count_nonzero(chosen))
    return result / float(np.mean(result))


def choose_highest(
    scores: np.ndarray, available: np.ndarray, ranking: tuple[int, ...],
) -> np.ndarray:
    if scores.shape != available.shape or scores.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR router scores changed shape")
    actions = np.empty(len(scores), dtype=np.int8)
    rank = {node: position for position, node in enumerate(ranking)}
    for row in range(len(scores)):
        choices = [node for node in ranking if available[row, node]] or [ranking[0]]
        actions[row] = max(choices, key=lambda node: (scores[row, node], -rank[node]))
    return actions


def macro_error(
    labels: np.ndarray, predictions: np.ndarray, subjects: np.ndarray,
    thresholds: np.ndarray,
) -> float:
    decisions = predictions >= thresholds
    values = []
    for subject in np.unique(subjects):
        subject_rows = subjects == subject
        classes = []
        for label in np.unique(labels[subject_rows]):
            chosen = subject_rows & (labels == label)
            classes.append(float(np.mean(decisions[chosen] != label)))
        values.append(float(np.mean(classes)))
    return float(np.mean(values))


def _transition(
    labels: np.ndarray, decisions: np.ndarray, segments: np.ndarray,
) -> dict[str, Any]:
    false_alarm_starts = 0
    prior_segment: int | None = None
    prior_prediction = False
    prior_label = 0
    for label, decision, segment in zip(labels, decisions, segments, strict=True):
        if int(segment) != prior_segment:
            prior_prediction = False
            prior_label = 0
        if label == 0 and decision and (not prior_prediction or prior_label != 0):
            false_alarm_starts += 1
        prior_prediction = bool(decision)
        prior_label = int(label)
        prior_segment = int(segment)
    delays: list[float] = []
    censored = 0
    for segment in np.unique(segments):
        indices = np.flatnonzero(segments == segment)
        segment_labels = labels[indices]
        onsets = np.flatnonzero(
            (segment_labels == 1)
            & np.concatenate((np.asarray([True]), segment_labels[:-1] == 0))
        )
        for onset in onsets:
            stop = int(onset)
            while stop < len(indices) and segment_labels[stop] == 1:
                stop += 1
            detected = np.flatnonzero(decisions[indices[int(onset):stop]])
            if len(detected):
                delays.append(float(detected[0]) * 0.5)
            else:
                delays.append(float(stop - int(onset) + 1) * 0.5)
                censored += 1
    negative_minutes = float(np.count_nonzero(labels == 0) * 0.5 / 60.0)
    return {
        "fog_onsets": len(delays), "censored_onsets": censored,
        "mean_onset_delay_seconds_censored": float(np.mean(delays)) if delays else None,
        "false_alarm_starts": false_alarm_starts,
        "false_alarms_per_non_fog_minute": (
            false_alarm_starts / negative_minutes if negative_minutes else None
        ),
    }


def _mean_dwell(actions: np.ndarray, segments: np.ndarray) -> float:
    runs: list[int] = []
    current = 0
    prior = (-1, -1)
    for action, segment in zip(actions.tolist(), segments.tolist(), strict=True):
        if (segment, action) != prior:
            if current:
                runs.append(current)
            current = 1
        else:
            current += 1
        prior = (segment, action)
    if current:
        runs.append(current)
    return float(np.mean(runs))


def score_arm(
    name: str, windows: FogStarWindows, node_predictions: np.ndarray,
    thresholds: np.ndarray, actions: np.ndarray, work: Mapping[str, Any] | None,
    subject_roster: tuple[int, ...],
) -> dict[str, Any]:
    selected = node_predictions[np.arange(len(actions)), actions]
    decisions = selected >= thresholds
    per_subject = []
    for subject in subject_roster:
        chosen = windows.subjects == subject
        if not np.any(chosen):
            raise ValueError(f"FoG-STAR score is missing subject {subject}")
        per_subject.append({
            "subject": subject, "windows": int(np.count_nonzero(chosen)),
            "positive_windows": int(np.count_nonzero(windows.labels[chosen])),
            "brier": float(np.mean(np.square(selected[chosen] - windows.labels[chosen]))),
            "macro_error": macro_error(
                windows.labels[chosen], selected[chosen], windows.subjects[chosen],
                thresholds[chosen],
            ),
            "action_sha256": hashlib.sha256(actions[chosen].tobytes()).hexdigest(),
            **_transition(windows.labels[chosen], decisions[chosen], windows.segment_ids[chosen]),
        })
    onset = [row["mean_onset_delay_seconds_censored"] for row in per_subject]
    false_alarms = [row["false_alarms_per_non_fog_minute"] for row in per_subject]
    adjacent = windows.segment_ids[1:] == windows.segment_ids[:-1]
    changed = (actions[1:] != actions[:-1]) & adjacent
    return {
        "arm": name, "windows": len(actions),
        "subject_balanced_brier": float(np.mean([row["brier"] for row in per_subject])),
        "subject_balanced_macro_error": float(np.mean([
            row["macro_error"] for row in per_subject
        ])),
        "mean_onset_delay_seconds_censored": (
            float(np.mean(onset)) if all(value is not None for value in onset) else None
        ),
        "false_alarms_per_non_fog_minute": (
            float(np.mean(false_alarms))
            if all(value is not None for value in false_alarms) else None
        ),
        "full_subject_transition_denominator": all(
            value is not None for value in (*onset, *false_alarms)
        ),
        "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
        "action_switches": int(np.count_nonzero(changed)),
        "action_change_rate": float(np.mean(changed[adjacent])) if np.any(adjacent) else 0.0,
        "mean_dwell_windows": _mean_dwell(actions, windows.segment_ids),
        "selected_node_counts": {
            NODE_NAMES[node]: int(np.count_nonzero(actions == node))
            for node in range(len(NODE_NAMES))
        },
        "selected_unavailable_windows": int(np.count_nonzero(
            ~windows.available[np.arange(len(actions)), actions]
        )),
        "per_subject": per_subject, "work": dict(work) if work is not None else None,
        "pooled_transition": _transition(windows.labels, decisions, windows.segment_ids),
    }


def paired_subject_interval(
    reference: Mapping[str, Any], candidate: Mapping[str, Any], metric: str,
    subject_roster: tuple[int, ...],
) -> dict[str, Any]:
    if len(subject_roster) != 11:
        raise ValueError("FoG-STAR paired interval requires the frozen 11-subject roster")
    ref = {int(row["subject"]): float(row[metric]) for row in reference["per_subject"]}
    cand = {int(row["subject"]): float(row[metric]) for row in candidate["per_subject"]}
    if set(ref) != set(subject_roster) or set(cand) != set(subject_roster):
        raise ValueError("FoG-STAR paired interval subject roster changed")
    reductions = np.asarray([ref[s] - cand[s] for s in subject_roster], dtype=np.float64)
    mean = float(np.mean(reductions))
    half_width = float(
        2.2281388519649385 * float(np.std(reductions, ddof=1)) / np.sqrt(11.0)
    )
    denominator = float(np.mean([ref[s] for s in subject_roster]))
    return {
        "method": "subject_level_student_t_95_df10",
        "subjects": 11,
        "absolute_reduction_mean": mean,
        "absolute_reduction_interval_95": [
            float(mean - half_width), float(mean + half_width),
        ],
        "relative_reduction_point": mean / denominator if denominator > 0 else None,
        "relative_reduction_interval_95": (
            [
                float((mean - half_width) / denominator),
                float((mean + half_width) / denominator),
            ]
            if denominator > 0 else None
        ),
        "maximum_subject_regret": float(np.max(-reductions)),
    }


__all__ = [
    "WeightedLogistic", "choose_highest", "expert_models_sha256", "fit_expert_models",
    "fit_stable_ridge_logistic", "fit_weighted_logistic", "macro_error", "paired_subject_interval",
    "predict_expert_models", "score_arm", "task_balanced_weights",
]
