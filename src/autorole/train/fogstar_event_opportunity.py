"""Fit-only detectors and development opportunity metrics for FoG-STAR."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import product
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import FogStarWindows


@dataclass(frozen=True)
class RidgeLogisticModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    iterations: int
    converged: bool

    def predict(self, features: np.ndarray, clip: tuple[float, float]) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("FoG-STAR model feature shape changed")
        design = np.concatenate((
            (features.astype(np.float64) - self.mean) / self.scale,
            np.ones((len(features), 1), dtype=np.float64),
        ), axis=1)
        return np.clip(_sigmoid(design @ self.coefficients), clip[0], clip[1])


def _sigmoid(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _subject_weights(subjects: np.ndarray) -> np.ndarray:
    unique = np.unique(subjects)
    if len(unique) < 2:
        raise ValueError("FoG-STAR fit requires multiple subjects")
    weights = np.zeros(len(subjects), dtype=np.float64)
    for subject in unique:
        chosen = subjects == subject
        weights[chosen] = len(subjects) / (len(unique) * np.count_nonzero(chosen))
    return weights


def fit_ridge_logistic(
    features: np.ndarray, labels: np.ndarray, subjects: np.ndarray, *, ridge: float,
    maximum_iterations: int, tolerance: float,
) -> RidgeLogisticModel:
    if (
        features.ndim != 2 or labels.shape != (len(features),)
        or subjects.shape != (len(features),) or len(features) < 2
        or not np.all(np.isfinite(features)) or not np.all(np.isin(labels, (0, 1)))
        or len(np.unique(labels)) != 2 or ridge <= 0.0
        or maximum_iterations < 1 or tolerance <= 0.0
    ):
        raise ValueError("FoG-STAR logistic fit inputs are invalid")
    x = features.astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.concatenate(((x - mean) / scale, np.ones((len(x), 1))), axis=1)
    sample_weights = _subject_weights(subjects)
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    prevalence = np.average(labels, weights=sample_weights)
    coefficients[-1] = np.log(prevalence / (1.0 - prevalence))
    penalty = np.ones(design.shape[1], dtype=np.float64) * ridge
    penalty[-1] = 0.0
    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        probabilities = _sigmoid(design @ coefficients)
        gradient = design.T @ (sample_weights * (probabilities - labels))
        gradient += penalty * coefficients
        curvature = sample_weights * np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        hessian = design.T @ (curvature[:, None] * design)
        hessian[np.diag_indices_from(hessian)] += penalty
        step = np.linalg.solve(hessian, gradient)
        coefficients -= step
        if float(np.max(np.abs(step))) <= tolerance:
            converged = True
            break
    if not np.all(np.isfinite(coefficients)):
        raise RuntimeError("FoG-STAR logistic fit produced nonfinite coefficients")
    return RidgeLogisticModel(mean, scale, coefficients, iteration, converged)


def _subject_macro_error(
    labels: np.ndarray, predictions: np.ndarray, subjects: np.ndarray, threshold: float,
) -> float:
    decisions = predictions >= threshold
    rows = []
    for subject in np.unique(subjects):
        chosen = subjects == subject
        terms = []
        for target in (0, 1):
            class_rows = chosen & (labels == target)
            if np.any(class_rows):
                terms.append(float(np.mean(decisions[class_rows] != target)))
        rows.append(float(np.mean(terms)))
    return float(np.mean(rows))


def _subject_brier(
    labels: np.ndarray, predictions: np.ndarray, subjects: np.ndarray,
) -> tuple[float, dict[int, float]]:
    rows = {
        int(subject): float(np.mean(np.square(predictions[subjects == subject] - labels[subjects == subject])))
        for subject in np.unique(subjects)
    }
    return float(np.mean(list(rows.values()))), rows


def _threshold(
    labels: np.ndarray, predictions: np.ndarray, subjects: np.ndarray,
    grid: tuple[float, float, float],
) -> tuple[float, float]:
    low, high, step = grid
    candidates = np.arange(low, high + step / 2.0, step)
    scored = [(_subject_macro_error(labels, predictions, subjects, float(value)), value)
              for value in candidates]
    error, selected = min(scored, key=lambda row: (row[0], abs(row[1] - 0.5), row[1]))
    return float(selected), float(error)


def _actions(
    predictions: np.ndarray, labels: np.ndarray, available: np.ndarray,
    ranking: tuple[int, ...], mode: str, post_outcome_fixed: int | None = None,
) -> np.ndarray:
    if predictions.shape != available.shape or predictions.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR action inputs changed")
    result = np.empty(len(labels), dtype=np.int8)
    for row in range(len(labels)):
        choices = [node for node in ranking if available[row, node]]
        if mode == "fixed":
            result[row] = ranking[0]
        elif mode == "post_outcome_best_fixed":
            if post_outcome_fixed is None:
                raise ValueError("post-outcome fixed node was not selected")
            result[row] = post_outcome_fixed
        elif mode == "availability_fallback":
            result[row] = choices[0] if choices else ranking[0]
        elif mode == "outcome_oracle":
            candidates = choices or [ranking[0]]
            result[row] = min(
                candidates,
                key=lambda node: (
                    (predictions[row, node] - labels[row]) ** 2,
                    ranking.index(node),
                ),
            )
        else:
            raise ValueError("unknown FoG-STAR schedule")
    return result


def _transition_metrics(
    labels: np.ndarray, decisions: np.ndarray, segments: np.ndarray, stride_seconds: float,
) -> dict[str, Any]:
    delays: list[float] = []
    censored = 0
    false_alarm_starts = 0
    prior_segment = None
    prior_prediction = False
    for index in range(len(labels)):
        if segments[index] != prior_segment:
            prior_prediction = False
        if labels[index] == 0 and decisions[index] and not prior_prediction:
            false_alarm_starts += 1
        prior_prediction = bool(decisions[index])
        prior_segment = int(segments[index])
    for segment in np.unique(segments):
        indices = np.flatnonzero(segments == segment)
        segment_labels = labels[indices]
        onset_rows = np.flatnonzero(
            (segment_labels == 1)
            & np.concatenate((np.asarray([True]), segment_labels[:-1] == 0))
        )
        for onset in onset_rows:
            stop = onset
            while stop < len(indices) and segment_labels[stop] == 1:
                stop += 1
            detected = np.flatnonzero(decisions[indices[onset:stop]])
            if len(detected):
                delays.append(float(detected[0] * stride_seconds))
            else:
                delays.append(float((stop - onset + 1) * stride_seconds))
                censored += 1
    negative_minutes = float(np.count_nonzero(labels == 0) * stride_seconds / 60.0)
    return {
        "fog_onsets": len(delays),
        "mean_onset_delay_seconds_censored": float(np.mean(delays)) if delays else None,
        "censored_onsets": censored,
        "false_alarm_starts": false_alarm_starts,
        "false_alarms_per_non_fog_minute": (
            false_alarm_starts / negative_minutes if negative_minutes else None
        ),
    }


def _breakdown(
    labels: np.ndarray, predictions: np.ndarray, values: np.ndarray, domain: range,
) -> list[dict[str, Any]]:
    rows = []
    for value in domain:
        chosen = values == value
        rows.append({
            "value": value, "windows": int(np.count_nonzero(chosen)),
            "positive_windows": int(np.count_nonzero(labels[chosen])),
            "brier": float(np.mean(np.square(predictions[chosen] - labels[chosen])))
            if np.any(chosen) else None,
        })
    return rows


def _schedule_metrics(
    name: str, windows: FogStarWindows, rows: np.ndarray, node_predictions: np.ndarray,
    actions: np.ndarray, threshold: float, *,
    subject_roster: tuple[int, ...] = TUNE_SUBJECTS,
) -> dict[str, Any]:
    labels = windows.labels[rows]
    subjects = windows.subjects[rows]
    selected = node_predictions[np.arange(len(rows)), actions]
    brier, per_subject_brier = _subject_brier(labels, selected, subjects)
    decisions = selected >= threshold
    adjacent = windows.segment_ids[rows][1:] == windows.segment_ids[rows][:-1]
    changes = actions[1:] != actions[:-1]
    per_subject = []
    if set(np.unique(subjects)) != set(subject_roster):
        raise ValueError("FoG-STAR schedule subject roster changed")
    for subject in subject_roster:
        chosen = subjects == subject
        subject_transition = _transition_metrics(
            labels[chosen], decisions[chosen], windows.segment_ids[rows][chosen], 0.5,
        )
        per_subject.append({
            "subject": subject, "windows": int(np.count_nonzero(chosen)),
            "positive_windows": int(np.count_nonzero(labels[chosen])),
            "brier": per_subject_brier[subject],
            "macro_error": _subject_macro_error(
                labels[chosen], selected[chosen], subjects[chosen], threshold),
            **subject_transition,
        })
    return {
        "arm": name, "windows": len(rows), "subject_balanced_brier": brier,
        "subject_balanced_macro_error": _subject_macro_error(
            labels, selected, subjects, threshold),
        "per_subject": per_subject,
        "selected_node_counts": {
            NODE_NAMES[node]: int(np.count_nonzero(actions == node))
            for node in range(len(NODE_NAMES))
        },
        "action_changes": int(np.count_nonzero(adjacent & changes)),
        "action_change_rate": float(np.mean(changes[adjacent])) if np.any(adjacent) else 0.0,
        "selected_unavailable_windows": int(np.count_nonzero(
            ~windows.available[rows, actions])),
        **_transition_metrics(labels, decisions, windows.segment_ids[rows], 0.5),
        "activity_breakdown": _breakdown(labels, selected, windows.activities[rows], range(8)),
        "severity_breakdown": _breakdown(labels, selected, windows.severity[rows], range(4)),
    }


def _paired_bootstrap(
    reference: dict[int, float], candidate: dict[int, float],
    *, subject_roster: tuple[int, ...] = TUNE_SUBJECTS,
) -> dict[str, Any]:
    subjects = tuple(sorted(reference))
    if (
        subjects != tuple(sorted(candidate))
        or subjects != tuple(sorted(subject_roster))
        or not 2 <= len(subjects) <= 6
    ):
        raise ValueError("FoG-STAR bootstrap requires the frozen subject roster")
    ref = np.asarray([reference[value] for value in subjects])
    cand = np.asarray([candidate[value] for value in subjects])
    gains = []
    for indices in product(range(len(subjects)), repeat=len(subjects)):
        denominator = float(np.mean(ref[list(indices)]))
        gains.append((denominator - float(np.mean(cand[list(indices)]))) / denominator)
    return {
        "method": "exact_ordered_subject_bootstrap",
        "resamples": len(gains),
        "relative_gain_interval_95": [
            float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975)),
        ],
    }


def run_fogstar_opportunity(
    windows: FogStarWindows, config: Mapping[str, Any],
) -> dict[str, Any]:
    fit_rows = np.flatnonzero(np.isin(windows.subjects, FIT_SUBJECTS))
    tune_rows = np.flatnonzero(np.isin(windows.subjects, TUNE_SUBJECTS))
    if len(fit_rows) + len(tune_rows) != len(windows.labels):
        raise ValueError("FoG-STAR window crossed the frozen development roster")
    model_config = config["model"]
    clip = tuple(float(value) for value in model_config["probability_clip"])
    models = []
    predictions = np.empty((len(windows.labels), len(NODE_NAMES)), dtype=np.float64)
    if model_config.get("shared_weights_across_nodes") is True:
        node_count = len(NODE_NAMES)
        node_ids = np.tile(np.arange(node_count), len(fit_rows))
        placement = np.eye(node_count, dtype=np.float32)[node_ids]
        shared_features = np.concatenate((
            windows.features[fit_rows].reshape(-1, windows.features.shape[2]), placement,
        ), axis=1)
        model = fit_ridge_logistic(
            shared_features, np.repeat(windows.labels[fit_rows], node_count),
            np.repeat(windows.subjects[fit_rows], node_count),
            ridge=float(model_config["ridge"]),
            maximum_iterations=int(model_config["maximum_iterations"]),
            tolerance=float(model_config["convergence_tolerance"]),
        )
        for node in range(node_count):
            node_placement = np.broadcast_to(
                np.eye(node_count, dtype=np.float32)[node], (len(windows.labels), node_count))
            shared_input = np.concatenate((windows.features[:, node], node_placement), axis=1)
            predictions[:, node] = model.predict(shared_input, clip)
        models = [model]
    else:
        for node in range(len(NODE_NAMES)):
            model = fit_ridge_logistic(
                windows.features[fit_rows, node], windows.labels[fit_rows],
                windows.subjects[fit_rows], ridge=float(model_config["ridge"]),
                maximum_iterations=int(model_config["maximum_iterations"]),
                tolerance=float(model_config["convergence_tolerance"]),
            )
            predictions[:, node] = model.predict(windows.features[:, node], clip)
            models.append(model)
    if not all(model.converged for model in models):
        raise RuntimeError("FoG-STAR ridge-logistic model did not converge")
    fit_brier = [
        _subject_brier(windows.labels[fit_rows], predictions[fit_rows, node],
                       windows.subjects[fit_rows])[0]
        for node in range(len(NODE_NAMES))
    ]
    ranking = tuple(sorted(range(len(NODE_NAMES)), key=lambda node: (fit_brier[node], node)))
    grid = tuple(float(value) for value in model_config["threshold_grid"])
    threshold, fit_macro_error = _threshold(
        windows.labels[fit_rows], predictions[fit_rows, ranking[0]],
        windows.subjects[fit_rows], grid,
    )
    tune_fixed_brier = [
        _subject_brier(windows.labels[tune_rows], predictions[tune_rows, node],
                       windows.subjects[tune_rows])[0]
        for node in range(len(NODE_NAMES))
    ]
    post_outcome_fixed = min(
        range(len(NODE_NAMES)), key=lambda node: (tune_fixed_brier[node], node))
    arms = []
    subject_losses: dict[str, dict[int, float]] = {}
    for mode in (
        "fixed", "availability_fallback", "post_outcome_best_fixed", "outcome_oracle",
    ):
        actions = _actions(
            predictions[tune_rows], windows.labels[tune_rows], windows.available[tune_rows],
            ranking, mode, post_outcome_fixed,
        )
        metrics = _schedule_metrics(mode, windows, tune_rows, predictions[tune_rows], actions, threshold)
        arms.append(metrics)
        subject_losses[mode] = {
            row["subject"]: row["brier"] for row in metrics["per_subject"]
        }
    by_name = {row["arm"]: row for row in arms}
    reference_arm = min(
        ("fixed", "availability_fallback", "post_outcome_best_fixed"),
        key=lambda name: (
            by_name[name]["subject_balanced_brier"],
            ("fixed", "availability_fallback", "post_outcome_best_fixed").index(name),
        ),
    )
    reference = by_name[reference_arm]["subject_balanced_brier"]
    oracle = by_name["outcome_oracle"]["subject_balanced_brier"]
    relative_gain = (reference - oracle) / reference
    subject_wins = sum(
        subject_losses["outcome_oracle"][subject] < subject_losses[reference_arm][subject]
        for subject in TUNE_SUBJECTS
    )
    gate = config["gate"]
    passed = (
        relative_gain >= float(gate["minimum_oracle_relative_brier_gain"])
        and subject_wins >= int(gate["minimum_tune_subject_wins"])
    )
    return {
        "schema": "autorole.fogstar-event-opportunity-result.v1",
        "decision": "GO_PAID_CAUSAL_SELECTOR" if passed else "PIVOT_FOGSTAR_DYNAMIC_RESPONSIBILITY",
        "gate": {
            "passed": passed, "relative_brier_gain": relative_gain,
            "absolute_brier_reduction": reference - oracle,
            "whole_reference_arm": reference_arm,
            "whole_reference_admission_eligible": reference_arm != "post_outcome_best_fixed",
            "minimum_relative_brier_gain": float(gate["minimum_oracle_relative_brier_gain"]),
            "subject_wins": subject_wins,
            "minimum_subject_wins": int(gate["minimum_tune_subject_wins"]),
            **_paired_bootstrap(subject_losses[reference_arm], subject_losses["outcome_oracle"]),
        },
        "window_counts": {
            "fit": len(fit_rows), "tune": len(tune_rows),
            "fit_positive": int(np.count_nonzero(windows.labels[fit_rows])),
            "tune_positive": int(np.count_nonzero(windows.labels[tune_rows])),
            "discarded_short_segments": windows.discarded_short_segments,
            "tune_no_available_node": int(np.count_nonzero(~np.any(windows.available[tune_rows], axis=1))),
        },
        "model": {
            "feature_count": windows.features.shape[2],
            "model_input_count": len(models[0].mean),
            "model_artifact_count": len(models),
            "shared_weights_across_nodes": len(models) == 1,
            "model_parameter_sha256": hashlib.sha256(b"".join(
                np.asarray(value, dtype="<f8").tobytes()
                for value in (models[0].mean, models[0].scale, models[0].coefficients)
            )).hexdigest(),
            "fit_selected_fixed_node": NODE_NAMES[ranking[0]],
            "fit_node_ranking": [NODE_NAMES[node] for node in ranking],
            "fit_node_subject_balanced_brier": {
                NODE_NAMES[node]: fit_brier[node] for node in range(len(NODE_NAMES))
            },
            "post_outcome_tune_best_fixed_node": NODE_NAMES[post_outcome_fixed],
            "tune_fixed_node_subject_balanced_brier": {
                NODE_NAMES[node]: tune_fixed_brier[node] for node in range(len(NODE_NAMES))
            },
            "threshold": threshold, "fit_subject_balanced_macro_error": fit_macro_error,
            "per_node_iterations": {
                NODE_NAMES[node]: models[min(node, len(models) - 1)].iterations
                for node in range(len(NODE_NAMES))
            },
            "all_models_converged": all(model.converged for model in models),
        },
        "arms": arms,
        "boundaries": {
            "test_outcomes_opened": False, "development_only": True,
            "outcome_oracle_admission_eligible": False,
            "post_outcome_best_fixed_admission_eligible": False,
            "exact_high_rate_nodes_per_window": 1,
            "hardware_used": False, "clinical_claim": False, "role_claim": False,
        },
    }


__all__ = ["RidgeLogisticModel", "fit_ridge_logistic", "run_fogstar_opportunity"]
