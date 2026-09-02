"""Nested outer/inner-subject calibrated probability fusion for FoG-STAR."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES
from autorole.train.fogstar_calibrated_late_fusion_contract import validate_config
from autorole.train.fogstar_event_features import FEATURE_NAMES, FogStarWindows
from autorole.train.fogstar_event_opportunity import _threshold
from autorole.train.fogstar_expert_correctness import fit_subject_windows
from autorole.train.fogstar_expert_correctness_metrics import (
    fit_stable_ridge_logistic, macro_error, paired_subject_interval,
)
from autorole.train.fogstar_task_fusion import _available_mean, _score


def _node_features(windows: FogStarWindows) -> tuple[np.ndarray, ...]:
    availability = windows.available.astype(np.float32)
    return tuple(
        np.concatenate((
            windows.features[:, node], availability[:, node, None],
        ), axis=1)
        for node in range(len(NODE_NAMES))
    )


def _fit_model(
    features: np.ndarray, windows: FogStarWindows, rows: np.ndarray,
    config: Mapping[str, Any], *, ridge: float | None = None,
) -> Any:
    recipe = config["node_models"]
    return fit_stable_ridge_logistic(
        features[rows], windows.labels[rows], windows.subjects[rows],
        ridge=float(recipe["ridge"] if ridge is None else ridge),
        maximum_iterations=int(recipe["maximum_iterations"]),
        tolerance=float(recipe["convergence_tolerance"]),
        armijo=float(recipe["armijo"]), minimum_step=float(recipe["minimum_step"]),
    )


def _predict(model: Any, features: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    return model.predict(
        features,
        tuple(float(value) for value in config["node_models"]["probability_clip"]),
    )


def _model_sha256(*models: Any) -> str:
    digest = hashlib.sha256()
    for model in models:
        for value in (model.mean, model.scale, model.coefficients):
            digest.update(np.asarray(value, dtype="<f8").tobytes())
    return digest.hexdigest()


def _logit(probabilities: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    low, high = (
        float(value) for value in config["node_models"]["probability_clip"]
    )
    clipped = np.clip(probabilities, low, high)
    return np.log(clipped / (1.0 - clipped))


def _calibration_design(
    probabilities: np.ndarray, availability: np.ndarray, config: Mapping[str, Any],
) -> np.ndarray:
    if probabilities.shape != availability.shape or probabilities.ndim != 1:
        raise ValueError("FoG-STAR calibration rows changed")
    return np.stack((_logit(probabilities, config), availability.astype(float)), axis=1)


def _meta_design(probabilities: np.ndarray, availability: np.ndarray) -> np.ndarray:
    if probabilities.shape != availability.shape or probabilities.shape[1] != len(
        NODE_NAMES
    ):
        raise ValueError("FoG-STAR fusion meta rows changed")
    return np.concatenate((probabilities, availability.astype(float)), axis=1)


def _fit_direct(
    features: np.ndarray, labels: np.ndarray, subjects: np.ndarray,
    config: Mapping[str, Any],
) -> Any:
    recipe = config["node_models"]
    return fit_stable_ridge_logistic(
        features, labels, subjects, ridge=float(config["calibration"]["ridge"]),
        maximum_iterations=int(recipe["maximum_iterations"]),
        tolerance=float(recipe["convergence_tolerance"]),
        armijo=float(recipe["armijo"]), minimum_step=float(recipe["minimum_step"]),
    )


def _threshold_value(
    labels: np.ndarray, probabilities: np.ndarray, subjects: np.ndarray,
    config: Mapping[str, Any],
) -> float:
    value, _ = _threshold(
        labels, probabilities, subjects,
        tuple(float(item) for item in config["evaluation"]["threshold_grid"]),
    )
    return float(value)


def _macro_profile(
    labels: np.ndarray, probabilities: np.ndarray, subjects: np.ndarray, threshold: float,
) -> tuple[float, ...]:
    return tuple(
        macro_error(
            labels[subjects == subject], probabilities[subjects == subject],
            subjects[subjects == subject],
            np.full(np.count_nonzero(subjects == subject), threshold),
        )
        for subject in np.unique(subjects)
    )


def _inner_oof_node_probabilities(
    windows: FogStarWindows, train: np.ndarray, features: tuple[np.ndarray, ...],
    config: Mapping[str, Any],
) -> tuple[np.ndarray, str]:
    train_subjects = tuple(
        subject for subject in FIT_SUBJECTS if np.any(windows.subjects[train] == subject)
    )
    if len(train_subjects) != len(FIT_SUBJECTS) - 1:
        raise ValueError("FoG-STAR inner roster changed")
    result = np.full((len(train), len(NODE_NAMES)), np.nan)
    digest = hashlib.sha256()
    for inner_subject in train_subjects:
        inner_held_position = np.flatnonzero(windows.subjects[train] == inner_subject)
        inner_train = train[windows.subjects[train] != inner_subject]
        inner_held = train[inner_held_position]
        for node in range(len(NODE_NAMES)):
            model = _fit_model(features[node], windows, inner_train, config)
            result[inner_held_position, node] = _predict(
                model, features[node][inner_held], config,
            )
            digest.update(bytes.fromhex(_model_sha256(model)))
    if not np.all(np.isfinite(result)):
        raise RuntimeError("FoG-STAR inner OOF node probabilities are incomplete")
    return result, digest.hexdigest()


def _work(count: int, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    nodes, rich = len(NODE_NAMES), len(FEATURE_NAMES)
    payload = nodes * (
        int(config["work"]["probability_encoding_bytes"])
        + int(config["work"]["availability_encoding_bytes_per_node"])
    )
    common = {
        "accounting": config["work"]["accounting"], "all_node_sensing_identical": True,
        "raw_sensor_values": count * nodes * 120 * 6,
    }
    single = {
        **common, "computed_feature_scalars": count * rich,
        "node_classifier_macs": count * (rich + 2),
        "calibrator_macs": 0, "fusion_macs": 0, "cross_node_payload_bytes": 0,
    }
    raw_mean = {
        **common, "computed_feature_scalars": count * nodes * rich,
        "node_classifier_macs": count * nodes * (rich + 2),
        "calibrator_macs": 0, "fusion_macs": count * (nodes - 1),
        "cross_node_payload_bytes": count * payload,
    }
    calibrated = {
        **raw_mean, "calibrator_macs": count * nodes * 3,
    }
    return {
        "raw_single": single,
        "calibrated_single": {**single, "calibrator_macs": count * 3},
        "raw_mean": raw_mean,
        "calibrated_mean": calibrated,
        "stacker": {**calibrated, "fusion_macs": count * (nodes * 2 + 1)},
        "shrinkage": {**calibrated, "fusion_macs": count * (nodes + 2)},
    }


def _calibration_metrics(
    labels: np.ndarray, probabilities: np.ndarray, subjects: np.ndarray,
) -> dict[str, float]:
    log_losses, calibration_errors = [], []
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    for subject in FIT_SUBJECTS:
        chosen = subjects == subject
        subject_labels, subject_probabilities = labels[chosen], clipped[chosen]
        log_losses.append(float(np.mean(
            -subject_labels * np.log(subject_probabilities)
            - (1 - subject_labels) * np.log(1.0 - subject_probabilities)
        )))
        ece = 0.0
        for lower in np.arange(0.0, 1.0, 0.1):
            upper = lower + 0.1
            inside = (subject_probabilities >= lower) & (
                subject_probabilities < upper if upper < 1.0 else subject_probabilities <= upper
            )
            if np.any(inside):
                ece += float(np.mean(inside)) * abs(
                    float(np.mean(subject_labels[inside]))
                    - float(np.mean(subject_probabilities[inside]))
                )
        calibration_errors.append(ece)
    return {
        "subject_balanced_log_loss": float(np.mean(log_losses)),
        "subject_balanced_ece_10_equal_width": float(np.mean(calibration_errors)),
    }


def run_outer_subject_calibrated_fusion(
    source_windows: FogStarWindows, config: Mapping[str, Any],
) -> dict[str, Any]:
    validate_config(dict(config))
    windows = fit_subject_windows(source_windows)
    features = _node_features(windows)
    count, nodes = len(windows.labels), len(NODE_NAMES)
    raw_names = [f"raw_fixed_{name}" for name in NODE_NAMES]
    calibrated_names = [f"calibrated_fixed_{name}" for name in NODE_NAMES]
    fusion_names = [
        "uncalibrated_probability_mean", "calibrated_probability_mean",
        "oof_logistic_stacker", "minimax_safe_convex_shrinkage",
    ]
    names = [
        *raw_names, *calibrated_names, "train_selected_raw_fixed",
        "train_selected_calibrated_fixed", *fusion_names,
    ]
    predictions = {name: np.full(count, np.nan) for name in names}
    thresholds = {name: np.full(count, np.nan) for name in names}
    action_names = names[:10]
    actions = {name: np.full(count, -1, dtype=np.int8) for name in action_names}
    folds = []
    for held_subject in FIT_SUBJECTS:
        held = np.flatnonzero(windows.subjects == held_subject)
        train = np.flatnonzero(windows.subjects != held_subject)
        inner_raw, inner_model_sha = _inner_oof_node_probabilities(
            windows, train, features, config,
        )
        held_raw = np.empty((len(held), nodes))
        outer_models = []
        for node in range(nodes):
            model = _fit_model(features[node], windows, train, config)
            held_raw[:, node] = _predict(model, features[node][held], config)
            outer_models.append(model)
        inner_calibrated = np.empty_like(inner_raw)
        held_calibrated = np.empty_like(held_raw)
        calibrators = []
        for node in range(nodes):
            inner_design = _calibration_design(
                inner_raw[:, node], windows.available[train, node], config,
            )
            calibrator = _fit_direct(
                inner_design, windows.labels[train], windows.subjects[train], config,
            )
            inner_calibrated[:, node] = _predict(calibrator, inner_design, config)
            held_calibrated[:, node] = _predict(
                calibrator,
                _calibration_design(
                    held_raw[:, node], windows.available[held, node], config,
                ),
                config,
            )
            calibrators.append(calibrator)
        raw_thresholds = np.asarray([
            _threshold_value(
                windows.labels[train], inner_raw[:, node], windows.subjects[train], config,
            )
            for node in range(nodes)
        ])
        calibrated_thresholds = np.asarray([
            _threshold_value(
                windows.labels[train], inner_calibrated[:, node],
                windows.subjects[train], config,
            )
            for node in range(nodes)
        ])
        raw_scores = np.asarray([
            macro_error(
                windows.labels[train], inner_raw[:, node], windows.subjects[train],
                np.full(len(train), raw_thresholds[node]),
            )
            for node in range(nodes)
        ])
        calibrated_scores = np.asarray([
            macro_error(
                windows.labels[train], inner_calibrated[:, node],
                windows.subjects[train],
                np.full(len(train), calibrated_thresholds[node]),
            )
            for node in range(nodes)
        ])
        raw_ranking = tuple(np.argsort(raw_scores, kind="stable").tolist())
        calibrated_ranking = tuple(np.argsort(calibrated_scores, kind="stable").tolist())
        for node in range(nodes):
            raw_name, calibrated_name = raw_names[node], calibrated_names[node]
            predictions[raw_name][held], thresholds[raw_name][held] = (
                held_raw[:, node], raw_thresholds[node]
            )
            predictions[calibrated_name][held], thresholds[calibrated_name][held] = (
                held_calibrated[:, node], calibrated_thresholds[node]
            )
            actions[raw_name][held] = node
            actions[calibrated_name][held] = node
        selected_raw, selected_calibrated = raw_ranking[0], calibrated_ranking[0]
        predictions["train_selected_raw_fixed"][held] = held_raw[:, selected_raw]
        thresholds["train_selected_raw_fixed"][held] = raw_thresholds[selected_raw]
        actions["train_selected_raw_fixed"][held] = selected_raw
        predictions["train_selected_calibrated_fixed"][held] = held_calibrated[
            :, selected_calibrated
        ]
        thresholds["train_selected_calibrated_fixed"][held] = calibrated_thresholds[
            selected_calibrated
        ]
        actions["train_selected_calibrated_fixed"][held] = selected_calibrated

        inner_raw_mean = _available_mean(
            inner_raw, windows.available[train], raw_ranking,
        )
        held_raw_mean = _available_mean(
            held_raw, windows.available[held], raw_ranking,
        )
        raw_mean_threshold = _threshold_value(
            windows.labels[train], inner_raw_mean, windows.subjects[train], config,
        )
        predictions["uncalibrated_probability_mean"][held] = held_raw_mean
        thresholds["uncalibrated_probability_mean"][held] = raw_mean_threshold
        inner_calibrated_mean = _available_mean(
            inner_calibrated, windows.available[train], calibrated_ranking,
        )
        held_calibrated_mean = _available_mean(
            held_calibrated, windows.available[held], calibrated_ranking,
        )
        calibrated_mean_threshold = _threshold_value(
            windows.labels[train], inner_calibrated_mean,
            windows.subjects[train], config,
        )
        predictions["calibrated_probability_mean"][held] = held_calibrated_mean
        thresholds["calibrated_probability_mean"][held] = calibrated_mean_threshold

        stacker_design = _meta_design(
            inner_calibrated, windows.available[train],
        )
        stacker = _fit_direct(
            stacker_design, windows.labels[train], windows.subjects[train], config,
        )
        inner_stacked = _predict(stacker, stacker_design, config)
        held_stacked = _predict(
            stacker, _meta_design(held_calibrated, windows.available[held]), config,
        )
        stacker_threshold = _threshold_value(
            windows.labels[train], inner_stacked, windows.subjects[train], config,
        )
        predictions["oof_logistic_stacker"][held] = held_stacked
        thresholds["oof_logistic_stacker"][held] = stacker_threshold

        inner_fixed = inner_calibrated[:, selected_calibrated]
        held_fixed = held_calibrated[:, selected_calibrated]
        alpha_rows = []
        for alpha in config["arms"]["minimax_safe_convex_shrinkage"]["alpha_grid"]:
            alpha = float(alpha)
            inner_blend = (1.0 - alpha) * inner_fixed + alpha * inner_calibrated_mean
            threshold = _threshold_value(
                windows.labels[train], inner_blend, windows.subjects[train], config,
            )
            profile = _macro_profile(
                windows.labels[train], inner_blend, windows.subjects[train], threshold,
            )
            alpha_rows.append({
                "alpha": alpha, "threshold": threshold,
                "worst_subject_macro_error": max(profile),
                "mean_subject_macro_error": float(np.mean(profile)),
            })
        selected_alpha = min(
            alpha_rows,
            key=lambda row: (
                row["worst_subject_macro_error"], row["mean_subject_macro_error"],
                row["alpha"],
            ),
        )
        alpha = float(selected_alpha["alpha"])
        predictions["minimax_safe_convex_shrinkage"][held] = (
            (1.0 - alpha) * held_fixed + alpha * held_calibrated_mean
        )
        thresholds["minimax_safe_convex_shrinkage"][held] = selected_alpha["threshold"]
        folds.append({
            "held_subject": held_subject,
            "train_subjects": [
                subject for subject in FIT_SUBJECTS if subject != held_subject
            ],
            "inner_folds": len(FIT_SUBJECTS) - 1,
            "inner_oof_windows": len(train), "held_windows": len(held),
            "inner_node_model_bundle_sha256": inner_model_sha,
            "outer_node_model_bundle_sha256": _model_sha256(*outer_models),
            "calibrator_bundle_sha256": _model_sha256(*calibrators),
            "stacker_sha256": _model_sha256(stacker),
            "raw_node_thresholds": {
                NODE_NAMES[node]: float(raw_thresholds[node]) for node in range(nodes)
            },
            "calibrated_node_thresholds": {
                NODE_NAMES[node]: float(calibrated_thresholds[node])
                for node in range(nodes)
            },
            "raw_node_ranking": [NODE_NAMES[node] for node in raw_ranking],
            "calibrated_node_ranking": [
                NODE_NAMES[node] for node in calibrated_ranking
            ],
            "raw_mean_threshold": raw_mean_threshold,
            "calibrated_mean_threshold": calibrated_mean_threshold,
            "stacker_threshold": stacker_threshold,
            "shrinkage_candidates": alpha_rows,
            "selected_shrinkage_alpha": alpha,
        })
    if any(not np.all(np.isfinite(value)) for value in (*predictions.values(), *thresholds.values())):
        raise RuntimeError("FoG-STAR calibrated-fusion predictions are incomplete")
    if any(np.any(value < 0) for value in actions.values()):
        raise RuntimeError("FoG-STAR calibrated-fusion actions are incomplete")
    work = _work(count, config)
    rows = []
    for name in names:
        kind = (
            "raw_single" if name in {*raw_names, "train_selected_raw_fixed"}
            else "calibrated_single" if name in {
                *calibrated_names, "train_selected_calibrated_fixed"
            }
            else "raw_mean" if name == "uncalibrated_probability_mean"
            else "calibrated_mean" if name == "calibrated_probability_mean"
            else "stacker" if name == "oof_logistic_stacker" else "shrinkage"
        )
        row = _score(
            name, windows, predictions[name], thresholds[name], work[kind],
            actions.get(name),
        )
        row.update(_calibration_metrics(
            windows.labels, predictions[name], windows.subjects,
        ))
        row["admission_eligible"] = name not in fusion_names
        rows.append(row)
    by_name = {row["arm"]: row for row in rows}
    control_names = names[:10]
    reference_name = min(
        control_names,
        key=lambda name: (by_name[name]["subject_balanced_macro_error"], name),
    )
    reference = by_name[reference_name]

    def gate(name: str) -> dict[str, Any]:
        row = by_name[name]
        baseline = float(reference["subject_balanced_macro_error"])
        gain = (
            (baseline - float(row["subject_balanced_macro_error"])) / baseline
            if baseline > 0 else None
        )
        ref_subjects = {value["subject"]: value for value in reference["per_subject"]}
        wins = sum(
            value["macro_error"] < ref_subjects[value["subject"]]["macro_error"]
            for value in row["per_subject"]
        )
        interval = paired_subject_interval(reference, row, "macro_error", FIT_SUBJECTS)
        worst = max(float(value["macro_error"]) for value in row["per_subject"])
        reference_worst = max(
            float(value["macro_error"]) for value in reference["per_subject"]
        )
        checks = {
            "minimum_macro_gain": gain is not None and gain >= (
                config["gate"]["minimum_relative_macro_error_gain"]
            ),
            "minimum_subject_wins": wins >= config["gate"]["minimum_subject_wins"],
            "paired_macro_interval_lower_above_zero": (
                interval["absolute_reduction_interval_95"][0] > 0
            ),
            "full_primary_denominator": (
                row["full_primary_subject_denominator"]
                and reference["full_primary_subject_denominator"]
            ),
            "exact_event_bearing_onset_denominator": (
                row["event_bearing_subject_count"] == 8
                and reference["event_bearing_subject_count"] == 8
            ),
            "brier_nonregression": row["subject_balanced_brier"] <= (
                reference["subject_balanced_brier"] + config["gate"]["maximum_brier_increase"]
            ),
            "onset_nonregression": row["mean_onset_delay_seconds_censored"] <= (
                reference["mean_onset_delay_seconds_censored"]
                + config["gate"]["maximum_event_bearing_onset_delay_increase_seconds"]
            ),
            "false_alarm_nonregression": row["false_alarms_per_non_fog_minute"] <= (
                reference["false_alarms_per_non_fog_minute"]
                + config["gate"]["maximum_false_alarms_per_non_fog_minute_increase"]
            ),
            "safe_worst_subject_macro": (
                name != "minimax_safe_convex_shrinkage" or worst <= reference_worst
            ),
        }
        return {
            "passed": all(checks.values()), "relative_macro_gain": gain,
            "subject_wins": wins, "worst_subject_macro_error": worst,
            "reference_worst_subject_macro_error": reference_worst,
            "macro_interval": interval,
            "brier_interval": paired_subject_interval(
                reference, row, "brier", FIT_SUBJECTS,
            ),
            "checks": checks,
        }

    gates = {name: gate(name) for name in fusion_names}

    def diversity(component_names: list[str], mean_name: str) -> dict[str, float]:
        residuals = np.stack([
            predictions[name] - windows.labels for name in component_names
        ], axis=1)
        correlations = np.corrcoef(residuals, rowvar=False)
        off_diagonal = correlations[np.triu_indices(len(component_names), k=1)]
        component_brier = float(np.mean([
            by_name[name]["subject_balanced_brier"] for name in component_names
        ]))
        return {
            "mean_pairwise_probability_error_correlation": float(np.mean(off_diagonal)),
            "mean_component_subject_balanced_brier": component_brier,
            "mean_fusion_subject_balanced_brier": float(
                by_name[mean_name]["subject_balanced_brier"]
            ),
            "brier_diversity_reduction": component_brier - float(
                by_name[mean_name]["subject_balanced_brier"]
            ),
        }

    late_fusion_diagnostics = {
        "uncalibrated": diversity(raw_names, "uncalibrated_probability_mean"),
        "calibrated": diversity(calibrated_names, "calibrated_probability_mean"),
    }
    if gates["oof_logistic_stacker"]["passed"] or gates[
        "minimax_safe_convex_shrinkage"
    ]["passed"]:
        decision = "OPEN_QUANTIZED_PAID_PROBABILITY_FUSION"
    elif gates["uncalibrated_probability_mean"]["passed"] or gates[
        "calibrated_probability_mean"
    ]["passed"]:
        decision = "OPEN_FIXED_LATE_FUSION_COMPRESSION"
    else:
        decision = "CLOSE_FOGSTAR_LATE_FUSION_ADAPTATION_AND_PIVOT_REAL_TASK"
    return {
        "schema": "autorole.fogstar-calibrated-late-fusion-result.v1",
        "decision": decision,
        "reference": {
            "arm": reference_name, "no_per_subject_or_metric_stitching": True,
        },
        "gates": gates, "late_fusion_diagnostics": late_fusion_diagnostics,
        "outer_folds": folds, "arms": rows,
        "window_counts": {
            "fit": count, "positive": int(np.count_nonzero(windows.labels)),
            "subjects": len(FIT_SUBJECTS),
        },
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["run_outer_subject_calibrated_fusion"]
