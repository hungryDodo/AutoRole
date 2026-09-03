"""Bounded diversity-preserving raw-probability fusion for FoG-STAR."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES
from autorole.train.fogstar_calibrated_late_fusion import (
    _calibration_metrics,
    _fit_model,
    _inner_oof_node_probabilities,
    _macro_profile,
    _node_features,
    _predict,
    _threshold_value,
)
from autorole.train.fogstar_event_features import FEATURE_NAMES, FogStarWindows
from autorole.train.fogstar_expert_correctness import fit_subject_windows
from autorole.train.fogstar_expert_correctness_metrics import (
    macro_error,
    paired_subject_interval,
)
from autorole.train.fogstar_robust_raw_pooling_contract import validate_config
from autorole.train.fogstar_task_fusion import _available_mean, _score


CANDIDATES = (
    "probability_median",
    "logit_mean",
    "raw_safe_convex_shrinkage",
    "disagreement_gated_fixed_fallback",
)


def _parent_arm(parent: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    matches = [row for row in parent.get("arms", []) if row.get("arm") == name]
    if len(matches) != 1:
        raise ValueError(f"FoG-STAR robust-pooling parent arm changed: {name}")
    return matches[0]


def _validate_parent(parent: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    if parent.get("schema") != "autorole.fogstar-calibrated-late-fusion-result.v1":
        raise ValueError("FoG-STAR robust-pooling parent result schema changed")
    expected = config["parent"]
    if parent.get("decision") != expected["required_decision"] or parent.get(
        "reference", {}
    ).get("arm") != expected["required_reference"]:
        raise ValueError("FoG-STAR robust-pooling parent decision changed")
    reference = _parent_arm(parent, expected["required_reference"])
    raw_mean = _parent_arm(parent, expected["required_raw_mean"])
    window_counts = parent.get("window_counts", {})
    expected_windows = window_counts.get("fit")
    if window_counts.get("subjects") != len(FIT_SUBJECTS) or not isinstance(
        expected_windows, int
    ) or expected_windows < len(FIT_SUBJECTS):
        raise ValueError("FoG-STAR robust-pooling parent window counts changed")
    for row in (reference, raw_mean):
        if row.get("windows") != expected_windows or len(row.get("per_subject", [])) != len(
            FIT_SUBJECTS
        ):
            raise ValueError("FoG-STAR robust-pooling parent denominator changed")


def _available_reduce(
    probabilities: np.ndarray,
    available: np.ndarray,
    ranking: tuple[int, ...],
    *,
    kind: str,
    probability_clip: tuple[float, float],
) -> np.ndarray:
    if probabilities.shape != available.shape or probabilities.shape[1] != len(
        NODE_NAMES
    ):
        raise ValueError("FoG-STAR robust-pooling probability rows changed")
    result = np.empty(len(probabilities), dtype=np.float64)
    for row in range(len(result)):
        nodes = np.flatnonzero(available[row])
        values = probabilities[row, nodes] if len(nodes) else probabilities[
            row, [ranking[0]]
        ]
        if kind == "median":
            result[row] = float(np.median(values))
        elif kind == "logit_mean":
            clipped = np.clip(values, *probability_clip)
            logits = np.log(clipped / (1.0 - clipped))
            mean = float(np.mean(logits))
            result[row] = (
                1.0 / (1.0 + np.exp(-mean))
                if mean >= 0 else np.exp(mean) / (1.0 + np.exp(mean))
            )
        else:
            raise ValueError(f"unknown robust-pooling reduction: {kind}")
    return result


def _disagreement(
    probabilities: np.ndarray, available: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ranges = np.zeros(len(probabilities), dtype=np.float64)
    deviations = np.zeros(len(probabilities), dtype=np.float64)
    counts = np.count_nonzero(available, axis=1).astype(np.int8)
    for row in range(len(probabilities)):
        values = probabilities[row, available[row]]
        if len(values) >= 2:
            ranges[row] = float(np.max(values) - np.min(values))
            deviations[row] = float(np.std(values))
    return ranges, deviations, counts


def _candidate_row(
    probabilities: np.ndarray,
    windows: FogStarWindows,
    train: np.ndarray,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    threshold = _threshold_value(
        windows.labels[train], probabilities, windows.subjects[train], config,
    )
    profile = _macro_profile(
        windows.labels[train], probabilities, windows.subjects[train], threshold,
    )
    return {
        "threshold": threshold,
        "worst_subject_macro_error": max(profile),
        "mean_subject_macro_error": float(np.mean(profile)),
    }


def _work(count: int, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    nodes, features = len(NODE_NAMES), len(FEATURE_NAMES)
    payload = nodes * (
        int(config["work"]["probability_encoding_bytes"])
        + int(config["work"]["availability_encoding_bytes_per_node"])
    )
    common = {
        "accounting": config["work"]["accounting"],
        "all_node_sensing_identical": True,
        "raw_sensor_values": count * nodes * 120 * 6,
        "computed_feature_scalars": count * nodes * features,
        "node_classifier_macs": count * nodes * (features + 2),
        "cross_node_payload_bytes": count * payload,
    }
    return {
        "uncalibrated_probability_mean": {
            **common, "fusion_scalar_ops": count * 3,
        },
        "probability_median": {**common, "fusion_scalar_ops": count * 6},
        "logit_mean": {**common, "fusion_scalar_ops": count * 12},
        "raw_safe_convex_shrinkage": {
            **common, "fusion_scalar_ops": count * 5,
        },
        "disagreement_gated_fixed_fallback": {
            **common, "fusion_scalar_ops": count * 8,
        },
    }


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _gate(
    row: Mapping[str, Any],
    reference: Mapping[str, Any],
    raw_mean: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    baseline = float(reference["subject_balanced_macro_error"])
    gain = (
        (baseline - float(row["subject_balanced_macro_error"])) / baseline
        if baseline > 0 else None
    )
    reference_subjects = {
        int(value["subject"]): value for value in reference["per_subject"]
    }
    wins = sum(
        float(value["macro_error"])
        < float(reference_subjects[int(value["subject"])]["macro_error"])
        for value in row["per_subject"]
    )
    interval = paired_subject_interval(reference, row, "macro_error", FIT_SUBJECTS)
    raw_interval = paired_subject_interval(reference, raw_mean, "macro_error", FIT_SUBJECTS)
    checks = {
        "minimum_macro_gain": gain is not None and gain >= config["gate"][
            "minimum_relative_macro_error_gain_vs_reference"
        ],
        "minimum_subject_wins": wins >= config["gate"][
            "minimum_subject_wins_vs_reference"
        ],
        "paired_macro_interval_lower_above_zero": interval[
            "absolute_reduction_interval_95"
        ][0] > 0,
        "macro_not_worse_than_raw_mean": row["subject_balanced_macro_error"] <= raw_mean[
            "subject_balanced_macro_error"
        ],
        "maximum_subject_regret_below_raw_mean": interval[
            "maximum_subject_regret"
        ] < raw_interval["maximum_subject_regret"],
        "brier_nonregression": row["subject_balanced_brier"] <= (
            reference["subject_balanced_brier"]
            + config["gate"]["maximum_brier_increase_vs_reference"]
        ),
        "onset_nonregression": row["mean_onset_delay_seconds_censored"] <= (
            reference["mean_onset_delay_seconds_censored"]
            + config["gate"]["maximum_event_bearing_onset_delay_increase_seconds"]
        ),
        "false_alarm_nonregression": row["false_alarms_per_non_fog_minute"] <= (
            reference["false_alarms_per_non_fog_minute"]
            + config["gate"]["maximum_false_alarms_per_non_fog_minute_increase"]
        ),
        "full_primary_denominator": row["full_primary_subject_denominator"],
        "exact_event_bearing_onset_denominator": row["event_bearing_subject_count"] == 8,
    }
    return {
        "passed": all(checks.values()), "relative_macro_gain": gain,
        "subject_wins": wins, "macro_interval": interval,
        "maximum_subject_regret_of_raw_mean": raw_interval["maximum_subject_regret"],
        "relative_macro_change_vs_raw_mean": (
            (
                float(raw_mean["subject_balanced_macro_error"])
                - float(row["subject_balanced_macro_error"])
            ) / float(raw_mean["subject_balanced_macro_error"])
            if float(raw_mean["subject_balanced_macro_error"]) > 0 else None
        ),
        "checks": checks,
    }


def run_robust_raw_pooling(
    source_windows: FogStarWindows,
    config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Run one bounded exploratory replay without opening a nonfit outcome."""
    validate_config(dict(config))
    _validate_parent(parent_result, config)
    windows = fit_subject_windows(source_windows)
    features = _node_features(windows)
    count, nodes = len(windows.labels), len(NODE_NAMES)
    names = ("uncalibrated_probability_mean", *CANDIDATES)
    predictions = {name: np.full(count, np.nan) for name in names}
    thresholds = {name: np.full(count, np.nan) for name in names}
    ranges = np.full(count, np.nan)
    deviations = np.full(count, np.nan)
    available_counts = np.full(count, -1, dtype=np.int8)
    fallback = np.zeros(count, dtype=bool)
    folds: list[dict[str, Any]] = []
    clip = tuple(float(value) for value in config["node_models"]["probability_clip"])
    for held_subject in FIT_SUBJECTS:
        held = np.flatnonzero(windows.subjects == held_subject)
        train = np.flatnonzero(windows.subjects != held_subject)
        inner_raw, inner_model_sha = _inner_oof_node_probabilities(
            windows, train, features, config,
        )
        held_raw = np.empty((len(held), nodes), dtype=np.float64)
        model_digest = hashlib.sha256()
        for node in range(nodes):
            model = _fit_model(features[node], windows, train, config)
            held_raw[:, node] = _predict(model, features[node][held], config)
            for value in (model.mean, model.scale, model.coefficients):
                model_digest.update(np.asarray(value, dtype="<f8").tobytes())
        raw_thresholds = np.asarray([
            _threshold_value(
                windows.labels[train], inner_raw[:, node], windows.subjects[train], config,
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
        ranking = tuple(np.argsort(raw_scores, kind="stable").tolist())
        selected = ranking[0]
        inner_mean = _available_mean(inner_raw, windows.available[train], ranking)
        held_mean = _available_mean(held_raw, windows.available[held], ranking)
        mean_threshold = _threshold_value(
            windows.labels[train], inner_mean, windows.subjects[train], config,
        )
        predictions["uncalibrated_probability_mean"][held] = held_mean
        thresholds["uncalibrated_probability_mean"][held] = mean_threshold
        for name, kind in (
            ("probability_median", "median"), ("logit_mean", "logit_mean"),
        ):
            inner_value = _available_reduce(
                inner_raw, windows.available[train], ranking,
                kind=kind, probability_clip=clip,
            )
            held_value = _available_reduce(
                held_raw, windows.available[held], ranking,
                kind=kind, probability_clip=clip,
            )
            candidate = _candidate_row(inner_value, windows, train, config)
            predictions[name][held] = held_value
            thresholds[name][held] = candidate["threshold"]
        inner_fixed, held_fixed = inner_raw[:, selected], held_raw[:, selected]
        shrink_rows = []
        for raw_alpha in config["arms"]["raw_safe_convex_shrinkage"]["alpha_grid"]:
            alpha = float(raw_alpha)
            candidate = _candidate_row(
                (1.0 - alpha) * inner_fixed + alpha * inner_mean,
                windows, train, config,
            )
            shrink_rows.append({"alpha": alpha, **candidate})
        shrink = min(shrink_rows, key=lambda row: (
            row["worst_subject_macro_error"], row["mean_subject_macro_error"],
            row["alpha"],
        ))
        alpha = float(shrink["alpha"])
        predictions["raw_safe_convex_shrinkage"][held] = (
            (1.0 - alpha) * held_fixed + alpha * held_mean
        )
        thresholds["raw_safe_convex_shrinkage"][held] = shrink["threshold"]
        inner_range, _, _ = _disagreement(inner_raw, windows.available[train])
        held_range, held_std, held_count = _disagreement(
            held_raw, windows.available[held],
        )
        gate_rows = []
        for raw_quantile in config["arms"][
            "disagreement_gated_fixed_fallback"
        ]["threshold_quantile_grid"]:
            quantile = float(raw_quantile)
            disagreement_threshold = float(np.quantile(inner_range, quantile))
            inner_value = np.where(
                inner_range <= disagreement_threshold, inner_mean, inner_fixed,
            )
            candidate = _candidate_row(inner_value, windows, train, config)
            gate_rows.append({
                "quantile": quantile,
                "disagreement_threshold": disagreement_threshold,
                "inner_mean_fraction": float(np.mean(
                    inner_range <= disagreement_threshold
                )),
                **candidate,
            })
        gate = min(gate_rows, key=lambda row: (
            row["worst_subject_macro_error"], row["mean_subject_macro_error"],
            row["quantile"],
        ))
        use_fixed = held_range > float(gate["disagreement_threshold"])
        predictions["disagreement_gated_fixed_fallback"][held] = np.where(
            use_fixed, held_fixed, held_mean,
        )
        thresholds["disagreement_gated_fixed_fallback"][held] = gate["threshold"]
        ranges[held], deviations[held], available_counts[held] = (
            held_range, held_std, held_count
        )
        fallback[held] = use_fixed
        folds.append({
            "held_subject": held_subject,
            "train_subjects": [s for s in FIT_SUBJECTS if s != held_subject],
            "inner_folds": len(FIT_SUBJECTS) - 1,
            "inner_oof_windows": len(train), "held_windows": len(held),
            "inner_node_model_bundle_sha256": inner_model_sha,
            "outer_node_model_bundle_sha256": model_digest.hexdigest(),
            "raw_node_ranking": [NODE_NAMES[node] for node in ranking],
            "raw_node_thresholds": {
                NODE_NAMES[node]: float(raw_thresholds[node]) for node in range(nodes)
            },
            "raw_mean_threshold": mean_threshold,
            "selected_shrinkage_alpha": alpha,
            "shrinkage_candidates": shrink_rows,
            "selected_disagreement_quantile": float(gate["quantile"]),
            "selected_disagreement_threshold": float(gate["disagreement_threshold"]),
            "disagreement_candidates": gate_rows,
            "held_mean_probability_range": float(np.mean(held_range)),
            "held_fallback_fraction": float(np.mean(use_fixed)),
        })
    if any(not np.all(np.isfinite(value)) for value in (*predictions.values(), *thresholds.values())):
        raise RuntimeError("FoG-STAR robust-pooling predictions are incomplete")
    if not np.all(np.isfinite(ranges)) or np.any(available_counts < 0):
        raise RuntimeError("FoG-STAR robust-pooling diagnostic roster is incomplete")
    work = _work(count, config)
    rows = []
    for name in names:
        row = _score(name, windows, predictions[name], thresholds[name], work[name])
        row.update(_calibration_metrics(windows.labels, predictions[name], windows.subjects))
        row["admission_eligible"] = False
        rows.append(row)
    by_name = {row["arm"]: row for row in rows}
    parent_raw = _parent_arm(parent_result, config["parent"]["required_raw_mean"])
    reproduced = by_name["uncalibrated_probability_mean"]
    exact_keys = ("prediction_sha256",)
    if any(reproduced[key] != parent_raw[key] for key in exact_keys) or any(
        left["prediction_sha256"] != right["prediction_sha256"]
        or left["threshold_sha256"] != right["threshold_sha256"]
        for left, right in zip(reproduced["per_subject"], parent_raw["per_subject"], strict=True)
    ):
        raise RuntimeError("FoG-STAR robust-pooling raw-mean parent did not reproduce")
    reference = _parent_arm(parent_result, config["parent"]["required_reference"])
    gates = {
        name: _gate(by_name[name], reference, reproduced, config) for name in CANDIDATES
    }
    reference_subjects = {int(row["subject"]): row for row in reference["per_subject"]}
    raw_subjects = {int(row["subject"]): row for row in reproduced["per_subject"]}
    subject_rows = []
    for subject in FIT_SUBJECTS:
        chosen = windows.subjects == subject
        subject_rows.append({
            "subject": subject, "windows": int(np.count_nonzero(chosen)),
            "positive_windows": int(np.count_nonzero(windows.labels[chosen])),
            "mean_probability_range": float(np.mean(ranges[chosen])),
            "mean_probability_std": float(np.mean(deviations[chosen])),
            "mean_available_nodes": float(np.mean(available_counts[chosen])),
            "fallback_fraction": float(np.mean(fallback[chosen])),
            "raw_mean_absolute_macro_gain": float(
                reference_subjects[subject]["macro_error"]
                - raw_subjects[subject]["macro_error"]
            ),
        })
    disagreement_values = np.asarray([
        row["mean_probability_range"] for row in subject_rows
    ])
    gain_values = np.asarray([
        row["raw_mean_absolute_macro_gain"] for row in subject_rows
    ])
    passing = [name for name in CANDIDATES if gates[name]["passed"]]
    decision = (
        "FREEZE_SMALLEST_ROBUST_POOLING_RULE_FOR_INDEPENDENT_SOURCE_VALIDATION"
        if passing else "CLOSE_FOGSTAR_MAIN_ROUTE_AND_RANK_INDEPENDENT_REAL_TASKS"
    )
    return {
        "schema": "autorole.fogstar-robust-raw-pooling-result.v1",
        "decision": decision,
        "selected_passing_candidate": passing[0] if passing else None,
        "reference": {
            "arm": config["parent"]["required_reference"],
            "source": "hash_bound_parent_result", "no_metric_or_subject_stitching": True,
        },
        "parent_raw_mean_exactly_reproduced": True,
        "gates": gates, "outer_folds": folds, "arms": rows,
        "diagnostics": {
            "same_cut_observables_only": True,
            "post_outcome_exploratory": True,
            "subject_probability_range_vs_raw_macro_gain_pearson": _pearson(
                disagreement_values, gain_values,
            ),
            "per_subject": subject_rows,
        },
        "window_counts": {
            "fit": count, "positive": int(np.count_nonzero(windows.labels)),
            "subjects": len(FIT_SUBJECTS),
        },
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["CANDIDATES", "run_robust_raw_pooling"]
