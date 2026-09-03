"""Validation gate and root-cause decomposition for the Örebro pilot."""

from __future__ import annotations

from itertools import product
from typing import Any, Mapping

import numpy as np


def _cluster_interval(differences: np.ndarray) -> list[float]:
    if differences.ndim != 1 or differences.size < 2 or not np.all(np.isfinite(differences)):
        raise ValueError("paired cluster interval requires at least two finite experiments")
    means = np.asarray([
        np.mean(differences[list(sample)])
        for sample in product(range(len(differences)), repeat=len(differences))
    ])
    return np.quantile(means, [0.025, 0.975], method="linear").tolist()


def evaluate_orebro_validation(
    candidate_train: Mapping[str, Any],
    candidate: Mapping[str, Any],
    matrix_rows: list[dict[str, Any]],
    full_map_rows: list[dict[str, Any]],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    eligible_controls = [
        row for row in matrix_rows
        if row["partition"] == "validation"
        and row["arm"] in {"exact_train_static", "round_robin_cache"}
        and row["recipe"]["window_seconds"] == candidate["recipe"]["window_seconds"]
        and row["reporter_budget"] == candidate["reporter_budget"]
    ]
    comparisons = []
    for candidate_case in candidate["experiments"]:
        identifier = candidate_case["experiment_id"]
        controls = [
            (row, next(item for item in row["experiments"] if item["experiment_id"] == identifier))
            for row in eligible_controls
        ]
        reference_row, reference_case = min(
            controls,
            key=lambda pair: (
                pair[1]["mean_grid_error"], pair[0]["arm"], pair[0]["recipe_id"]
            ),
        )
        reference_loss = float(reference_case["mean_grid_error"])
        candidate_loss = float(candidate_case["mean_grid_error"])
        gain = (
            1.0 - candidate_loss / reference_loss
            if reference_loss > 0.0
            else 0.0 if candidate_loss == 0.0 else -1.0
        )
        comparisons.append({
            "experiment_id": identifier,
            "candidate_mean_grid_error": candidate_loss,
            "reference_mean_grid_error": reference_loss,
            "gain": float(gain),
            "reference_arm": reference_row["arm"],
            "reference_recipe_id": reference_row["recipe_id"],
            "candidate_work": candidate_case["work"],
            "reference_work": reference_case["work"],
            "equal_sensing_samples": (
                candidate_case["work"]["sensing_samples"]
                == reference_case["work"]["sensing_samples"]
            ),
            "equal_report_payload_bytes": (
                candidate_case["work"]["report_payload_bytes"]
                == reference_case["work"]["report_payload_bytes"]
            ),
            "compute_proxy_ratio": (
                candidate_case["work"]["compute_proxy_ops"]
                / reference_case["work"]["compute_proxy_ops"]
            ),
        })
    gains = np.asarray([row["gain"] for row in comparisons])
    absolute = np.asarray([
        row["reference_mean_grid_error"] - row["candidate_mean_grid_error"]
        for row in comparisons
    ])
    checks = {
        "mean_gain": float(np.mean(gains)) >= float(gate["minimum_mean_gain"]),
        "positive_validation_experiments": int(np.sum(gains > 0.0))
        >= int(gate["minimum_positive_validation_experiments"]),
        "per_experiment_gain": int(np.sum(gains >= float(gate["minimum_mean_gain"])))
        >= int(gate["minimum_experiments_meeting_gain"]),
        "equal_sensing_samples": all(row["equal_sensing_samples"] for row in comparisons),
        "equal_report_payload_bytes": all(
            row["equal_report_payload_bytes"] for row in comparisons
        ),
        "compute_proxy": all(
            row["compute_proxy_ratio"] <= float(gate["maximum_compute_proxy_ratio"])
            for row in comparisons
        ),
    }
    best_full = min(
        (row for row in full_map_rows if row["partition"] == "validation"),
        key=lambda row: (row["mean_grid_error"], row["recipe_id"]),
    )
    same_controls = [
        row for row in eligible_controls if row["recipe_id"] == candidate["recipe_id"]
    ]
    same_reference = min(same_controls, key=lambda row: (row["mean_grid_error"], row["arm"]))
    same_gain = 1.0 - candidate["mean_grid_error"] / same_reference["mean_grid_error"]
    reference_mean = float(np.mean([row["reference_mean_grid_error"] for row in comparisons]))
    feature_headroom = 1.0 - best_full["mean_grid_error"] / reference_mean
    if all(checks.values()):
        decision = "PROMOTE_OREBRO_NATIVE_DYNAMIC_ACQUISITION_TO_FRESH_TEST"
    elif feature_headroom >= float(gate["minimum_mean_gain"]):
        decision = "REWORK_ACQUISITION_SELECTOR_WITH_NATIVE_FEATURE_HEADROOM"
    elif same_gain >= float(gate["minimum_mean_gain"]):
        decision = "FEATURE_CHOICE_DOMINATES_CURRENT_ACQUISITION_GAIN"
    else:
        decision = "CLOSE_CURRENT_SCORE_PROBE_AND_RESEARCH_NATIVE_EVENT_BELIEF"
    return {
        "decision": decision,
        "validation_reference_comparisons": comparisons,
        "gate": {
            "decision": "PASS" if all(checks.values()) else "STOP_OR_REWORK",
            "checks": checks,
            "mean_gain": float(np.mean(gains)),
            "paired_absolute_effect_grid_cells": float(np.mean(absolute)),
            "paired_absolute_effect_cluster_interval": _cluster_interval(absolute),
            "per_experiment_gains": gains.tolist(),
        },
        "root_cause": {
            "best_current_all_node_feature_recipe": best_full["recipe_id"],
            "best_current_all_node_feature_mean_grid_error": best_full["mean_grid_error"],
            "strongest_casewise_control_mean_grid_error": reference_mean,
            "feature_map_headroom_over_casewise_control": float(feature_headroom),
            "same_feature_dynamic_gain": float(same_gain),
            "candidate_train_to_validation_error_ratio": float(
                candidate["mean_grid_error"] / candidate_train["mean_grid_error"]
            ),
            "decomposition": "feature_localization_vs_acquisition_selector_vs_condition_transfer",
        },
    }


__all__ = ["evaluate_orebro_validation"]
