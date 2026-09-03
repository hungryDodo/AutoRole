"""Whole-arm gate and root-cause summaries for temporal-summary validation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.spatial_event_temporal_summary_validation_config import (
    ARMS,
    CELLS,
    PHASES,
    PROFILES,
    VALIDATION_SEEDS,
)


PRIMARY = "primary_ewma_a3_4_spatial_moment_cadence8"
RAW_MOMENT = "raw_spatial_moment_cadence8"
RAW_EXACT = "raw_exact_topk_cadence8"
EWMA_EXACT = "diagnostic_ewma_a3_4_exact_topk_cadence8"
FIR_MOMENT = "diagnostic_fir_mean_w4_spatial_moment_cadence8"
WRONG = "control_wrong_coordinate_ewma_a3_4_moment_cadence8"
LAGGED = "control_causal_node_lag_ewma_a3_4_moment_cadence8"


def _gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1e-12)


def _frames(row: Mapping[str, Any]) -> int:
    work = row["work"]
    return int(work["tx_frame_bytes"]) + int(work["rx_frame_bytes"])


def _listen(row: Mapping[str, Any]) -> int:
    return int(row["work"]["scheduled_receive_window_us"])


def _mean(rows: Iterable[Mapping[str, Any]], field: str) -> float:
    values = [float(row[field]) for row in rows]
    if not values or not all(np.isfinite(values)):
        raise ValueError(f"cannot summarize missing or non-finite field {field}")
    return float(np.mean(values))


def _axis_rows(
    comparisons: list[dict[str, Any]], field: str, values: Iterable[Any], threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for value in values:
        selected = [row for row in comparisons if row[field] == value]
        if not selected:
            raise ValueError(f"validation root-cause axis has no rows: {field}={value}")
        gain = _mean(selected, "task_gain_vs_whole_raw_reference")
        rows.append({
            field: value,
            "case_count": len(selected),
            "mean_task_gain": gain,
            "mean_frame_reduction": _mean(selected, "frame_byte_reduction"),
            "mean_actual_listen_reduction": _mean(selected, "actual_listen_reduction"),
            "passed": bool(gain >= threshold),
        })
    return rows


def evaluate_temporal_summary_validation(
    arm_rows: list[dict[str, Any]], config: Mapping[str, Any],
) -> dict[str, Any]:
    identity = ("transport_profile", "phase_offset", "density", "budget_id", "event_seed")
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in arm_rows:
        key = tuple(row[name] for name in identity)
        arm = str(row["arm"])
        if arm in groups[key]:
            raise ValueError("validation arm row is duplicated")
        groups[key][arm] = row
    if len(groups) != config["validation_matrix"]["expected_case_groups"]:
        raise ValueError("validation case-group denominator changed")

    comparisons = []
    for key, arms in sorted(groups.items()):
        if tuple(sorted(arms)) != tuple(sorted(ARMS)):
            raise ValueError("validation case lacks a frozen parallel arm")
        denominators = {int(row["active_target_steps"]) for row in arms.values()}
        if len(denominators) != 1:
            raise ValueError("validation case has mismatched task denominators")
        raw_name, raw = min(
            ((name, arms[name]) for name in (RAW_MOMENT, RAW_EXACT)),
            key=lambda item: (float(item[1]["mean_loss"]), item[0]),
        )
        candidate = arms[PRIMARY]
        if (
            int(candidate["work"]["low_rate_sensing_attempts"])
            != int(raw["work"]["low_rate_sensing_attempts"])
            or int(candidate["low_rate_sensing_realized"])
            != int(raw["low_rate_sensing_realized"])
        ):
            raise ValueError("primary and whole reference do not match low-rate sensing")
        frame_reduction = 1.0 - _frames(candidate) / max(_frames(raw), 1)
        listen_reduction = 1.0 - _listen(candidate) / max(_listen(raw), 1)
        values = dict(zip(identity, key, strict=True))
        comparisons.append({
            **values,
            "reference_arm": raw_name,
            "reference_loss": float(raw["mean_loss"]),
            "primary_loss": float(candidate["mean_loss"]),
            "task_gain_vs_whole_raw_reference": _gain(
                float(raw["mean_loss"]), float(candidate["mean_loss"])
            ),
            "frame_byte_reduction": frame_reduction,
            "actual_listen_reduction": listen_reduction,
            "gain_over_wrong_coordinates": _gain(
                float(arms[WRONG]["mean_loss"]), float(candidate["mean_loss"])
            ),
            "gain_over_causal_node_lag": _gain(
                float(arms[LAGGED]["mean_loss"]), float(candidate["mean_loss"])
            ),
            "temporal_filter_effect_vs_raw_moment": _gain(
                float(arms[RAW_MOMENT]["mean_loss"]), float(candidate["mean_loss"])
            ),
            "exact_codec_gain_over_primary_moment": _gain(
                float(candidate["mean_loss"]), float(arms[EWMA_EXACT]["mean_loss"])
            ),
            "primary_ewma_gain_over_fir4_moment": _gain(
                float(arms[FIR_MOMENT]["mean_loss"]), float(candidate["mean_loss"])
            ),
            "active_target_steps": next(iter(denominators)),
            "reference_frame_bytes": _frames(raw),
            "primary_frame_bytes": _frames(candidate),
            "reference_actual_listen_us": _listen(raw),
            "primary_actual_listen_us": _listen(candidate),
            "reference_assignment_failures": int(raw["assignment_failures"]),
            "primary_assignment_failures": int(candidate["assignment_failures"]),
        })

    gate = config["gate"]
    by_profile = {}
    for profile in PROFILES:
        rows = [row for row in comparisons if row["transport_profile"] == profile]
        if len(rows) != len(PHASES) * len(VALIDATION_SEEDS) * len(CELLS):
            raise ValueError("validation profile lacks its complete paired matrix")
        reference_frames = sum(row["reference_frame_bytes"] for row in rows)
        primary_frames = sum(row["primary_frame_bytes"] for row in rows)
        reference_listen = sum(row["reference_actual_listen_us"] for row in rows)
        primary_listen = sum(row["primary_actual_listen_us"] for row in rows)
        by_profile[profile] = {
            "case_count": len(rows),
            "mean_task_gain": _mean(rows, "task_gain_vs_whole_raw_reference"),
            "pooled_frame_reduction": 1.0 - primary_frames / max(reference_frames, 1),
            "pooled_actual_listen_reduction": (
                1.0 - primary_listen / max(reference_listen, 1)
            ),
            "mean_case_frame_reduction": _mean(rows, "frame_byte_reduction"),
            "mean_case_actual_listen_reduction": _mean(rows, "actual_listen_reduction"),
            "frame_nonincrease_cases": sum(
                row["primary_frame_bytes"] <= row["reference_frame_bytes"] for row in rows
            ),
            "actual_listen_nonincrease_cases": sum(
                row["primary_actual_listen_us"] <= row["reference_actual_listen_us"]
                for row in rows
            ),
            "mean_gain_over_wrong_coordinates": _mean(rows, "gain_over_wrong_coordinates"),
            "mean_gain_over_causal_node_lag": _mean(rows, "gain_over_causal_node_lag"),
            "mean_temporal_filter_effect_vs_raw_moment": _mean(
                rows, "temporal_filter_effect_vs_raw_moment"
            ),
            "mean_exact_codec_gain_over_primary_moment": _mean(
                rows, "exact_codec_gain_over_primary_moment"
            ),
            "mean_primary_ewma_gain_over_fir4_moment": _mean(
                rows, "primary_ewma_gain_over_fir4_moment"
            ),
            "assignment_failure_difference": int(sum(
                row["primary_assignment_failures"] - row["reference_assignment_failures"]
                for row in rows
            )),
        }

    no_loss_rows = [row for row in comparisons if row["transport_profile"] == "no_loss"]
    phase_rows = _axis_rows(
        no_loss_rows, "phase_offset", PHASES, gate["minimum_phase_mean_task_gain"]
    )
    seed_rows = _axis_rows(
        no_loss_rows, "event_seed", VALIDATION_SEEDS, gate["minimum_seed_mean_task_gain"]
    )
    cell_values = tuple(f"{density}:{budget}" for density, budget, _ in CELLS)
    for row in no_loss_rows:
        row["cell_id"] = f"{row['density']}:{row['budget_id']}"
    cell_rows = _axis_rows(
        no_loss_rows, "cell_id", cell_values, gate["minimum_cell_mean_task_gain"]
    )
    passing_phases = sum(row["passed"] for row in phase_rows)
    passing_seeds = sum(row["passed"] for row in seed_rows)
    passing_cells = sum(row["passed"] for row in cell_rows)
    no_loss = by_profile["no_loss"]
    stress = by_profile["synthetic_stress"]
    no_loss_task_pass = bool(
        no_loss["mean_task_gain"] >= gate["minimum_mean_task_gain_vs_whole_raw_reference"]
        and passing_phases >= gate["minimum_passing_phases"]
        and passing_seeds >= gate["minimum_passing_seeds"]
        and passing_cells >= gate["minimum_passing_cells"]
    )
    no_loss_work_pass = bool(
        no_loss["pooled_frame_reduction"] >= 0.0
        and no_loss["pooled_actual_listen_reduction"] >= 0.0
    )
    spatial_pass = bool(
        no_loss["mean_gain_over_wrong_coordinates"]
        >= gate["minimum_gain_over_wrong_coordinates"]
        and no_loss["mean_gain_over_causal_node_lag"]
        >= gate["minimum_gain_over_causal_node_lag"]
    )
    stress_pass = bool(
        stress["mean_task_gain"] >= gate["minimum_stress_mean_task_gain"]
        and stress["pooled_frame_reduction"] >= 0.0
        and stress["pooled_actual_listen_reduction"] >= 0.0
    )
    passed = no_loss_task_pass and no_loss_work_pass and spatial_pass and stress_pass

    diagnostic_gains = {}
    for name in (EWMA_EXACT, FIR_MOMENT):
        rows = []
        for key, arms in groups.items():
            if key[0] != "no_loss":
                continue
            raw = min(
                (arms[RAW_MOMENT], arms[RAW_EXACT]),
                key=lambda row: (float(row["mean_loss"]), str(row["arm"])),
            )
            rows.append(_gain(float(raw["mean_loss"]), float(arms[name]["mean_loss"])))
        diagnostic_gains[name] = float(np.mean(rows))

    if passed:
        decision = "GO_DEFINE_FRESH_FREIBURG_TEMPORAL_DEPLOYMENT_BOUNDARY"
    elif no_loss_task_pass and no_loss_work_pass and not spatial_pass:
        decision = "RETAIN_TEMPORAL_CONTROLLER_DROP_SPATIAL_CLAIM"
    elif no_loss_task_pass and no_loss_work_pass and not stress_pass:
        decision = "REWORK_LOSS_ROBUST_SUMMARY_WITHOUT_VALIDATION_RESELECTION"
    elif max(diagnostic_gains.values()) >= gate["minimum_mean_task_gain_vs_whole_raw_reference"]:
        decision = "PRIMARY_FAILED_SECONDARY_DIAGNOSTIC_POSITIVE_DO_NOT_RESELECT"
    else:
        decision = "PIVOT_REAL_LABELLED_EVENT_ROUTE_AFTER_ROOT_CAUSE_AUDIT"

    paired_stress_delta = []
    no_loss_map = {
        (row["phase_offset"], row["density"], row["budget_id"], row["event_seed"]): row
        for row in comparisons if row["transport_profile"] == "no_loss"
    }
    for row in comparisons:
        if row["transport_profile"] != "synthetic_stress":
            continue
        paired = no_loss_map[(
            row["phase_offset"], row["density"], row["budget_id"], row["event_seed"]
        )]
        paired_stress_delta.append(row["primary_loss"] - paired["primary_loss"])
    root_cause = {
        "mean_primary_loss_increase_under_stress": float(np.mean(paired_stress_delta)),
        "phase_rows": phase_rows,
        "seed_rows": seed_rows,
        "cell_rows": cell_rows,
        "diagnostic_no_loss_gains_vs_whole_raw_reference": diagnostic_gains,
        "interpretation_axes": dict(config["root_cause_decomposition"]),
    }
    return {
        "decision": decision,
        "passed": passed,
        "comparisons": comparisons,
        "profile_summaries": by_profile,
        "passing_phases": passing_phases,
        "passing_seeds": passing_seeds,
        "passing_cells": passing_cells,
        "no_loss_task_passed": no_loss_task_pass,
        "no_loss_work_passed": no_loss_work_pass,
        "spatial_controls_passed": spatial_pass,
        "stress_passed": stress_pass,
        "root_cause": root_cause,
        "post_outcome_diagnostic_promotion_permitted": False,
    }


__all__ = ["evaluate_temporal_summary_validation"]
