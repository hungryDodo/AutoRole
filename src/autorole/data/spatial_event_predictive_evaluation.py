"""Whole-arm gate and root-cause decomposition for predictive event beliefs."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_predictive_config import (
    ALL_ARMS,
    CANDIDATE_ARMS,
    CELLS,
    PHASES,
    TUNE_SEEDS,
)


def _gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1.0e-12)


def _frame_bytes(row: Mapping[str, Any]) -> int:
    return int(row["work"]["tx_frame_bytes"]) + int(row["work"]["rx_frame_bytes"])


def _listen_us(row: Mapping[str, Any]) -> int:
    return int(row["work"]["scheduled_receive_window_us"])


def evaluate_predictive_matrix(
    rows: list[dict[str, Any]], gate: Mapping[str, Any],
) -> dict[str, Any]:
    keys = ("density", "budget_id", "phase_offset", "event_seed")
    groups: dict[tuple[object, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        arms = groups.setdefault(key, {})
        if row["arm"] in arms:
            raise ValueError("predictive matrix contains a duplicate whole arm")
        arms[row["arm"]] = row
    if len(groups) != 120 or any(set(arms) != set(ALL_ARMS) for arms in groups.values()):
        raise ValueError("predictive matrix is missing a case or arm")
    comparisons: list[dict[str, Any]] = []
    opportunities: list[dict[str, Any]] = []
    for key, arms in sorted(groups.items()):
        denominators = {int(row["active_target_steps"]) for row in arms.values()}
        if len(denominators) != 1 or next(iter(denominators)) <= 0:
            raise ValueError("predictive arms do not share a full active denominator")
        reference_name = min(
            ("raw_current_spatial_moment", "raw_current_exact_topk"),
            key=lambda name: (arms[name]["mean_loss"], name),
        )
        reference = arms[reference_name]
        for mechanism in CANDIDATE_ARMS:
            candidate = arms[mechanism]
            comparisons.append({
                **dict(zip(keys, key, strict=True)),
                "mechanism": mechanism,
                "reference_arm": reference_name,
                "reference_loss": reference["mean_loss"],
                "candidate_loss": candidate["mean_loss"],
                "task_gain": _gain(reference["mean_loss"], candidate["mean_loss"]),
                "phase_zero": key[2] == 0,
                "candidate_frame_bytes": _frame_bytes(candidate),
                "reference_frame_bytes": _frame_bytes(reference),
                "candidate_listen_us": _listen_us(candidate),
                "reference_listen_us": _listen_us(reference),
                "case_frame_nonincrease": _frame_bytes(candidate) <= _frame_bytes(reference),
                "case_listen_nonincrease": _listen_us(candidate) <= _listen_us(reference),
                "active_target_steps": candidate["active_target_steps"],
                "mean_prediction_error_over_sigma": candidate[
                    "mean_prediction_error_over_sigma"
                ],
                "action_change_rate": candidate["action_change_rate"],
                "mean_requested_reporter_dwell_steps": candidate[
                    "mean_requested_reporter_dwell_steps"
                ],
            })
        opportunities.append({
            **dict(zip(keys, key, strict=True)),
            "reference_arm": reference_name,
            "reference_loss": reference["mean_loss"],
            "position_only_moment_gain": _gain(
                reference["mean_loss"], arms["position_only_spatial_moment"]["mean_loss"]
            ),
            "position_only_topk_gain": _gain(
                reference["mean_loss"], arms["position_only_exact_topk"]["mean_loss"]
            ),
            "privileged_current_truth_center_gain": _gain(
                reference["mean_loss"], arms["privileged_current_truth_center"]["mean_loss"]
            ),
            "illegal_cadence_action_oracle_gain": _gain(
                reference["mean_loss"], arms["illegal_cadence_action_oracle"]["mean_loss"]
            ),
            "expected_capture_topk_vs_moment_gain": _gain(
                arms["kalman_expected_capture_spatial_moment"]["mean_loss"],
                arms["kalman_expected_capture_exact_topk"]["mean_loss"],
            ),
        })
    summaries: list[dict[str, Any]] = []
    for mechanism in CANDIDATE_ARMS:
        local = [row for row in comparisons if row["mechanism"] == mechanism]
        phase_rows = [{
            "phase_offset": phase,
            "mean_task_gain": float(np.mean([
                row["task_gain"] for row in local if row["phase_offset"] == phase
            ])),
        } for phase in PHASES]
        seed_rows = [{
            "event_seed": seed,
            "mean_task_gain": float(np.mean([
                row["task_gain"] for row in local if row["event_seed"] == seed
            ])),
        } for seed in TUNE_SEEDS]
        cell_rows = []
        for density, budget_id, _ in CELLS:
            subset = [
                row for row in local
                if row["density"] == density and row["budget_id"] == budget_id
            ]
            cell_rows.append({
                "density": density,
                "budget_id": budget_id,
                "mean_task_gain": float(np.mean([row["task_gain"] for row in subset])),
            })
        candidate_frames = sum(row["candidate_frame_bytes"] for row in local)
        reference_frames = sum(row["reference_frame_bytes"] for row in local)
        candidate_listen = sum(row["candidate_listen_us"] for row in local)
        reference_listen = sum(row["reference_listen_us"] for row in local)
        mean_gain = float(np.mean([row["task_gain"] for row in local]))
        phase_zero_gain = phase_rows[0]["mean_task_gain"]
        positive_phases = sum(row["mean_task_gain"] > 0.0 for row in phase_rows)
        positive_seeds = sum(row["mean_task_gain"] > 0.0 for row in seed_rows)
        positive_cells = sum(row["mean_task_gain"] > 0.0 for row in cell_rows)
        frame_nonincrease = candidate_frames <= reference_frames
        listen_nonincrease = candidate_listen <= reference_listen
        passed = bool(
            mean_gain >= float(gate["minimum_mean_task_gain"])
            and phase_zero_gain >= 0.0
            and positive_phases >= int(gate["minimum_positive_phase_count"])
            and positive_seeds >= int(gate["minimum_positive_seed_count"])
            and positive_cells >= int(gate["minimum_positive_cell_count"])
            and frame_nonincrease
            and listen_nonincrease
        )
        errors = [
            row["mean_prediction_error_over_sigma"]
            for row in local
            if row["mean_prediction_error_over_sigma"] is not None
        ]
        summaries.append({
            "mechanism": mechanism,
            "mean_task_gain": mean_gain,
            "worst_phase_gain": min(row["mean_task_gain"] for row in phase_rows),
            "phase_zero_gain": phase_zero_gain,
            "positive_phase_count": positive_phases,
            "positive_seed_count": positive_seeds,
            "positive_cell_count": positive_cells,
            "phase_rows": phase_rows,
            "seed_rows": seed_rows,
            "cell_rows": cell_rows,
            "pooled_frame_byte_reduction": 1.0 - candidate_frames / max(reference_frames, 1),
            "pooled_listen_reduction": 1.0 - candidate_listen / max(reference_listen, 1),
            "frame_nonincrease_case_count": sum(row["case_frame_nonincrease"] for row in local),
            "listen_nonincrease_case_count": sum(row["case_listen_nonincrease"] for row in local),
            "mean_prediction_error_over_sigma": float(np.mean(errors)) if errors else None,
            "mean_action_change_rate": float(np.mean([
                row["action_change_rate"] for row in local
            ])),
            "mean_requested_reporter_dwell_steps": float(np.mean([
                row["mean_requested_reporter_dwell_steps"] for row in local
            ])),
            "passed": passed,
        })
    by_name = {row["mechanism"]: row for row in summaries}
    opportunity = {
        name: float(np.mean([row[name] for row in opportunities]))
        for name in (
            "position_only_moment_gain",
            "position_only_topk_gain",
            "privileged_current_truth_center_gain",
            "illegal_cadence_action_oracle_gain",
            "expected_capture_topk_vs_moment_gain",
        )
    }
    opportunity["privileged_positive_case_count"] = sum(
        row["privileged_current_truth_center_gain"] > 0.0 for row in opportunities
    )
    opportunity["oracle_positive_case_count"] = sum(
        row["illegal_cadence_action_oracle_gain"] > 0.0 for row in opportunities
    )
    direct_contrasts = {
        "alpha_beta_minus_position_only_topk_gain_points": (
            by_name["alpha_beta_exact_topk"]["mean_task_gain"]
            - opportunity["position_only_topk_gain"]
        ),
        "kalman_nearest_minus_alpha_beta_gain_points": (
            by_name["kalman_nearest_exact_topk"]["mean_task_gain"]
            - by_name["alpha_beta_exact_topk"]["mean_task_gain"]
        ),
        "expected_capture_minus_kalman_nearest_gain_points": (
            by_name["kalman_expected_capture_exact_topk"]["mean_task_gain"]
            - by_name["kalman_nearest_exact_topk"]["mean_task_gain"]
        ),
        "information_gain_minus_expected_capture_gain_points": (
            by_name["kalman_information_gain_exact_topk"]["mean_task_gain"]
            - by_name["kalman_expected_capture_exact_topk"]["mean_task_gain"]
        ),
    }
    passing = [row for row in summaries if row["passed"]]
    selected = min(passing, key=lambda row: (
        -row["worst_phase_gain"],
        -row["mean_task_gain"],
        -row["pooled_frame_byte_reduction"],
        row["mechanism"],
    ), default=None)
    if selected is not None:
        decision = "SELECT_PREDICTIVE_BELIEF_FOR_CONSUMED_VALIDATION_REPLAY"
    elif (
        opportunity["privileged_current_truth_center_gain"] >= 0.15
        and opportunity["illegal_cadence_action_oracle_gain"] >= 0.15
    ):
        decision = "PREDICTIVE_IMPLEMENTATIONS_FAIL_WITH_REMAINING_STATE_ESTIMATION_HEADROOM"
    else:
        decision = "FREIBURG_PREDICTIVE_TASK_HAS_INSUFFICIENT_REMAINING_HEADROOM"
    return {
        "decision": decision,
        "selected_mechanism": None if selected is None else selected["mechanism"],
        "paired_comparisons": comparisons,
        "mechanism_summaries": summaries,
        "opportunity_rows": opportunities,
        "opportunity_summary": opportunity,
        "root_cause_contrasts": direct_contrasts,
    }


__all__ = ["evaluate_predictive_matrix"]
