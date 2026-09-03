"""Paired evaluation for the Freiburg current-score spatial-likelihood audit."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_spatial_likelihood_config import (
    ARMS,
    CELLS,
    PHASES,
    TUNE_SEEDS,
)


LEGAL_CANDIDATES = ARMS[1:7]


def _gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1.0e-12)


def evaluate_spatial_likelihood_matrix(
    rows: list[dict[str, Any]], gate: Mapping[str, Any],
) -> dict[str, Any]:
    keys = ("density", "budget_id", "phase_offset", "event_seed")
    groups: dict[tuple[object, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if row["arm"] in groups.setdefault(key, {}):
            raise ValueError("spatial-likelihood matrix contains a duplicate arm")
        groups[key][row["arm"]] = row
    if len(groups) != 120 or any(set(group) != set(ARMS) for group in groups.values()):
        raise ValueError("spatial-likelihood matrix is incomplete")

    comparisons: list[dict[str, Any]] = []
    opportunities: list[dict[str, Any]] = []
    for key, arms in sorted(groups.items()):
        denominators = {int(row["active_target_steps"]) for row in arms.values()}
        environments = {row["environment_sha256"] for row in arms.values()}
        if len(denominators) != 1 or next(iter(denominators)) <= 0 or len(environments) != 1:
            raise ValueError("spatial-likelihood arms are not exactly paired")
        reference = arms[ARMS[0]]
        for name in LEGAL_CANDIDATES:
            candidate = arms[name]
            comparisons.append({
                **dict(zip(keys, key, strict=True)),
                "mechanism": name,
                "reference_loss": reference["mean_loss"],
                "candidate_loss": candidate["mean_loss"],
                "task_gain": _gain(reference["mean_loss"], candidate["mean_loss"]),
                "active_target_steps": candidate["active_target_steps"],
                "candidate_center_error_over_sigma": candidate[
                    "mean_current_center_error_over_sigma"
                ],
                "candidate_action_change_rate": candidate["action_change_rate"],
                "candidate_compute_proxy_ops": candidate["compute_proxy_ops"],
                "environment_sha256": candidate["environment_sha256"],
            })
        opportunities.append({
            **dict(zip(keys, key, strict=True)),
            "reference_loss": reference["mean_loss"],
            "privileged_loss": arms["privileged_current_center"]["mean_loss"],
            "privileged_gain": _gain(
                reference["mean_loss"], arms["privileged_current_center"]["mean_loss"]
            ),
        })

    summaries: list[dict[str, Any]] = []
    for name in LEGAL_CANDIDATES:
        local = [row for row in comparisons if row["mechanism"] == name]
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
        mean_gain = float(np.mean([row["task_gain"] for row in local]))
        positive_phases = sum(row["mean_task_gain"] > 0.0 for row in phase_rows)
        positive_seeds = sum(row["mean_task_gain"] > 0.0 for row in seed_rows)
        positive_cells = sum(row["mean_task_gain"] > 0.0 for row in cell_rows)
        passed = bool(
            mean_gain >= float(gate["minimum_mean_task_gain"])
            and positive_phases >= int(gate["minimum_positive_phase_count"])
            and positive_seeds >= int(gate["minimum_positive_seed_count"])
            and positive_cells >= int(gate["minimum_positive_cell_count"])
        )
        summaries.append({
            "mechanism": name,
            "mean_task_gain": mean_gain,
            "positive_case_count": sum(row["task_gain"] > 0.0 for row in local),
            "positive_phase_count": positive_phases,
            "positive_seed_count": positive_seeds,
            "positive_cell_count": positive_cells,
            "worst_phase_gain": min(row["mean_task_gain"] for row in phase_rows),
            "phase_rows": phase_rows,
            "seed_rows": seed_rows,
            "cell_rows": cell_rows,
            "mean_center_error_over_sigma": float(np.mean([
                row["candidate_center_error_over_sigma"] for row in local
                if row["candidate_center_error_over_sigma"] is not None
            ])),
            "mean_action_change_rate": float(np.mean([
                row["candidate_action_change_rate"] for row in local
            ])),
            "mean_compute_proxy_ops": float(np.mean([
                row["candidate_compute_proxy_ops"] for row in local
            ])),
            "passed": passed,
        })
    passing = [row for row in summaries if row["passed"]]
    selected = min(
        passing,
        key=lambda row: (-row["worst_phase_gain"], -row["mean_task_gain"], row["mechanism"]),
        default=None,
    )
    privileged_gain = float(np.mean([row["privileged_gain"] for row in opportunities]))
    if selected is not None:
        decision = "SPATIAL_LIKELIHOOD_MECHANISM_HAS_TRAIN_HEADROOM"
    elif privileged_gain >= float(gate["minimum_mean_task_gain"]):
        decision = "CLOSE_SPATIAL_DECODER_ONLY_REWORK_RETAIN_STATE_OR_TASK_GAP"
    else:
        decision = "FREIBURG_CURRENT_SCORE_TASK_HAS_INSUFFICIENT_SPATIAL_HEADROOM"
    by_name = {row["mechanism"]: row for row in summaries}
    return {
        "decision": decision,
        "selected_mechanism": None if selected is None else selected["mechanism"],
        "gate": {
            "decision": "PASS" if selected is not None else "STOP",
            "passing_mechanisms": [row["mechanism"] for row in passing],
        },
        "paired_comparisons": comparisons,
        "mechanism_summaries": summaries,
        "opportunity_rows": opportunities,
        "opportunity_summary": {
            "privileged_current_center_mean_gain": privileged_gain,
            "privileged_positive_case_count": sum(
                row["privileged_gain"] > 0.0 for row in opportunities
            ),
        },
        "root_cause_contrasts": {
            "weighted_centroid_minus_direct_gain_points": by_name[
                "topk_weighted_centroid"
            ]["mean_task_gain"],
            "medoid_minus_centroid_gain_points": (
                by_name["topk_weighted_medoid"]["mean_task_gain"]
                - by_name["topk_weighted_centroid"]["mean_task_gain"]
            ),
            "template_minus_centroid_gain_points": (
                by_name["topk_gaussian_template"]["mean_task_gain"]
                - by_name["topk_weighted_centroid"]["mean_task_gain"]
            ),
            "native_rank_minus_pure_rank_gain_points": (
                by_name["topk_rank_native_d2"]["mean_task_gain"]
                - by_name["topk_rank_pure_d2"]["mean_task_gain"]
            ),
            "node_bias_minus_native_rank_gain_points": (
                by_name["topk_rank_native_node_bias_d2"]["mean_task_gain"]
                - by_name["topk_rank_native_d2"]["mean_task_gain"]
            ),
        },
    }


__all__ = ["LEGAL_CANDIDATES", "evaluate_spatial_likelihood_matrix"]
