"""One-shot value-held Exathlon CPU-contention calibration evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.exathlon import ExathlonCase, ExathlonData
from autorole.data.exathlon_cpu_contention import (
    _full_clean_trace,
    _lift,
    representation_scores,
)
from autorole.data.exathlon_held_calibration_config import ARM_IDS, CASE_IDS
from autorole.data.exathlon_robust_quantile import _evaluate_case, _quantiles
from autorole.data.exathlon_robust_quantile_calibration import (
    CalibrationTrace,
    legal_calibration_trace,
    privileged_label_excluded_trace,
)
from autorole.data.exathlon_system_calibration import (
    _extended_aggregate,
    _node_false_positive_counts,
    new_calibration_trace,
)


def _trace_for_arm(
    case: ExathlonCase,
    scores_by_representation: Mapping[str, np.ndarray],
    arm: Mapping[str, Any],
    config: Mapping[str, Any],
) -> CalibrationTrace:
    representation = str(arm["representation"])
    mechanism = str(arm["mechanism"])
    scores = scores_by_representation[representation]
    if mechanism in {
        "rolling_system_max_512_q99",
        "stochastic_system_max_q99_eta005",
        "peer_protected_familywise_stochastic_q997491_eta005",
        "frozen_page_cusum_q75_system_q99",
    }:
        return new_calibration_trace(scores, case.commissioning_mask, mechanism, config)
    if mechanism == "label_excluded_rolling_per_node_512_q99":
        return privileged_label_excluded_trace(
            scores,
            case.commissioning_mask,
            case.target_mask | case.unknown_mask,
            config,
        )
    if mechanism == "full_trace_non_anomalous_robust_scale":
        return _full_clean_trace(case, representation, config)[0]
    return legal_calibration_trace(scores, case.commissioning_mask, mechanism, config)


def _case_profile(case: ExathlonCase) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "trace_name": case.trace_name,
        "steps": len(case.timestamps_s),
        "commissioning_observations": int(np.sum(case.commissioning_mask)),
        "evaluation_observations": int(np.sum(case.evaluation_mask)),
        "target_observations": int(np.sum(case.target_mask)),
        "unknown_observations_excluded": int(np.sum(case.unknown_mask)),
        "target_intervals": len(case.target_intervals),
        "class_prevalence": float(np.sum(case.target_mask) / np.sum(case.evaluation_mask)),
        "timestamp_gaps_preserved": case.timestamp_gap_count,
        "exact_duplicate_timestamps_collapsed": case.exact_duplicate_timestamp_count,
        "missing_sentinels_causally_filled": case.missing_sentinel_count,
        "archive_sha256": case.archive_sha256,
    }


def _relative_gain(candidate: float, reference: float) -> float:
    if reference <= 0.0:
        raise ValueError("Exathlon held reference AUPRC must be positive")
    return (candidate - reference) / reference


def _gate(
    case_rows: Sequence[Mapping[str, Any]],
    aggregate_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    gate = config["gate"]
    by_case = {(row["arm_id"], row["case_id"]): row for row in case_rows}
    by_arm = {row["arm_id"]: row for row in aggregate_rows}
    if len(by_case) != len(ARM_IDS) * len(CASE_IDS) or len(by_arm) != len(ARM_IDS):
        raise ValueError("Exathlon held evaluation matrix is incomplete")
    candidate_id = str(gate["candidate_arm"])
    reference_ids = tuple(map(str, gate["primary_reference_arms"]))
    ablation_id = str(gate["representation_ablation_arm"])
    signal_id = str(gate["privileged_signal_arm"])
    candidate = by_arm[candidate_id]
    case_comparisons = []
    for case_id in CASE_IDS:
        row = by_case[candidate_id, case_id]
        references = [by_case[reference_id, case_id] for reference_id in reference_ids]
        own_checks = {
            "task_lift": row["normalized_auprc_lift"]
            >= gate["minimum_each_case_candidate_normalized_auprc_lift"],
            "system_fpr": row["false_positive_observation_rate"]
            <= gate["maximum_each_case_candidate_system_fpr"],
            "recall": row["interval_recall"] >= gate["minimum_each_case_interval_recall"],
        }
        reference_checks = {
            reference["arm_id"]: {
                "auprc_noninferior": row["system_auprc"] >= reference["system_auprc"],
                "system_fpr_noninferior": row["false_positive_observation_rate"]
                <= reference["false_positive_observation_rate"],
                "delay_noninferior": row["mean_censored_detection_delay_seconds"]
                <= reference["mean_censored_detection_delay_seconds"],
            }
            for reference in references
        }
        case_comparisons.append(
            {
                "case_id": case_id,
                "own_checks": own_checks,
                "reference_checks": reference_checks,
                "whole_arm_win": bool(
                    all(own_checks.values())
                    and all(
                        all(checks.values()) for checks in reference_checks.values()
                    )
                ),
            }
        )
    signal_checks = {
        case_id: by_case[signal_id, case_id]["normalized_auprc_lift"]
        >= gate["minimum_each_case_privileged_normalized_auprc_lift"]
        for case_id in CASE_IDS
    }
    aggregate_reference_checks = {}
    for reference_id in reference_ids:
        reference = by_arm[reference_id]
        aggregate_reference_checks[reference_id] = {
            "auprc_gain": _relative_gain(
                candidate["mean_case_system_auprc"], reference["mean_case_system_auprc"]
            ),
            "auprc_gain_pass": _relative_gain(
                candidate["mean_case_system_auprc"], reference["mean_case_system_auprc"]
            )
            >= gate["minimum_aggregate_auprc_gain_over_each_primary_reference"],
            "system_fpr_noninferior": candidate["pooled_false_positive_observation_rate"]
            <= reference["pooled_false_positive_observation_rate"],
            "delay_noninferior": candidate["mean_censored_detection_delay_seconds"]
            <= reference["mean_censored_detection_delay_seconds"],
        }
    candidate_checks = {
        "each_case_candidate": all(
            all(row["own_checks"].values()) for row in case_comparisons
        ),
        "aggregate_system_fpr": candidate["pooled_false_positive_observation_rate"]
        <= gate["maximum_aggregate_candidate_system_fpr"],
        "aggregate_recall": candidate["interval_recall"]
        >= gate["minimum_aggregate_interval_recall"],
        "aggregate_delay": candidate["mean_censored_detection_delay_seconds"]
        <= gate["maximum_aggregate_mean_detection_delay_seconds"],
        "casewise_whole_arm_wins": sum(row["whole_arm_win"] for row in case_comparisons)
        >= gate["minimum_candidate_casewise_whole_arm_wins"],
        "aggregate_reference_dominance": all(
            all(
                value
                for key, value in checks.items()
                if key != "auprc_gain"
            )
            for checks in aggregate_reference_checks.values()
        ),
    }
    ablation = by_arm[ablation_id]
    representation_checks = {
        "auprc_noninferior": candidate["mean_case_system_auprc"]
        >= ablation["mean_case_system_auprc"],
        "system_fpr_noninferior": candidate["pooled_false_positive_observation_rate"]
        <= ablation["pooled_false_positive_observation_rate"],
        "delay_noninferior": candidate["mean_censored_detection_delay_seconds"]
        <= ablation["mean_censored_detection_delay_seconds"],
    }
    signal_pass = all(signal_checks.values())
    core_transfer = signal_pass and all(candidate_checks.values())
    representation_pass = all(representation_checks.values())
    if core_transfer and representation_pass:
        decision = gate["if_all_pass"]
    elif core_transfer:
        decision = gate["if_system_mechanism_but_representation_fails"]
    elif signal_pass:
        decision = gate["if_task_signal_but_candidate_fails"]
    else:
        decision = gate["if_task_signal_fails"]
    return {
        "decision": decision,
        "task_signal_pass": bool(signal_pass),
        "signal_checks": signal_checks,
        "candidate_checks": candidate_checks,
        "case_comparisons": case_comparisons,
        "aggregate_reference_checks": aggregate_reference_checks,
        "representation_checks": representation_checks,
        "core_system_mechanism_transfer": bool(core_transfer),
        "selected_representation_transfer": bool(core_transfer and representation_pass),
    }


def run_exathlon_held_calibration_evaluation(
    data: ExathlonData,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if tuple(case.case_id for case in data.cases) != CASE_IDS:
        raise ValueError("Exathlon held-value evaluation case roster changed")
    arms = tuple(config["arms"])
    if tuple(arm["arm_id"] for arm in arms) != ARM_IDS:
        raise ValueError("Exathlon held-value evaluation arm roster changed")
    case_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    profiles = [_case_profile(case) for case in data.cases]
    for case in data.cases:
        representations = {str(arm["representation"]) for arm in arms}
        scores = {
            representation: representation_scores(case, representation)[0]
            for representation in representations
        }
        prevalence = float(np.sum(case.target_mask) / np.sum(case.evaluation_mask))
        target_start = int(np.flatnonzero(case.target_mask)[0])
        for arm in arms:
            trace = _trace_for_arm(case, scores, arm, config)
            row, blocks = _evaluate_case(case, trace)
            node_false, node_healthy = _node_false_positive_counts(case, trace)
            row.update(
                arm_id=str(arm["arm_id"]),
                role=str(arm["role"]),
                representation=str(arm["representation"]),
                class_prevalence=prevalence,
                normalized_auprc_lift=_lift(row["system_auprc"], prevalence),
                node_false_positive_observations=node_false,
                healthy_node_observations=node_healthy,
                node_false_positive_rate=float(node_false / node_healthy),
            )
            case_rows.append(row)
            for block in blocks:
                block.update(arm_id=str(arm["arm_id"]), representation=str(arm["representation"]))
            block_rows.extend(blocks)
            diagnostics.append(
                {
                    "case_id": case.case_id,
                    "arm_id": arm["arm_id"],
                    "threshold_at_first_target": trace.thresholds[target_start].tolist(),
                    "normalized_score_at_first_target": trace.normalized_scores[
                        target_start
                    ].tolist(),
                    "evaluation_threshold_summary": _quantiles(
                        trace.thresholds[case.evaluation_mask]
                    ),
                }
            )
    aggregate_rows = []
    for arm in arms:
        rows = [row for row in case_rows if row["arm_id"] == arm["arm_id"]]
        aggregate = _extended_aggregate(
            str(arm["representation"]), str(arm["mechanism"]), rows
        )
        aggregate.update(arm_id=str(arm["arm_id"]), role=str(arm["role"]))
        aggregate_rows.append(aggregate)
    gate = _gate(case_rows, aggregate_rows, config)
    return {
        "schema": "autorole.exathlon-cpu-contention-held-value-evaluation-result.v1",
        "decision": gate["decision"],
        "gate": gate,
        "case_profiles": profiles,
        "case_rows": case_rows,
        "aggregate_rows": aggregate_rows,
        "time_block_rows": block_rows,
        "mechanism_diagnostics": diagnostics,
        "source_manifest": data.source_manifest,
        "boundaries": config["boundaries"],
    }


__all__ = ["run_exathlon_held_calibration_evaluation"]
