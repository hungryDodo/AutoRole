"""Parallel feature/task/calibration root-cause matrix for Exathlon CPU contention."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.exathlon import ExathlonCase, ExathlonData, NODE_IDS
from autorole.data.exathlon_cpu_contention_config import REPRESENTATIONS
from autorole.data.exathlon_robust_quantile import _evaluate_case, _quantiles
from autorole.data.exathlon_robust_quantile_calibration import (
    CalibrationTrace,
    _higher_quantile,
    legal_calibration_trace,
    privileged_label_excluded_trace,
)
from autorole.data.exathlon_robust_quantile_config import (
    LEGAL_MECHANISMS,
    PRIVILEGED_MECHANISMS,
)


def _fit_center_scale(values: np.ndarray, fit_mask: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    fit = values[fit_mask]
    if fit.ndim != 2 or not fit.size or not np.all(np.isfinite(fit)):
        raise ValueError("Exathlon representation fit data are invalid")
    centers = np.median(fit, axis=0)
    mad = np.median(np.abs(fit - centers), axis=0)
    return centers, np.maximum(1.4826 * mad, floor)


def _peer_deficit(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values)
    for node in range(values.shape[1]):
        peers = np.delete(values, node, axis=1)
        result[:, node] = np.median(peers, axis=1) - values[:, node]
    return result


def representation_scores(
    case: ExathlonCase,
    representation: str,
    *,
    fit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build one frozen causal representation, fitting only the supplied rows."""

    if representation not in REPRESENTATIONS:
        raise ValueError(f"unsupported Exathlon representation: {representation}")
    fit = case.commissioning_mask if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if fit.shape != (len(case.timestamps_s),) or not np.any(fit):
        raise ValueError("Exathlon representation fit mask is invalid")
    values = case.cpu_idle_percent
    metadata: dict[str, Any] = {"representation": representation}
    if representation in {
        "absolute_level",
        "one_sided_low_idle_level",
        "causal_ewma_low_idle_alpha010",
    }:
        centers, scales = _fit_center_scale(values, fit, 1.0)
        signed = (centers - values) / scales
        if representation == "absolute_level":
            scores = np.abs(signed)
        else:
            scores = np.maximum(signed, 0.0)
            if representation == "causal_ewma_low_idle_alpha010":
                smoothed = np.empty_like(scores)
                state = np.zeros(scores.shape[1], dtype=np.float64)
                for step, current in enumerate(scores):
                    state = 0.90 * state + 0.10 * current
                    smoothed[step] = state
                scores = smoothed
                metadata["alpha"] = 0.10
        metadata.update(
            commissioning_center=centers.tolist(),
            commissioning_scale=scales.tolist(),
        )
    elif representation == "peer_median_deficit_all_node":
        deficit = _peer_deficit(values)
        centers, scales = _fit_center_scale(deficit, fit, 1.0)
        scores = np.maximum((deficit - centers) / scales, 0.0)
        metadata.update(
            commissioning_center=centers.tolist(),
            commissioning_scale=scales.tolist(),
            information="same_step_all_node_cpu_idle",
        )
    else:
        elapsed = np.diff(case.timestamps_s, prepend=case.timestamps_s[0] - 1).astype(float)
        if np.any(elapsed <= 0.0):
            raise ValueError("Exathlon elapsed seconds are invalid")
        rate = np.zeros_like(values)
        rate[1:] = (values[1:] - values[:-1]) / elapsed[1:, None]
        centers, scales = _fit_center_scale(rate, fit, 0.1)
        scores = np.abs((rate - centers) / scales)
        metadata.update(
            commissioning_center=centers.tolist(),
            commissioning_scale=scales.tolist(),
            gap_normalized=True,
        )
    if scores.shape != values.shape or not np.all(np.isfinite(scores)) or np.any(scores < 0.0):
        raise ValueError("Exathlon representation scores are invalid")
    scores.setflags(write=False)
    return scores, metadata


def _full_clean_trace(
    case: ExathlonCase,
    representation: str,
    config: Mapping[str, Any],
) -> tuple[CalibrationTrace, dict[str, Any]]:
    clean = ~(case.target_mask | case.unknown_mask)
    scores, fit = representation_scores(case, representation, fit_mask=clean)
    thresholds_by_node = _higher_quantile(
        scores[clean], float(config["calibration"]["target_quantile"]), axis=0
    )
    thresholds = np.broadcast_to(thresholds_by_node, scores.shape).copy()
    return (
        CalibrationTrace(
            "full_trace_non_anomalous_robust_scale",
            scores.copy(),
            thresholds,
            scores / thresholds,
            int(np.sum(clean) * scores.shape[1]),
            int(np.sum(~clean) * scores.shape[1]),
            True,
        ),
        fit,
    )


def _lift(auprc: float, prevalence: float) -> float:
    if not 0.0 < prevalence < 1.0:
        raise ValueError("Exathlon class prevalence must be between zero and one")
    return (auprc - prevalence) / (1.0 - prevalence)


def _aggregate(
    representation: str,
    mechanism: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    intervals = [item for row in rows for item in row["interval_rows"]]
    healthy = sum(int(row["healthy_observations"]) for row in rows)
    false = sum(int(row["false_positive_observations"]) for row in rows)
    return {
        "representation": representation,
        "mechanism": mechanism,
        "privileged": bool(rows[0]["privileged"]),
        "cases": len(rows),
        "target_intervals": len(intervals),
        "mean_case_prevalence": float(np.mean([row["class_prevalence"] for row in rows])),
        "mean_case_system_auprc": float(np.mean([row["system_auprc"] for row in rows])),
        "mean_normalized_auprc_lift": float(
            np.mean([row["normalized_auprc_lift"] for row in rows])
        ),
        "interval_recall": float(np.mean([item["detected"] for item in intervals])),
        "mean_censored_detection_delay_seconds": float(
            np.mean([item["censored_detection_delay_seconds"] for item in intervals])
        ),
        "mean_censored_recovery_delay_seconds": float(
            np.mean([item["censored_recovery_delay_seconds"] for item in intervals])
        ),
        "pooled_false_positive_observation_rate": float(false / healthy),
        "healthy_observations": healthy,
        "false_positive_observations": false,
    }


def _relative_gain(candidate: float, reference: float) -> float:
    if reference <= 0.0:
        raise ValueError("Exathlon reference AUPRC must be positive")
    return (candidate - reference) / reference


def _gate(
    case_rows: Sequence[Mapping[str, Any]],
    aggregate_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    decision = config["decision"]
    primary = str(decision["task_signal_primary_representation"])
    candidate_name = str(decision["candidate"])
    references = tuple(decision["strong_references"])
    primary_rows = [row for row in case_rows if row["representation"] == primary]
    by_key = {(row["mechanism"], row["case_id"]): row for row in primary_rows}
    if len(primary_rows) != 2 * 8 or len(by_key) != 2 * 8:
        raise ValueError("Exathlon CPU-contention primary matrix is incomplete")
    signal_rows = [
        row for row in primary_rows if row["mechanism"] == "full_trace_non_anomalous_robust_scale"
    ]
    task_signal = len(signal_rows) == 2 and all(
        row["normalized_auprc_lift"]
        >= decision["minimum_privileged_normalized_auprc_lift_each_case"]
        for row in signal_rows
    )
    case_gates = []
    for candidate in [row for row in primary_rows if row["mechanism"] == candidate_name]:
        reference_rows = [by_key[(name, candidate["case_id"])] for name in references]
        gains = {
            name: _relative_gain(candidate["system_auprc"], reference["system_auprc"])
            for name, reference in zip(references, reference_rows, strict=True)
        }
        passed = (
            all(
                gain >= decision["minimum_candidate_relative_auprc_gain_over_each_reference"]
                for gain in gains.values()
            )
            and candidate["interval_recall"] >= decision["minimum_candidate_interval_recall"]
            and candidate["false_positive_observation_rate"]
            <= decision["maximum_candidate_false_positive_observation_rate"]
            and all(
                candidate["mean_censored_detection_delay_seconds"]
                <= reference["mean_censored_detection_delay_seconds"]
                for reference in reference_rows
            )
        )
        case_gates.append(
            {
                "case_id": candidate["case_id"],
                "relative_auprc_gain": gains,
                "passed": bool(passed),
            }
        )
    candidate_pass = len(case_gates) == 2 and all(row["passed"] for row in case_gates)
    if task_signal and candidate_pass:
        outcome = decision["if_signal_and_candidate_pass"]
    elif task_signal:
        outcome = decision["if_signal_but_candidate_fails"]
    else:
        outcome = decision["if_primary_signal_fails"]
    primary_aggregates = {
        row["mechanism"]: row
        for row in aggregate_rows
        if row["representation"] == primary
    }
    return {
        "decision": outcome,
        "primary_representation": primary,
        "candidate": candidate_name,
        "references": list(references),
        "task_signal_supported": bool(task_signal),
        "privileged_signal_rows": signal_rows,
        "candidate_cases_passing": int(sum(row["passed"] for row in case_gates)),
        "candidate_case_rows": case_gates,
        "candidate_aggregate": primary_aggregates[candidate_name],
        "reference_aggregates": [primary_aggregates[name] for name in references],
        "passed": bool(task_signal and candidate_pass),
    }


def run_exathlon_cpu_contention_matrix(
    data: ExathlonData,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if len(data.cases) != 2:
        raise ValueError("Exathlon CPU-contention pilot requires exactly two cases")
    case_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    contamination: list[dict[str, Any]] = []
    for case in data.cases:
        for representation in REPRESENTATIONS:
            scores, fit = representation_scores(case, representation)
            traces = {
                mechanism: legal_calibration_trace(
                    scores, case.commissioning_mask, mechanism, config
                )
                for mechanism in LEGAL_MECHANISMS
            }
            traces[PRIVILEGED_MECHANISMS[0]] = privileged_label_excluded_trace(
                scores,
                case.commissioning_mask,
                case.target_mask | case.unknown_mask,
                config,
            )
            traces[PRIVILEGED_MECHANISMS[1]], clean_fit = _full_clean_trace(
                case, representation, config
            )
            prevalence = float(np.sum(case.target_mask) / np.sum(case.evaluation_mask))
            for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS):
                row, blocks = _evaluate_case(case, traces[mechanism])
                row["representation"] = representation
                row["class_prevalence"] = prevalence
                row["normalized_auprc_lift"] = _lift(row["system_auprc"], prevalence)
                case_rows.append(row)
                for block in blocks:
                    block["representation"] = representation
                block_rows.extend(blocks)
            rolling = traces["rolling_per_node_512_q99"].thresholds
            excluded = traces["label_excluded_rolling_per_node_512_q99"].thresholds
            active = ~case.commissioning_mask
            ratio = rolling[active] / excluded[active]
            contamination.append(
                {
                    "case_id": case.case_id,
                    "representation": representation,
                    "rolling_over_label_excluded_threshold": _quantiles(ratio),
                }
            )
            profiles.append(
                {
                    "case_id": case.case_id,
                    "trace_name": case.trace_name,
                    "representation": representation,
                    "steps": len(case.timestamps_s),
                    "evaluation_observations": int(np.sum(case.evaluation_mask)),
                    "target_observations": int(np.sum(case.target_mask)),
                    "class_prevalence": prevalence,
                    "unknown_observations_excluded": int(np.sum(case.unknown_mask)),
                    "timestamp_gaps_preserved": case.timestamp_gap_count,
                    "missing_sentinels_causally_filled": case.missing_sentinel_count,
                    "commissioning_fit": fit,
                    "privileged_clean_fit": clean_fit,
                    "commissioning_score_summary": _quantiles(scores[case.commissioning_mask]),
                    "healthy_score_summary": _quantiles(
                        scores[case.evaluation_mask & ~case.target_mask]
                    ),
                    "target_score_summary": _quantiles(scores[case.target_mask]),
                }
            )
    aggregate_rows = [
        _aggregate(
            representation,
            mechanism,
            [
                row
                for row in case_rows
                if row["representation"] == representation and row["mechanism"] == mechanism
            ],
        )
        for representation in REPRESENTATIONS
        for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS)
    ]
    gate = _gate(case_rows, aggregate_rows, config)
    return {
        "schema": "autorole.exathlon-cpu-contention-signal-matrix-result.v1",
        "decision": gate["decision"],
        "case_profiles": profiles,
        "case_rows": case_rows,
        "aggregate_rows": aggregate_rows,
        "time_block_rows": block_rows,
        "contamination_diagnostics": contamination,
        "paired_gate": gate,
        "source_manifest": data.source_manifest,
        "boundaries": config["boundaries"],
        "node_ids": list(NODE_IDS),
    }


__all__ = ["representation_scores", "run_exathlon_cpu_contention_matrix"]
