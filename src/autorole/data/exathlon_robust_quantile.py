"""Evaluation and root-cause decomposition for the Exathlon calibration pilot."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.exathlon import ExathlonCase, ExathlonData
from autorole.data.exathlon_robust_quantile_calibration import (
    CalibrationTrace,
    commissioning_node_scores,
    legal_calibration_trace,
    privileged_full_clean_trace,
    privileged_label_excluded_trace,
)
from autorole.data.exathlon_robust_quantile_config import (
    LEGAL_MECHANISMS,
    PRIVILEGED_MECHANISMS,
)


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    truth = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    if truth.shape != values.shape or not np.all(np.isfinite(values)) or not np.any(truth):
        raise ValueError("Exathlon average-precision inputs are invalid")
    order = np.argsort(-values, kind="stable")
    ranked = truth[order]
    cumulative = np.cumsum(ranked)
    precision = cumulative / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision[ranked]) / np.sum(ranked))


def _quantiles(values: np.ndarray) -> dict[str, float]:
    source = np.asarray(values, dtype=np.float64)
    if not source.size or not np.all(np.isfinite(source)):
        raise ValueError("Exathlon summary values are empty or non-finite")
    return {
        "q50": float(np.quantile(source, 0.50)),
        "q90": float(np.quantile(source, 0.90)),
        "q99": float(np.quantile(source, 0.99)),
        "maximum": float(np.max(source)),
    }


def _interval_metrics(case: ExathlonCase, alarms: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    timestamps = case.timestamps_s
    for index, interval in enumerate(case.target_intervals):
        in_interval = (
            (timestamps >= interval.start_s)
            & (timestamps <= interval.end_s)
            & case.evaluation_mask
        )
        alarm_times = timestamps[in_interval & alarms]
        detected = bool(len(alarm_times))
        detection_delay = (
            int(alarm_times[0] - interval.start_s)
            if detected
            else int(interval.end_s - interval.start_s + 1)
        )
        next_start = (
            case.target_intervals[index + 1].start_s
            if index + 1 < len(case.target_intervals)
            else int(timestamps[-1] + 1)
        )
        recovery_domain = (
            (timestamps > interval.end_s)
            & (timestamps < next_start)
            & case.evaluation_mask
            & ~case.target_mask
        )
        clear_times = timestamps[recovery_domain & ~alarms]
        recovered = bool(len(clear_times))
        recovery_delay = (
            int(clear_times[0] - interval.end_s - 1)
            if recovered
            else int(max(1, min(next_start, int(timestamps[-1] + 1)) - interval.end_s))
        )
        rows.append(
            {
                "interval_index": index,
                "anomaly_type": interval.anomaly_type,
                "start_s": interval.start_s,
                "end_s": interval.end_s,
                "detected": detected,
                "censored_detection_delay_seconds": detection_delay,
                "recovered": recovered,
                "censored_recovery_delay_seconds": recovery_delay,
            }
        )
    return rows


def _time_blocks(
    case: ExathlonCase,
    mechanism: str,
    system_scores: np.ndarray,
    alarms: np.ndarray,
) -> list[dict[str, Any]]:
    timestamps = case.timestamps_s
    evaluation_times = timestamps[case.evaluation_mask]
    edges = np.linspace(float(evaluation_times[0]), float(evaluation_times[-1] + 1), 5)
    rows = []
    for block in range(4):
        selected = (
            case.evaluation_mask
            & (timestamps >= edges[block])
            & (timestamps < edges[block + 1])
        )
        labels = case.target_mask[selected]
        scores = system_scores[selected]
        healthy = ~labels
        positives = int(np.sum(labels))
        healthy_count = int(np.sum(healthy))
        false_positives = int(np.sum(alarms[selected] & healthy))
        rows.append(
            {
                "case_id": case.case_id,
                "mechanism": mechanism,
                "time_block": block + 1,
                "observations": int(np.sum(selected)),
                "target_observations": positives,
                "system_auprc": _average_precision(labels, scores) if positives else None,
                "false_positive_observations": false_positives,
                "healthy_observations": healthy_count,
                "false_positive_observation_rate": (
                    float(false_positives / healthy_count) if healthy_count else None
                ),
            }
        )
    return rows


def _evaluate_case(case: ExathlonCase, trace: CalibrationTrace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    system_scores = np.max(trace.normalized_scores, axis=1)
    alarms = system_scores > 1.0
    selected = case.evaluation_mask
    labels = case.target_mask[selected]
    scores = system_scores[selected]
    healthy = ~labels
    intervals = _interval_metrics(case, alarms)
    finite_thresholds = trace.thresholds[selected]
    if not np.all(np.isfinite(finite_thresholds)):
        raise ValueError("Exathlon evaluation thresholds are not finite")
    row = {
        "case_id": case.case_id,
        "trace_name": case.trace_name,
        "mechanism": trace.mechanism,
        "privileged": trace.privileged,
        "evaluation_observations": int(np.sum(selected)),
        "target_observations": int(np.sum(labels)),
        "healthy_observations": int(np.sum(healthy)),
        "target_intervals": len(intervals),
        "system_auprc": _average_precision(labels, scores),
        "interval_recall": float(np.mean([item["detected"] for item in intervals])),
        "mean_censored_detection_delay_seconds": float(
            np.mean([item["censored_detection_delay_seconds"] for item in intervals])
        ),
        "mean_censored_recovery_delay_seconds": float(
            np.mean([item["censored_recovery_delay_seconds"] for item in intervals])
        ),
        "false_positive_observations": int(np.sum(alarms[selected] & healthy)),
        "false_positive_observation_rate": float(
            np.sum(alarms[selected] & healthy) / np.sum(healthy)
        ),
        "calibration_updates": trace.calibration_updates,
        "rejected_updates": trace.rejected_updates,
        "node_score_summary": _quantiles(trace.node_scores[selected]),
        "threshold_summary": _quantiles(finite_thresholds),
        "system_score_summary": _quantiles(scores),
        "interval_rows": intervals,
    }
    return row, _time_blocks(case, trace.mechanism, system_scores, alarms)


def _aggregate(mechanism: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    healthy = sum(int(row["healthy_observations"]) for row in rows)
    false = sum(int(row["false_positive_observations"]) for row in rows)
    intervals = [item for row in rows for item in row["interval_rows"]]
    return {
        "mechanism": mechanism,
        "privileged": bool(rows[0]["privileged"]),
        "cases": len(rows),
        "target_intervals": len(intervals),
        "mean_case_system_auprc": float(np.mean([row["system_auprc"] for row in rows])),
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
        raise ValueError("Exathlon reference AP must be positive")
    return (candidate - reference) / reference


def _gate(
    case_rows: Sequence[Mapping[str, Any]],
    aggregate_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    decision = config["decision"]
    by_key = {(row["mechanism"], row["case_id"]): row for row in case_rows}
    aggregates = {row["mechanism"]: row for row in aggregate_rows}
    candidate_name = str(decision["candidate"])
    references = tuple(decision["strong_references"])
    candidate_rows = [row for row in case_rows if row["mechanism"] == candidate_name]
    if len(candidate_rows) != 6 or len(by_key) != 8 * 6:
        raise ValueError("Exathlon gate matrix is incomplete")
    case_gate = []
    for candidate in candidate_rows:
        refs = [by_key[(name, candidate["case_id"])] for name in references]
        gains = {
            name: _relative_gain(candidate["system_auprc"], reference["system_auprc"])
            for name, reference in zip(references, refs, strict=True)
        }
        passed = (
            all(
                gain >= decision["minimum_relative_auprc_gain_over_each_reference"]
                for gain in gains.values()
            )
            and candidate["system_auprc"] >= decision["minimum_absolute_auprc"]
            and candidate["interval_recall"] >= decision["minimum_interval_recall"]
            and candidate["false_positive_observation_rate"]
            <= decision["maximum_false_positive_observation_rate"]
            and all(
                candidate["mean_censored_detection_delay_seconds"]
                <= reference["mean_censored_detection_delay_seconds"]
                for reference in refs
            )
        )
        case_gate.append(
            {
                "case_id": candidate["case_id"],
                "relative_auprc_gain": gains,
                "passed": bool(passed),
            }
        )
    candidate_aggregate = aggregates[candidate_name]
    reference_aggregates = [aggregates[name] for name in references]
    aggregate_gains = {
        name: _relative_gain(
            candidate_aggregate["mean_case_system_auprc"],
            reference["mean_case_system_auprc"],
        )
        for name, reference in zip(references, reference_aggregates, strict=True)
    }
    aggregate_gate = (
        all(
            gain >= decision["minimum_relative_auprc_gain_over_each_reference"]
            for gain in aggregate_gains.values()
        )
        and candidate_aggregate["mean_case_system_auprc"] >= decision["minimum_absolute_auprc"]
        and candidate_aggregate["interval_recall"] >= decision["minimum_interval_recall"]
        and candidate_aggregate["pooled_false_positive_observation_rate"]
        <= decision["maximum_false_positive_observation_rate"]
        and all(
            candidate_aggregate["mean_censored_detection_delay_seconds"]
            <= reference["mean_censored_detection_delay_seconds"]
            for reference in reference_aggregates
        )
    )
    signal_name = "full_trace_non_anomalous_robust_scale"
    signal_rows = [row for row in case_rows if row["mechanism"] == signal_name]
    signal_cases = sum(
        row["system_auprc"] >= decision["minimum_absolute_auprc"] for row in signal_rows
    )
    source_signal = (
        signal_cases >= decision["minimum_cases_passing"]
        and aggregates[signal_name]["mean_case_system_auprc"]
        >= decision["minimum_absolute_auprc"]
    )
    passed_cases = sum(row["passed"] for row in case_gate)
    passed = bool(
        source_signal
        and passed_cases >= decision["minimum_cases_passing"]
        and aggregate_gate
    )
    if passed:
        result = decision["if_pass"]
    elif source_signal:
        result = decision["if_signal_but_candidate_fails"]
    else:
        result = decision["if_no_signal"]
    return {
        "decision": result,
        "candidate": candidate_name,
        "references": list(references),
        "source_signal_supported": bool(source_signal),
        "source_signal_cases": int(signal_cases),
        "case_rows": case_gate,
        "cases_passing": int(passed_cases),
        "aggregate_relative_auprc_gain": aggregate_gains,
        "aggregate_gate_met": bool(aggregate_gate),
        "passed": passed,
    }


def _case_profile(case: ExathlonCase, scores: np.ndarray, fit: Mapping[str, Any]) -> dict[str, Any]:
    commission = case.commissioning_mask
    healthy = case.evaluation_mask & ~case.target_mask
    target = case.target_mask
    unknown = case.unknown_mask
    per_node_shift = []
    for node in range(scores.shape[1]):
        fit_q99 = float(np.quantile(scores[commission, node], 0.99))
        healthy_q99 = float(np.quantile(scores[healthy, node], 0.99))
        per_node_shift.append(
            {
                "node_id": node + 5,
                "commissioning_q99": fit_q99,
                "evaluation_healthy_q99": healthy_q99,
                "healthy_over_commissioning_q99": healthy_q99 / max(fit_q99, 1e-12),
            }
        )
    return {
        "case_id": case.case_id,
        "trace_name": case.trace_name,
        "steps": len(case.timestamps_s),
        "elapsed_seconds": int(case.timestamps_s[-1] - case.timestamps_s[0]),
        "commissioning_observations": int(np.sum(commission)),
        "evaluation_observations": int(np.sum(case.evaluation_mask)),
        "target_observations": int(np.sum(target)),
        "unknown_observations_excluded": int(np.sum(unknown)),
        "target_intervals": len(case.target_intervals),
        "missing_sentinels_causally_filled": case.missing_sentinel_count,
        "timestamp_gaps_preserved": case.timestamp_gap_count,
        "fit_statistics": dict(fit),
        "commissioning_score_summary": _quantiles(scores[commission]),
        "healthy_score_summary": _quantiles(scores[healthy]),
        "target_score_summary": _quantiles(scores[target]),
        "unknown_score_summary": _quantiles(scores[unknown]),
        "per_node_distribution_shift": per_node_shift,
    }


def _contamination(
    case: ExathlonCase,
    rolling: CalibrationTrace,
    excluded: CalibrationTrace,
) -> dict[str, Any]:
    finite = ~case.commissioning_mask
    ratios = rolling.thresholds[finite] / excluded.thresholds[finite]
    target = case.target_mask[finite]
    unknown = case.unknown_mask[finite]
    healthy = ~(target | unknown)
    return {
        "case_id": case.case_id,
        "rolling_over_label_excluded_target": _quantiles(ratios[target]),
        "rolling_over_label_excluded_unknown": _quantiles(ratios[unknown]),
        "rolling_over_label_excluded_healthy": _quantiles(ratios[healthy]),
    }


def run_exathlon_robust_quantile(
    data: ExathlonData,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    case_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    profiles = []
    traces_by_case: dict[str, dict[str, CalibrationTrace]] = {}
    for case in data.cases:
        scores, fit = commissioning_node_scores(case)
        profiles.append(_case_profile(case, scores, fit))
        traces: dict[str, CalibrationTrace] = {}
        for mechanism in LEGAL_MECHANISMS:
            traces[mechanism] = legal_calibration_trace(
                scores, case.commissioning_mask, mechanism, config
            )
        traces[PRIVILEGED_MECHANISMS[0]] = privileged_label_excluded_trace(
            scores,
            case.commissioning_mask,
            case.target_mask | case.unknown_mask,
            config,
        )
        traces[PRIVILEGED_MECHANISMS[1]] = privileged_full_clean_trace(case, config)
        traces_by_case[case.case_id] = traces
        for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS):
            row, blocks = _evaluate_case(case, traces[mechanism])
            case_rows.append(row)
            block_rows.extend(blocks)
    aggregate_rows = [
        _aggregate(
            mechanism,
            [row for row in case_rows if row["mechanism"] == mechanism],
        )
        for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS)
    ]
    contamination = [
        _contamination(
            case,
            traces_by_case[case.case_id]["rolling_per_node_512_q99"],
            traces_by_case[case.case_id]["label_excluded_rolling_per_node_512_q99"],
        )
        for case in data.cases
    ]
    gate = _gate(case_rows, aggregate_rows, config)
    return {
        "schema": "autorole.exathlon-robust-quantile-exploratory-result.v1",
        "decision": gate["decision"],
        "case_profiles": profiles,
        "case_rows": case_rows,
        "aggregate_rows": aggregate_rows,
        "time_block_rows": block_rows,
        "contamination_diagnostics": contamination,
        "paired_gate": gate,
        "source_manifest": data.source_manifest,
        "boundaries": config["boundaries"],
    }


__all__ = ["run_exathlon_robust_quantile"]
