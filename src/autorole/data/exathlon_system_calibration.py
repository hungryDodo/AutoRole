"""System-level and peer-protected calibration mechanisms for Exathlon."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.exathlon import ExathlonCase, ExathlonData
from autorole.data.exathlon_cpu_contention import (
    _aggregate,
    _full_clean_trace,
    _lift,
    representation_scores,
)
from autorole.data.exathlon_robust_quantile import _evaluate_case, _quantiles
from autorole.data.exathlon_robust_quantile_calibration import (
    CalibrationTrace,
    _higher_quantile,
    legal_calibration_trace,
    privileged_label_excluded_trace,
)
from autorole.data.exathlon_system_calibration_config import (
    ALL_MECHANISMS,
    INHERITED_REFERENCES,
    NEW_MECHANISMS,
    PRIVILEGED_DIAGNOSTICS,
    REPRESENTATIONS,
)


def _first_evaluation_step(commissioning_mask: np.ndarray) -> int:
    commission = np.asarray(commissioning_mask, dtype=bool)
    if commission.ndim != 1 or np.all(commission):
        raise ValueError("Exathlon commissioning mask is invalid")
    first = int(np.flatnonzero(~commission)[0])
    if not np.all(commission[:first]) or np.any(commission[first:]):
        raise ValueError("Exathlon commissioning mask must be one prefix")
    return first


def _system_threshold_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    mechanism: str,
    quantile: float,
    window: int,
    eta: float,
) -> CalibrationTrace:
    """Calibrate the statistic that is actually alarmed: max node score."""

    values = np.asarray(scores, dtype=np.float64)
    first = _first_evaluation_step(commissioning_mask)
    system = np.max(values, axis=1)
    history = list(map(float, system[:first]))
    log_threshold = float(np.log(_higher_quantile(system[:first], quantile)))
    thresholds = np.full_like(values, np.nan)
    normalized = np.zeros_like(values)
    updates = 0
    for step in range(first, len(values)):
        if mechanism == "rolling_system_max_512_q99":
            threshold = float(_higher_quantile(np.asarray(history[-window:]), quantile))
        elif mechanism == "stochastic_system_max_q99_eta005":
            threshold = float(np.exp(log_threshold))
        else:
            raise ValueError(f"unsupported system calibration mechanism: {mechanism}")
        thresholds[step] = threshold
        normalized[step] = values[step] / threshold
        if mechanism == "rolling_system_max_512_q99":
            history.append(float(system[step]))
        else:
            log_threshold += eta * (quantile - float(system[step] <= threshold))
        updates += 1
    return CalibrationTrace(
        mechanism,
        values.copy(),
        thresholds,
        normalized,
        updates,
        0,
        False,
    )


def _peer_protected_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    quantile: float,
    eta: float,
) -> CalibrationTrace:
    """Update node i's threshold only from peers, never from node i's score."""

    values = np.asarray(scores, dtype=np.float64)
    first = _first_evaluation_step(commissioning_mask)
    nodes = values.shape[1]
    if nodes < 2:
        raise ValueError("peer-protected calibration requires multiple nodes")
    initial = _higher_quantile(values[:first], quantile, axis=0)
    logs = np.log(initial)
    thresholds = np.full_like(values, np.nan)
    normalized = np.zeros_like(values)
    for step in range(first, len(values)):
        threshold = np.exp(logs)
        thresholds[step] = threshold
        normalized[step] = values[step] / threshold
        updated = logs.copy()
        for node in range(nodes):
            peer_scores = np.delete(values[step], node)
            peer_coverage = float(np.mean(peer_scores <= threshold[node]))
            updated[node] += eta * (quantile - peer_coverage)
        logs = updated
    return CalibrationTrace(
        "peer_protected_familywise_stochastic_q997491_eta005",
        values.copy(),
        thresholds,
        normalized,
        (len(values) - first) * nodes * (nodes - 1),
        0,
        False,
    )


def _page_cusum_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    reference_quantile: float,
    threshold_quantile: float,
) -> CalibrationTrace:
    """Frozen commissioning-fit one-sided Page statistic, with no online baseline update."""

    values = np.asarray(scores, dtype=np.float64)
    first = _first_evaluation_step(commissioning_mask)
    reference = _higher_quantile(values[:first], reference_quantile, axis=0)

    def accumulate(rows: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        output = np.empty_like(rows)
        current = state.copy()
        for index, row in enumerate(rows):
            current = np.maximum(0.0, current + row - reference)
            output[index] = current
        return output, current

    commissioning, state = accumulate(values[:first], np.zeros(values.shape[1]))
    system_threshold = float(
        _higher_quantile(np.max(commissioning, axis=1), threshold_quantile)
    )
    evaluation, _ = accumulate(values[first:], state)
    page_scores = np.vstack((commissioning, evaluation))
    thresholds = np.full_like(values, system_threshold)
    normalized = page_scores / system_threshold
    return CalibrationTrace(
        "frozen_page_cusum_q75_system_q99",
        page_scores,
        thresholds,
        normalized,
        0,
        0,
        False,
    )


def new_calibration_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    mechanism: str,
    config: Mapping[str, Any],
) -> CalibrationTrace:
    calibration = config["calibration"]
    if mechanism in {"rolling_system_max_512_q99", "stochastic_system_max_q99_eta005"}:
        return _system_threshold_trace(
            scores,
            commissioning_mask,
            mechanism=mechanism,
            quantile=float(calibration["system_target_quantile"]),
            window=int(calibration["rolling_window_observations"]),
            eta=float(calibration["stochastic_eta"]),
        )
    if mechanism == "peer_protected_familywise_stochastic_q997491_eta005":
        return _peer_protected_trace(
            scores,
            commissioning_mask,
            quantile=float(calibration["familywise_per_node_quantile"]),
            eta=float(calibration["stochastic_eta"]),
        )
    if mechanism == "frozen_page_cusum_q75_system_q99":
        return _page_cusum_trace(
            scores,
            commissioning_mask,
            reference_quantile=float(calibration["page_reference_quantile"]),
            threshold_quantile=float(calibration["page_system_threshold_quantile"]),
        )
    raise ValueError(f"unsupported new Exathlon mechanism: {mechanism}")


def _node_false_positive_counts(case: ExathlonCase, trace: CalibrationTrace) -> tuple[int, int]:
    healthy = case.evaluation_mask & ~case.target_mask
    alarms = trace.normalized_scores[healthy] > 1.0
    return int(np.sum(alarms)), int(alarms.size)


def _extended_aggregate(
    representation: str,
    mechanism: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    result = _aggregate(representation, mechanism, rows)
    false = sum(int(row["node_false_positive_observations"]) for row in rows)
    healthy = sum(int(row["healthy_node_observations"]) for row in rows)
    result["pooled_node_false_positive_rate"] = float(false / healthy)
    result["node_false_positive_observations"] = false
    result["healthy_node_observations"] = healthy
    return result


def _selection(
    case_rows: Sequence[Mapping[str, Any]],
    aggregate_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    selection = config["selection"]
    aggregates = {(row["representation"], row["mechanism"]): row for row in aggregate_rows}
    candidates = []
    for representation in REPRESENTATIONS:
        reference = aggregates[(representation, selection["comparison_reference"])]
        for order, mechanism in enumerate(NEW_MECHANISMS):
            aggregate = aggregates[(representation, mechanism)]
            rows = [
                row
                for row in case_rows
                if row["representation"] == representation and row["mechanism"] == mechanism
            ]
            checks = {
                "each_case_task_lift": all(
                    row["normalized_auprc_lift"]
                    >= selection["minimum_each_case_normalized_auprc_lift"]
                    for row in rows
                ),
                "aggregate_task_noninferiority": aggregate["mean_case_system_auprc"]
                >= selection["minimum_aggregate_auprc_ratio_to_reference"]
                * reference["mean_case_system_auprc"],
                "each_case_system_fpr": all(
                    row["false_positive_observation_rate"]
                    <= selection["maximum_each_case_system_false_positive_rate"]
                    for row in rows
                ),
                "aggregate_system_fpr": aggregate["pooled_false_positive_observation_rate"]
                <= selection["maximum_aggregate_system_false_positive_rate"],
                "recall": aggregate["interval_recall"] >= selection["minimum_interval_recall"],
                "delay": aggregate["mean_censored_detection_delay_seconds"]
                <= selection["maximum_mean_censored_detection_delay_seconds"],
            }
            candidates.append(
                {
                    "representation": representation,
                    "mechanism": mechanism,
                    "declared_order": order,
                    "checks": checks,
                    "qualified": bool(all(checks.values())),
                    "mean_case_system_auprc": aggregate["mean_case_system_auprc"],
                    "pooled_system_fpr": aggregate["pooled_false_positive_observation_rate"],
                }
            )
    qualified = [row for row in candidates if row["qualified"]]
    ranked = sorted(
        qualified,
        key=lambda row: (
            -row["mean_case_system_auprc"],
            row["pooled_system_fpr"],
            REPRESENTATIONS.index(row["representation"]),
            row["declared_order"],
        ),
    )
    selected = ranked[0] if ranked else None
    return {
        "decision": selection["if_qualified"] if selected else selection["if_none_qualified"],
        "selected": selected,
        "qualified_count": len(qualified),
        "candidate_rows": candidates,
        "development_selection_only": True,
    }


def run_exathlon_system_calibration_matrix(
    data: ExathlonData,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if tuple(case.case_id for case in data.cases) != (
        "app3_cpu81_crash",
        "app5_cpu82_delay",
    ):
        raise ValueError("Exathlon system-calibration development roster changed")
    case_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for case in data.cases:
        for representation in REPRESENTATIONS:
            scores, fit = representation_scores(case, representation)
            traces = {
                mechanism: legal_calibration_trace(scores, case.commissioning_mask, mechanism, config)
                for mechanism in INHERITED_REFERENCES
            }
            traces.update(
                {
                    mechanism: new_calibration_trace(
                        scores, case.commissioning_mask, mechanism, config
                    )
                    for mechanism in NEW_MECHANISMS
                }
            )
            traces[PRIVILEGED_DIAGNOSTICS[0]] = privileged_label_excluded_trace(
                scores,
                case.commissioning_mask,
                case.target_mask | case.unknown_mask,
                config,
            )
            traces[PRIVILEGED_DIAGNOSTICS[1]], clean_fit = _full_clean_trace(
                case, representation, config
            )
            prevalence = float(np.sum(case.target_mask) / np.sum(case.evaluation_mask))
            target_start = int(np.flatnonzero(case.target_mask)[0])
            for mechanism in ALL_MECHANISMS:
                trace = traces[mechanism]
                row, blocks = _evaluate_case(case, trace)
                node_false, node_healthy = _node_false_positive_counts(case, trace)
                row.update(
                    representation=representation,
                    class_prevalence=prevalence,
                    normalized_auprc_lift=_lift(row["system_auprc"], prevalence),
                    node_false_positive_observations=node_false,
                    healthy_node_observations=node_healthy,
                    node_false_positive_rate=float(node_false / node_healthy),
                )
                case_rows.append(row)
                for block in blocks:
                    block["representation"] = representation
                block_rows.extend(blocks)
                diagnostics.append(
                    {
                        "case_id": case.case_id,
                        "representation": representation,
                        "mechanism": mechanism,
                        "fit": fit if mechanism != PRIVILEGED_DIAGNOSTICS[1] else clean_fit,
                        "threshold_at_target_start": trace.thresholds[target_start].tolist(),
                        "normalized_score_at_target_start": trace.normalized_scores[
                            target_start
                        ].tolist(),
                        "evaluation_threshold_summary": _quantiles(
                            trace.thresholds[case.evaluation_mask]
                        ),
                    }
                )
    aggregate_rows = [
        _extended_aggregate(
            representation,
            mechanism,
            [
                row
                for row in case_rows
                if row["representation"] == representation and row["mechanism"] == mechanism
            ],
        )
        for representation in REPRESENTATIONS
        for mechanism in ALL_MECHANISMS
    ]
    selection = _selection(case_rows, aggregate_rows, config)
    target_system_fpr = float(config["calibration"]["target_system_false_positive_rate"])
    familywise_q = float(config["calibration"]["familywise_per_node_quantile"])
    return {
        "schema": "autorole.exathlon-system-robust-calibration-development-result.v1",
        "decision": selection["decision"],
        "selection": selection,
        "case_rows": case_rows,
        "aggregate_rows": aggregate_rows,
        "time_block_rows": block_rows,
        "mechanism_diagnostics": diagnostics,
        "source_manifest": data.source_manifest,
        "calibration_identity": {
            "target_system_false_positive_rate": target_system_fpr,
            "familywise_per_node_quantile": familywise_q,
            "independence_implied_system_false_positive_rate": 1.0 - familywise_q**4,
            "parent_node_q99_independence_implied_system_false_positive_rate": 1.0
            - 0.99**4,
        },
        "boundaries": config["boundaries"],
    }


__all__ = ["new_calibration_trace", "run_exathlon_system_calibration_matrix"]
