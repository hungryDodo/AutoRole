"""Matched causal calibration matrix for the consumed BattLeDIM 2019 year."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData
from autorole.data.battledim_common_mode_experiment import (
    _development_cases,
    _evaluation_cases,
)
from autorole.data.battledim_common_mode_signal import (
    CommonModeModels,
    adjusted_scores,
    fit_common_mode_models,
    score_matrices,
)
from autorole.data.battledim_held_year import BattLeDIMHeldYear
from autorole.data.battledim_joint_fault_metrics import (
    FaultCase,
    SignalTrace,
    _alarm_state,
    _average_precision,
    evaluate_trace,
    leak_onset_mask,
    select_operating_point,
)
from autorole.data.battledim_online_calibration_config import (
    PRIVILEGED,
    REPORT_LIMITED,
)


@dataclass(frozen=True)
class CalibratedTrace:
    trace: SignalTrace
    decision_thresholds: np.ndarray
    calibration_updates: int


def _higher_quantile(values: Sequence[float], quantile: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("online calibration history is empty or non-finite")
    return max(float(np.quantile(array, quantile, method="higher")), 1e-12)


def _base_scores(
    target_scores: np.ndarray,
    peer_common: np.ndarray,
    models: CommonModeModels,
    score: str,
) -> np.ndarray:
    if score == "common_ols":
        return adjusted_scores(target_scores, peer_common, models)
    if score == "ratio_one_plus":
        values = np.asarray(target_scores, dtype=np.float64) / (
            1.0 + np.asarray(peer_common, dtype=np.float64)
        )
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("ratio score is invalid")
        return values
    raise ValueError(f"unsupported online-calibration score: {score}")


def fixed_probe_trace(values: np.ndarray, *, all_nodes: bool = False) -> SignalTrace:
    """Apply the parent EWMA with either paid round-robin or privileged full observation."""

    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or not np.all(np.isfinite(source)):
        raise ValueError("fixed-probe score matrix is invalid")
    steps, nodes = source.shape
    state = np.zeros(nodes, dtype=np.float64)
    scores = np.empty_like(source)
    observed = np.zeros_like(source, dtype=bool)
    for step in range(steps):
        selected = np.arange(nodes) if all_nodes else np.asarray([step % nodes])
        state[selected] = 0.75 * source[step, selected] + 0.25 * state[selected]
        observed[step, selected] = True
        scores[step] = state
    reports = steps * (nodes if all_nodes else 4)
    peers = steps * (nodes * 3 if all_nodes else 3)
    return SignalTrace(scores, observed, reports, peers)


def causal_calibrated_trace(
    values: np.ndarray,
    spec: Mapping[str, Any],
    *,
    commissioning_steps: int,
) -> CalibratedTrace:
    """Normalize each paid score by a quantile of strictly prior paid scores."""

    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or not np.all(np.isfinite(source)):
        raise ValueError("online-calibration score matrix is invalid")
    steps, nodes = source.shape
    if not 0 < commissioning_steps < steps:
        raise ValueError("online-calibration commissioning prefix is invalid")
    scope = str(spec["scope"])
    calibration = str(spec["calibration"])
    quantile = float(spec["quantile"])
    window = spec["window_observations"]
    stride = spec["update_stride_steps"]
    if scope not in {"global", "per_node"} or calibration not in {
        "commissioning_prefix",
        "expanding",
        "rolling",
    }:
        raise ValueError("online-calibration mechanism is unsupported")
    state = np.zeros(nodes, dtype=np.float64)
    normalized_state = np.zeros(nodes, dtype=np.float64)
    scores = np.empty_like(source)
    observed = np.zeros_like(source, dtype=bool)
    thresholds = np.full(steps, np.nan, dtype=np.float64)
    global_history: list[float] = []
    node_history: list[list[float]] = [[] for _ in range(nodes)]
    global_threshold: float | None = None
    updates = 0
    for step in range(steps):
        target = step % nodes
        current = 0.75 * source[step, target] + 0.25 * state[target]
        state[target] = current
        observed[step, target] = True
        if step >= commissioning_steps:
            if scope == "per_node":
                history = node_history[target]
                if calibration == "rolling":
                    history = history[-int(window) :]
                threshold = _higher_quantile(history, quantile)
                updates += 1
            else:
                should_update = global_threshold is None or (
                    calibration != "commissioning_prefix"
                    and (step - commissioning_steps) % int(stride) == 0
                )
                if should_update:
                    history = global_history
                    if calibration == "rolling":
                        history = history[-int(window) :]
                    global_threshold = _higher_quantile(history, quantile)
                    updates += 1
                threshold = float(global_threshold)
            thresholds[step] = threshold
            normalized_state[target] = current / threshold
        global_history.append(float(current))
        node_history[target].append(float(current))
        scores[step] = normalized_state
    finite = thresholds[np.isfinite(thresholds)]
    if len(finite) != steps - commissioning_steps or not np.all(np.isfinite(scores)):
        raise ValueError("online calibration did not cover the post-commissioning stream")
    return CalibratedTrace(
        SignalTrace(scores, observed, steps * 4, steps * 3),
        thresholds,
        updates,
    )


def _threshold_summary(calibrated: CalibratedTrace | None) -> dict[str, Any]:
    if calibrated is None:
        return {
            "calibration_updates": 0,
            "decision_threshold_minimum": None,
            "decision_threshold_median": None,
            "decision_threshold_maximum": None,
        }
    finite = calibrated.decision_thresholds[
        np.isfinite(calibrated.decision_thresholds)
    ]
    return {
        "calibration_updates": calibrated.calibration_updates,
        "decision_threshold_minimum": float(np.min(finite)),
        "decision_threshold_median": float(np.median(finite)),
        "decision_threshold_maximum": float(np.max(finite)),
    }


def _quarter_rows(
    mechanism: str,
    case: FaultCase,
    trace: SignalTrace,
    threshold: float,
    persistence: int,
) -> list[dict[str, Any]]:
    alarms = _alarm_state(trace, threshold, persistence)
    rows = []
    for quarter in range(4):
        left = len(case.labels) * quarter // 4
        right = len(case.labels) * (quarter + 1) // 4
        labels = case.labels[left:right]
        scores = trace.scores[left:right]
        observed = trace.observed[left:right]
        healthy_observed = observed & ~labels
        rows.append(
            {
                "mechanism": mechanism,
                "case_id": case.case_id,
                "quarter": quarter + 1,
                "full_node_step_score_auprc": _average_precision(labels, scores),
                "healthy_observations": int(np.sum(healthy_observed)),
                "false_positive_observations": int(
                    np.sum(alarms[left:right] & healthy_observed)
                ),
                "false_positive_observation_rate": float(
                    np.sum(alarms[left:right] & healthy_observed)
                    / np.sum(healthy_observed)
                ),
            }
        )
    return rows


def _aggregate(mechanism: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    healthy = sum(int(row["healthy_observations"]) for row in rows)
    false = sum(int(row["false_positive_observations"]) for row in rows)
    return {
        "mechanism": mechanism,
        "cases": len(rows),
        "mean_full_node_step_score_auprc": float(
            np.mean([float(row["full_node_step_score_auprc"]) for row in rows])
        ),
        "mean_observed_sample_auprc": float(
            np.mean([float(row["observed_sample_auprc"]) for row in rows])
        ),
        "mean_interval_recall": float(
            np.mean([float(row["interval_recall"]) for row in rows])
        ),
        "mean_censored_detection_delay_steps": float(
            np.mean([float(row["mean_censored_detection_delay_steps"]) for row in rows])
        ),
        "mean_censored_recovery_delay_steps": float(
            np.mean([float(row["mean_censored_recovery_delay_steps"]) for row in rows])
        ),
        "pooled_false_positive_observation_rate": float(false / healthy),
        "sample_reports_per_case": int(rows[0]["sample_reports"]),
        "peer_values_consumed_per_case": int(rows[0]["peer_values_consumed"]),
    }


def _score_inputs(
    cases: Sequence[FaultCase], models: CommonModeModels
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        case.case_id: score_matrices(
            case.corrupt_pressure,
            models.spatial,
            start=case.partition_start,
            stop=case.partition_stop,
        )
        for case in cases
    }


def _mechanism_traces(
    mechanism: Mapping[str, Any],
    cases: Sequence[FaultCase],
    inputs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    models: CommonModeModels,
    commissioning_steps: int,
) -> tuple[list[SignalTrace], list[CalibratedTrace | None]]:
    mechanism_id = str(mechanism["id"])
    traces: list[SignalTrace] = []
    calibrated_rows: list[CalibratedTrace | None] = []
    for case in cases:
        if mechanism_id == "exact_current_fault_label":
            traces.append(
                SignalTrace(
                    case.labels.astype(np.float64),
                    np.ones_like(case.labels),
                    0,
                    0,
                )
            )
            calibrated_rows.append(None)
            continue
        target, common = inputs[case.case_id]
        values = _base_scores(target, common, models, str(mechanism["score"]))
        if str(mechanism["calibration"]) == "frozen_2018":
            traces.append(
                fixed_probe_trace(
                    values,
                    all_nodes=mechanism_id
                    == "privileged_all_node_current_common_ols_ewma",
                )
            )
            calibrated_rows.append(None)
        else:
            calibrated = causal_calibrated_trace(
                values, mechanism, commissioning_steps=commissioning_steps
            )
            traces.append(calibrated.trace)
            calibrated_rows.append(calibrated)
    return traces, calibrated_rows


def _point(
    mechanism: Mapping[str, Any],
    cases: Sequence[FaultCase],
    traces: Sequence[SignalTrace],
    development: BattLeDIMData,
    parent_config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if mechanism["id"] == "exact_current_fault_label":
        return {"threshold": 0.5, "positive_observations_required": 1}, []
    if mechanism["calibration"] == "frozen_2018":
        return select_operating_point(cases, traces, development, parent_config)
    return {
        "threshold": 1.0,
        "positive_observations_required": int(mechanism["persistence"]),
        "selection": "predeclared_consumed_year_diagnostic_parameter",
    }, []


def _evaluate_rows(
    mechanism: str,
    cases: Sequence[FaultCase],
    traces: Sequence[SignalTrace],
    calibrated: Sequence[CalibratedTrace | None],
    point: Mapping[str, Any],
    data: BattLeDIMData | BattLeDIMHeldYear,
    process_window: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, quarters = [], []
    for case, trace, calibration in zip(cases, traces, calibrated, strict=True):
        row = evaluate_trace(
            case,
            trace,
            threshold=float(point["threshold"]),
            persistence=int(point["positive_observations_required"]),
            leak_onset_mask=leak_onset_mask(
                data, case.partition_start, case.partition_stop, process_window
            ),
        )
        rows.append(
            {
                "mechanism": mechanism,
                "report_limited": mechanism in REPORT_LIMITED,
                "privileged_diagnostic": mechanism in PRIVILEGED,
                **row,
                **_threshold_summary(calibration),
            }
        )
        quarters.extend(
            _quarter_rows(
                mechanism,
                case,
                trace,
                float(point["threshold"]),
                int(point["positive_observations_required"]),
            )
        )
    return rows, quarters


def run_online_calibration_diagnostic(
    development: BattLeDIMData,
    held: BattLeDIMHeldYear,
    parent_config: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Run all frozen mechanisms on identical inherited tapes and score inputs."""

    models = fit_common_mode_models(development, parent_config)
    development_cases = _development_cases(
        np.asarray(development.sensors.x[:, :, 0], dtype=np.float64),
        models,
        parent_config,
    )
    evaluation_cases = _evaluation_cases(held.pressure_m, models, parent_config)
    development_inputs = _score_inputs(development_cases, models)
    evaluation_inputs = _score_inputs(evaluation_cases, models)
    commissioning = int(config["data_semantics"]["clean_commissioning_prefix_steps"])
    process_window = int(config["metrics"]["process_onset_window_steps"])
    selections, development_aggregates, evaluation_rows = [], [], []
    evaluation_quarters, evaluation_aggregates, fit_grids = [], [], []
    for mechanism in config["mechanisms"]:
        mechanism_id = str(mechanism["id"])
        dev_traces, dev_calibrated = _mechanism_traces(
            mechanism,
            development_cases,
            development_inputs,
            models,
            commissioning,
        )
        point, grid = _point(
            mechanism, development_cases, dev_traces, development, parent_config
        )
        dev_rows, _ = _evaluate_rows(
            mechanism_id,
            development_cases,
            dev_traces,
            dev_calibrated,
            point,
            development,
            process_window,
        )
        eval_traces, eval_calibrated = _mechanism_traces(
            mechanism,
            evaluation_cases,
            evaluation_inputs,
            models,
            commissioning,
        )
        eval_rows, quarters = _evaluate_rows(
            mechanism_id,
            evaluation_cases,
            eval_traces,
            eval_calibrated,
            point,
            held,
            process_window,
        )
        selections.append({"mechanism": mechanism_id, **point})
        fit_grids.append({"mechanism": mechanism_id, "rows": grid})
        development_aggregates.append(_aggregate(mechanism_id, dev_rows))
        evaluation_rows.extend(eval_rows)
        evaluation_quarters.extend(quarters)
        evaluation_aggregates.append(_aggregate(mechanism_id, eval_rows))
    by_id = {row["mechanism"]: row for row in evaluation_aggregates}
    reference = by_id["frozen_common_ols_ewma"]
    criteria = config["diagnostic_interpretation"][
        "calibration_limited_if_any_causal_report_limited_mechanism"
    ]
    root_cause_rows = []
    for mechanism in REPORT_LIMITED:
        if not mechanism.startswith("causal_"):
            continue
        row = by_id[mechanism]
        gain = (
            row["mean_full_node_step_score_auprc"]
            - reference["mean_full_node_step_score_auprc"]
        ) / reference["mean_full_node_step_score_auprc"]
        passed = (
            row["mean_full_node_step_score_auprc"] >= criteria["minimum_mean_auprc"]
            and row["mean_interval_recall"] >= criteria["minimum_mean_interval_recall"]
            and row["pooled_false_positive_observation_rate"]
            <= criteria["maximum_pooled_false_positive_observation_rate"]
            and gain >= criteria["minimum_relative_auprc_gain_over_frozen_common_ols"]
        )
        root_cause_rows.append(
            {
                "mechanism": mechanism,
                "relative_auprc_gain_over_frozen_common_ols": gain,
                "met_exploratory_root_cause_criteria": passed,
            }
        )
    passed = [row["mechanism"] for row in root_cause_rows if row["met_exploratory_root_cause_criteria"]]
    return {
        "schema": "autorole.battledim-online-calibration-diagnostic-result.v1",
        "decision": (
            "CALIBRATION_LIMITED_ROOT_CAUSE_ON_CONSUMED_YEAR__SEEK_INDEPENDENT_CONFIRMATION"
            if passed
            else "CALIBRATION_DID_NOT_RESCUE_CONSUMED_YEAR__CLOSE_OR_PIVOT"
        ),
        "model_sha256": models.model_sha256,
        "development_selections": selections,
        "development_fit_grids": fit_grids,
        "development_aggregate_rows": development_aggregates,
        "evaluation_rows": evaluation_rows,
        "evaluation_quarter_rows": evaluation_quarters,
        "evaluation_aggregate_rows": evaluation_aggregates,
        "root_cause_assessment": {
            "reference": "frozen_common_ols_ewma",
            "criteria": criteria,
            "rows": root_cause_rows,
            "mechanisms_meeting_exploratory_criteria": passed,
            "fresh_confirmation": False,
            "interpretation": (
                "A causal calibration mechanism can recover the consumed-year task, so the parent "
                "failure is calibration-limited; no post-outcome mechanism is confirmatory."
                if passed
                else "No causal calibration mechanism recovered the consumed-year task."
            ),
        },
        "fault_tapes": {
            "development": [
                {"case_id": case.case_id, "tape_sha256": case.tape_sha256}
                for case in development_cases
            ],
            "evaluation": [
                {"case_id": case.case_id, "tape_sha256": case.tape_sha256}
                for case in evaluation_cases
            ],
        },
        "boundaries": config["boundaries"],
    }


__all__ = [
    "CalibratedTrace",
    "causal_calibrated_trace",
    "fixed_probe_trace",
    "run_online_calibration_diagnostic",
]
