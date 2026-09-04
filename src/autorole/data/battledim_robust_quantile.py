"""Matched robust online-quantile mechanisms for consumed BattLeDIM cases."""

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
from autorole.data.battledim_online_calibration import (
    causal_calibrated_trace,
    fixed_probe_trace,
)
from autorole.data.battledim_robust_quantile_config import (
    ETA_GRID,
    LEGAL_FAMILIES,
    PERSISTENCE_GRID,
    PRIVILEGED_FAMILIES,
)


@dataclass(frozen=True)
class RobustThresholdTrace:
    trace: SignalTrace
    decision_thresholds: np.ndarray
    calibration_updates: int
    rejected_updates: int


def _validated_scores(values: np.ndarray, commissioning_steps: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or not np.all(np.isfinite(source))
        or not 0 < commissioning_steps < len(source)
    ):
        raise ValueError("robust-quantile score matrix or commissioning cut is invalid")
    return source


def _higher_quantile(values: Sequence[float], quantile: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("robust-quantile history is empty or non-finite")
    return max(float(np.quantile(array, quantile, method="higher")), 1e-12)


def stochastic_quantile_trace(
    values: np.ndarray,
    *,
    commissioning_steps: int,
    quantile: float,
    eta: float,
    scope: str,
) -> RobustThresholdTrace:
    """Causal magnitude-independent stochastic quantile with pooled warm start."""

    source = _validated_scores(values, commissioning_steps)
    if scope not in {"global", "per_node"} or not 0.0 < quantile < 1.0 or eta <= 0.0:
        raise ValueError("stochastic-quantile parameters are invalid")
    steps, nodes = source.shape
    raw_state = np.zeros(nodes, dtype=np.float64)
    normalized_state = np.zeros(nodes, dtype=np.float64)
    scores = np.zeros_like(source)
    observed = np.zeros_like(source, dtype=bool)
    thresholds = np.full(steps, np.nan, dtype=np.float64)
    commissioning: list[float] = []
    log_threshold: float | np.ndarray | None = None
    for step in range(steps):
        target = step % nodes
        current = 0.75 * source[step, target] + 0.25 * raw_state[target]
        raw_state[target] = current
        observed[step, target] = True
        if step < commissioning_steps:
            commissioning.append(float(current))
        else:
            if log_threshold is None:
                initial = np.log(_higher_quantile(commissioning, quantile))
                log_threshold = (
                    float(initial)
                    if scope == "global"
                    else np.full(nodes, initial, dtype=np.float64)
                )
            prior_log = (
                float(log_threshold)
                if scope == "global"
                else float(log_threshold[target])
            )
            threshold = float(np.exp(prior_log))
            if not np.isfinite(threshold) or threshold <= 0.0:
                raise ValueError("stochastic quantile became non-finite")
            thresholds[step] = threshold
            normalized_state[target] = current / threshold
            next_log = prior_log + eta * (quantile - float(current <= threshold))
            if scope == "global":
                log_threshold = next_log
            else:
                log_threshold[target] = next_log
        scores[step] = normalized_state
    return RobustThresholdTrace(
        SignalTrace(scores, observed, steps * 4, steps * 3),
        thresholds,
        steps - commissioning_steps,
        0,
    )


def _rolling_trace(
    values: np.ndarray,
    *,
    commissioning_steps: int,
    quantile: float,
    window_observations: int,
    update_rule: str,
    cap_multiplier: float,
    update_mask: np.ndarray | None = None,
    clean_update_values: np.ndarray | None = None,
) -> RobustThresholdTrace:
    source = _validated_scores(values, commissioning_steps)
    update_source = source if clean_update_values is None else _validated_scores(
        clean_update_values, commissioning_steps
    )
    if update_source.shape != source.shape or window_observations < 1:
        raise ValueError("rolling robust-quantile update source is invalid")
    if update_rule not in {"hard_reject", "winsor", "fault_label_excluded", "clean_twin"}:
        raise ValueError("rolling robust-quantile rule is unsupported")
    mask = None if update_mask is None else np.asarray(update_mask, dtype=bool)
    if mask is not None and mask.shape != source.shape:
        raise ValueError("privileged update mask is misaligned")
    steps, nodes = source.shape
    raw_state = np.zeros(nodes, dtype=np.float64)
    update_state = np.zeros(nodes, dtype=np.float64)
    normalized_state = np.zeros(nodes, dtype=np.float64)
    scores = np.zeros_like(source)
    observed = np.zeros_like(source, dtype=bool)
    thresholds = np.full(steps, np.nan, dtype=np.float64)
    histories: list[list[float]] = [[] for _ in range(nodes)]
    updates = rejected = 0
    for step in range(steps):
        target = step % nodes
        current = 0.75 * source[step, target] + 0.25 * raw_state[target]
        update_current = 0.75 * update_source[step, target] + 0.25 * update_state[target]
        raw_state[target], update_state[target] = current, update_current
        observed[step, target] = True
        history = histories[target]
        if step < commissioning_steps:
            history.append(float(update_current))
        else:
            threshold = _higher_quantile(history[-window_observations:], quantile)
            thresholds[step] = threshold
            normalized_state[target] = current / threshold
            accepted = True
            appended = float(update_current)
            if update_rule == "hard_reject":
                accepted = current <= threshold
                appended = float(current)
            elif update_rule == "winsor":
                appended = min(float(current), cap_multiplier * threshold)
            elif update_rule == "fault_label_excluded":
                accepted = not bool(mask[step, target])
                appended = float(current)
            if accepted:
                history.append(appended)
                updates += 1
            else:
                rejected += 1
        scores[step] = normalized_state
    return RobustThresholdTrace(
        SignalTrace(scores, observed, steps * 4, steps * 3),
        thresholds,
        updates,
        rejected,
    )


def rolling_guard_trace(
    values: np.ndarray,
    *,
    commissioning_steps: int,
    quantile: float,
    window_observations: int,
    update_rule: str,
    cap_multiplier: float = 2.0,
) -> RobustThresholdTrace:
    """Legal causal update guards; accepts neither labels nor clean truth."""

    if update_rule not in {"hard_reject", "winsor"}:
        raise ValueError("legal rolling guard must be hard_reject or winsor")
    return _rolling_trace(
        values,
        commissioning_steps=commissioning_steps,
        quantile=quantile,
        window_observations=window_observations,
        update_rule=update_rule,
        cap_multiplier=cap_multiplier,
    )


def privileged_fault_excluded_trace(
    values: np.ndarray, labels: np.ndarray, *, commissioning_steps: int, quantile: float, window_observations: int
) -> RobustThresholdTrace:
    return _rolling_trace(
        values,
        commissioning_steps=commissioning_steps,
        quantile=quantile,
        window_observations=window_observations,
        update_rule="fault_label_excluded",
        cap_multiplier=2.0,
        update_mask=labels,
    )


def privileged_clean_twin_trace(
    values: np.ndarray, clean_values: np.ndarray, *, commissioning_steps: int, quantile: float, window_observations: int
) -> RobustThresholdTrace:
    return _rolling_trace(
        values,
        commissioning_steps=commissioning_steps,
        quantile=quantile,
        window_observations=window_observations,
        update_rule="clean_twin",
        cap_multiplier=2.0,
        clean_update_values=clean_values,
    )


def _wrap(trace: SignalTrace, thresholds: np.ndarray | None = None) -> RobustThresholdTrace:
    values = np.full(len(trace.scores), np.nan) if thresholds is None else thresholds
    return RobustThresholdTrace(trace, values, 0, 0)


def _threshold_summary(row: RobustThresholdTrace) -> dict[str, Any]:
    finite = row.decision_thresholds[np.isfinite(row.decision_thresholds)]
    return {
        "calibration_updates": row.calibration_updates,
        "rejected_updates": row.rejected_updates,
        "decision_threshold_minimum": float(np.min(finite)) if len(finite) else None,
        "decision_threshold_median": float(np.median(finite)) if len(finite) else None,
        "decision_threshold_maximum": float(np.max(finite)) if len(finite) else None,
    }


def _evaluate(
    family: str,
    cases: Sequence[FaultCase],
    traces: Sequence[RobustThresholdTrace],
    data: BattLeDIMData | BattLeDIMHeldYear,
    persistence: int,
    process_window: int,
    eta: float | None,
    alarm_threshold: float = 1.0,
) -> list[dict[str, Any]]:
    rows = []
    for case, calibrated in zip(cases, traces, strict=True):
        metrics = evaluate_trace(
            case,
            calibrated.trace,
            threshold=alarm_threshold,
            persistence=persistence,
            leak_onset_mask=leak_onset_mask(data, case.partition_start, case.partition_stop, process_window),
        )
        rows.append(
            {
                "mechanism": family,
                "eta": eta,
                **metrics,
                **_threshold_summary(calibrated),
            }
        )
    return rows


def _quarter_rows(
    family: str,
    case: FaultCase,
    calibrated: RobustThresholdTrace,
    *,
    threshold: float,
    persistence: int,
) -> list[dict[str, Any]]:
    alarms = _alarm_state(calibrated.trace, threshold, persistence)
    rows = []
    for quarter in range(4):
        left = len(case.labels) * quarter // 4
        right = len(case.labels) * (quarter + 1) // 4
        labels = case.labels[left:right]
        scores = calibrated.trace.scores[left:right]
        observed = calibrated.trace.observed[left:right]
        healthy = observed & ~labels
        rows.append(
            {
                "mechanism": family,
                "case_id": case.case_id,
                "quarter": quarter + 1,
                "full_node_step_score_auprc": _average_precision(labels, scores),
                "healthy_observations": int(np.sum(healthy)),
                "false_positive_observations": int(
                    np.sum(alarms[left:right] & healthy)
                ),
                "false_positive_observation_rate": float(
                    np.sum(alarms[left:right] & healthy) / np.sum(healthy)
                ),
            }
        )
    return rows


def _aggregate(family: str, rows: Sequence[Mapping[str, Any]], eta: float | None, persistence: int) -> dict[str, Any]:
    healthy = sum(int(row["healthy_observations"]) for row in rows)
    false = sum(int(row["false_positive_observations"]) for row in rows)
    return {
        "mechanism": family,
        "eta": eta,
        "positive_observations_required": persistence,
        "cases": len(rows),
        "mean_full_node_step_score_auprc": float(np.mean([row["full_node_step_score_auprc"] for row in rows])),
        "mean_observed_sample_auprc": float(np.mean([row["observed_sample_auprc"] for row in rows])),
        "mean_interval_recall": float(np.mean([row["interval_recall"] for row in rows])),
        "mean_censored_detection_delay_steps": float(np.mean([row["mean_censored_detection_delay_steps"] for row in rows])),
        "mean_censored_recovery_delay_steps": float(np.mean([row["mean_censored_recovery_delay_steps"] for row in rows])),
        "pooled_false_positive_observation_rate": float(false / healthy),
        "sample_reports_per_case": int(rows[0]["sample_reports"]),
        "peer_values_consumed_per_case": int(rows[0]["peer_values_consumed"]),
    }


def _select(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    selection = config["selection"]
    feasible = [
        row for row in rows
        if row["pooled_false_positive_observation_rate"] <= selection["maximum_development_false_positive_observation_rate"]
        and row["mean_interval_recall"] >= selection["minimum_development_interval_recall"]
    ]
    selected = min(
        feasible or rows,
        key=lambda row: (
            -row["mean_full_node_step_score_auprc"],
            -row["mean_interval_recall"],
            row["mean_censored_detection_delay_steps"],
            row["pooled_false_positive_observation_rate"],
            row["grid_index"],
        ),
    )
    return {**selected, "development_constraints_met": bool(feasible)}


def _score_values(
    cases: Sequence[FaultCase], clean_pressure: np.ndarray, models: CommonModeModels
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    corrupt, clean, clean_cache = {}, {}, {}
    for case in cases:
        target, common = score_matrices(case.corrupt_pressure, models.spatial, start=case.partition_start, stop=case.partition_stop)
        corrupt[case.case_id] = adjusted_scores(target, common, models)
        key = (case.partition_start, case.partition_stop)
        if key not in clean_cache:
            target, common = score_matrices(clean_pressure, models.spatial, start=key[0], stop=key[1])
            clean_cache[key] = adjusted_scores(target, common, models)
        clean[case.case_id] = clean_cache[key]
    return corrupt, clean


def _traces(
    family: str,
    cases: Sequence[FaultCase],
    values: Mapping[str, np.ndarray],
    clean: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    eta: float | None,
) -> list[RobustThresholdTrace]:
    calibration, commissioning = config["calibration"], int(config["data_semantics"]["clean_commissioning_prefix_steps"])
    quantile, window = float(calibration["target_quantile"]), int(calibration["rolling_window_observations"])
    output = []
    for case in cases:
        source = values[case.case_id]
        if family == "frozen_common_ols_ewma":
            row = _wrap(fixed_probe_trace(source))
        elif family == "causal_rolling_node_512_q99":
            base = causal_calibrated_trace(source, {"scope": "per_node", "calibration": "rolling", "quantile": quantile, "window_observations": window, "update_stride_steps": 1}, commissioning_steps=commissioning)
            row = RobustThresholdTrace(base.trace, base.decision_thresholds, base.calibration_updates, 0)
        elif family.startswith("stochastic_"):
            row = stochastic_quantile_trace(source, commissioning_steps=commissioning, quantile=quantile, eta=float(eta), scope="global" if family == "stochastic_global_q99" else "per_node")
        elif family == "causal_hard_reject_node_512_q99":
            row = rolling_guard_trace(source, commissioning_steps=commissioning, quantile=quantile, window_observations=window, update_rule="hard_reject")
        elif family == "causal_winsor_node_512_q99_cap2":
            row = rolling_guard_trace(source, commissioning_steps=commissioning, quantile=quantile, window_observations=window, update_rule="winsor", cap_multiplier=float(calibration["winsor_cap_multiplier"]))
        elif family == "privileged_fault_label_excluded_node_512_q99":
            row = privileged_fault_excluded_trace(source, case.labels, commissioning_steps=commissioning, quantile=quantile, window_observations=window)
        elif family == "privileged_clean_twin_node_512_q99":
            row = privileged_clean_twin_trace(source, clean[case.case_id], commissioning_steps=commissioning, quantile=quantile, window_observations=window)
        else:
            raise ValueError(f"unsupported robust-quantile family: {family}")
        output.append(row)
    return output


def _gate(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    decision = config["decision"]
    candidate = {row["case_id"]: row for row in rows if row["mechanism"] == decision["candidate_family"]}
    reference = {row["case_id"]: row for row in rows if row["mechanism"] == decision["reference"]}
    if candidate.keys() != reference.keys() or len(candidate) != 6:
        raise ValueError("robust-quantile gate roster changed")
    case_rows = []
    for case_id, cand in candidate.items():
        ref = reference[case_id]
        gain = (cand["full_node_step_score_auprc"] - ref["full_node_step_score_auprc"]) / ref["full_node_step_score_auprc"]
        noninferior = cand["interval_recall"] >= ref["interval_recall"] and cand["mean_censored_detection_delay_steps"] <= ref["mean_censored_detection_delay_steps"]
        matched = cand["sample_reports"] == ref["sample_reports"] and cand["peer_values_consumed"] == ref["peer_values_consumed"]
        passed = gain >= decision["minimum_case_relative_auprc_gain"] and cand["full_node_step_score_auprc"] >= decision["minimum_absolute_auprc"] and cand["interval_recall"] >= decision["minimum_interval_recall"] and cand["false_positive_observation_rate"] <= decision["maximum_false_positive_observation_rate"] and noninferior and matched
        case_rows.append({"case_id": case_id, "relative_auprc_gain": gain, "task_metrics_noninferior": noninferior, "matched_paid_k4_work": matched, "passed": passed})
    cand_agg = _aggregate(decision["candidate_family"], list(candidate.values()), None, int(next(iter(candidate.values()))["positive_observations_required"]))
    ref_agg = _aggregate(decision["reference"], list(reference.values()), None, int(next(iter(reference.values()))["positive_observations_required"]))
    agg_gain = (cand_agg["mean_full_node_step_score_auprc"] - ref_agg["mean_full_node_step_score_auprc"]) / ref_agg["mean_full_node_step_score_auprc"]
    agg_pass = agg_gain >= decision["minimum_case_relative_auprc_gain"] and cand_agg["mean_full_node_step_score_auprc"] >= decision["minimum_absolute_auprc"] and cand_agg["mean_interval_recall"] >= max(decision["minimum_interval_recall"], ref_agg["mean_interval_recall"]) and cand_agg["mean_censored_detection_delay_steps"] <= ref_agg["mean_censored_detection_delay_steps"] and cand_agg["pooled_false_positive_observation_rate"] <= decision["maximum_false_positive_observation_rate"]
    passed = sum(row["passed"] for row in case_rows) >= decision["minimum_evaluation_cases_passing"] and agg_pass
    return {"candidate": decision["candidate_family"], "reference": decision["reference"], "case_rows": case_rows, "cases_passing": sum(row["passed"] for row in case_rows), "aggregate_relative_auprc_gain": agg_gain, "aggregate_gate_met": agg_pass, "passed": passed}


def run_robust_quantile_diagnostic(
    development: BattLeDIMData,
    held: BattLeDIMHeldYear,
    parent_config: Mapping[str, Any],
    config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit every mechanism family on development, then evaluate only frozen selections."""

    models = fit_common_mode_models(development, parent_config)
    dev_cases = _development_cases(np.asarray(development.sensors.x[:, :, 0]), models, parent_config)
    eval_cases = _evaluation_cases(held.pressure_m, models, parent_config)
    dev_values, dev_clean = _score_values(dev_cases, np.asarray(development.sensors.x[:, :, 0]), models)
    eval_values, eval_clean = _score_values(eval_cases, held.pressure_m, models)
    process_window = int(config["metrics"]["process_onset_window_steps"])
    development_rows, development_grid, selections, evaluation_rows = [], [], [], []
    evaluation_quarters = []
    selected_traces: dict[str, list[RobustThresholdTrace]] = {}
    for family in LEGAL_FAMILIES + PRIVILEGED_FAMILIES:
        if family == "frozen_common_ols_ewma":
            dev_traces = _traces(
                family, dev_cases, dev_values, dev_clean, config, None
            )
            point, fit_grid = select_operating_point(
                dev_cases,
                [row.trace for row in dev_traces],
                development,
                parent_config,
            )
            dev_rows = _evaluate(
                family,
                dev_cases,
                dev_traces,
                development,
                int(point["positive_observations_required"]),
                process_window,
                None,
                float(point["threshold"]),
            )
            aggregate = _aggregate(
                family,
                dev_rows,
                None,
                int(point["positive_observations_required"]),
            )
            aggregate["grid_index"] = 0
            selected = {
                "mechanism": family,
                "eta": None,
                **point,
                "development_constraints_met": bool(
                    point["fit_false_positive_cap_met"]
                ),
            }
            development_rows.extend(dev_rows)
            development_grid.append(
                {
                    "mechanism": family,
                    "parent_fit_grid": fit_grid,
                    "rows": [aggregate],
                }
            )
            selections.append(selected)
            eval_traces = _traces(
                family, eval_cases, eval_values, eval_clean, config, None
            )
            selected_traces[family] = eval_traces
            evaluation_rows.extend(
                _evaluate(
                    family,
                    eval_cases,
                    eval_traces,
                    held,
                    int(point["positive_observations_required"]),
                    process_window,
                    None,
                    float(point["threshold"]),
                )
            )
            for case, trace in zip(eval_cases, eval_traces, strict=True):
                evaluation_quarters.extend(
                    _quarter_rows(
                        family,
                        case,
                        trace,
                        threshold=float(point["threshold"]),
                        persistence=int(point["positive_observations_required"]),
                    )
                )
            continue
        etas = ETA_GRID if family.startswith("stochastic_") else (None,)
        fixed_persistence = {"causal_rolling_node_512_q99", *PRIVILEGED_FAMILIES}
        persistences = PERSISTENCE_GRID if family not in fixed_persistence else (2,)
        family_grid, cache = [], {}
        for eta in etas:
            traces = _traces(family, dev_cases, dev_values, dev_clean, config, eta)
            cache[eta] = traces
            for persistence in persistences:
                rows = _evaluate(family, dev_cases, traces, development, persistence, process_window, eta)
                aggregate = _aggregate(family, rows, eta, persistence)
                aggregate["grid_index"] = len(family_grid)
                family_grid.append(aggregate)
                development_rows.extend(rows)
        if family in {"causal_rolling_node_512_q99"} | set(PRIVILEGED_FAMILIES):
            selected = {**family_grid[0], "development_constraints_met": True}
            development_grid.append({"mechanism": family, "rows": family_grid})
        else:
            selected = _select(family_grid, config)
            development_grid.append({"mechanism": family, "rows": family_grid})
        selections.append(selected)
        selected_eta = selected.get("eta")
        eval_traces = _traces(family, eval_cases, eval_values, eval_clean, config, selected_eta)
        selected_traces[family] = eval_traces
        evaluation_rows.extend(_evaluate(family, eval_cases, eval_traces, held, int(selected["positive_observations_required"]), process_window, selected_eta))
        for case, trace in zip(eval_cases, eval_traces, strict=True):
            evaluation_quarters.extend(
                _quarter_rows(
                    family,
                    case,
                    trace,
                    threshold=1.0,
                    persistence=int(selected["positive_observations_required"]),
                )
            )
    parent_lookup = {(row["mechanism"], row["case_id"]): row for row in parent_result["evaluation_rows"]}
    comparison_keys = ("full_node_step_score_auprc", "observed_sample_auprc", "interval_recall", "mean_censored_detection_delay_steps", "false_positive_observation_rate", "sample_reports", "peer_values_consumed")
    reproduced = all(np.isclose(row[key], parent_lookup[(row["mechanism"], row["case_id"])][key], rtol=0.0, atol=1e-12) for row in evaluation_rows if row["mechanism"] in {"frozen_common_ols_ewma", "causal_rolling_node_512_q99"} for key in comparison_keys)
    if not reproduced:
        raise RuntimeError("robust-quantile matrix did not reproduce its parent")
    contamination = []
    parent_traces = selected_traces["causal_rolling_node_512_q99"]
    clean_traces = selected_traces["privileged_clean_twin_node_512_q99"]
    label_traces = selected_traces["privileged_fault_label_excluded_node_512_q99"]
    for case, base, clean, label in zip(eval_cases, parent_traces, clean_traces, label_traces, strict=True):
        target = np.arange(len(case.labels)) % case.labels.shape[1]
        fault = case.labels[np.arange(len(case.labels)), target]
        finite = np.isfinite(base.decision_thresholds)
        clean_ratio = base.decision_thresholds[finite] / clean.decision_thresholds[finite]
        label_ratio = base.decision_thresholds[finite] / label.decision_thresholds[finite]
        fault_finite = fault[finite]
        contamination.append({"case_id": case.case_id, "include_over_clean_median_fault": float(np.median(clean_ratio[fault_finite])), "include_over_clean_maximum_fault": float(np.max(clean_ratio[fault_finite])), "include_over_clean_median_healthy": float(np.median(clean_ratio[~fault_finite])), "include_over_label_excluded_median_fault": float(np.median(label_ratio[fault_finite])), "include_over_label_excluded_maximum_fault": float(np.max(label_ratio[fault_finite]))})
    gate = _gate(evaluation_rows, config)
    return {
        "schema": "autorole.battledim-robust-quantile-diagnostic-result.v1",
        "decision": config["decision"]["if_pass"] if gate["passed"] else config["decision"]["otherwise"],
        "model_sha256": models.model_sha256,
        "parent_reproduction_verified": reproduced,
        "development_selections": selections,
        "development_grid_rows": development_grid,
        "development_case_rows": development_rows,
        "evaluation_rows": evaluation_rows,
        "evaluation_quarter_rows": evaluation_quarters,
        "contamination_diagnostics": contamination,
        "paired_gate": gate,
        "fault_tapes": {"development": [{"case_id": row.case_id, "tape_sha256": row.tape_sha256} for row in dev_cases], "evaluation": [{"case_id": row.case_id, "tape_sha256": row.tape_sha256} for row in eval_cases]},
        "boundaries": config["boundaries"],
    }


__all__ = ["RobustThresholdTrace", "privileged_clean_twin_trace",
           "privileged_fault_excluded_trace", "rolling_guard_trace",
           "run_robust_quantile_diagnostic", "stochastic_quantile_trace"]
