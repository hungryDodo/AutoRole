"""Bounded selector-by-statistic matrix for continuous BattLeDIM alarms."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData, LeakEvent
from autorole.data.battledim_continuous_evaluation import (
    emit_hysteretic_alarms,
    evaluate_incremental_alarm_stream,
    incremental_leak_windows,
)
from autorole.data.battledim_continuous_models import (
    fit_continuous_feature_models,
    score_correlated_hotelling,
    score_local_tail,
    score_pairwise_mre,
    selection_diagnostics,
    selector_indices,
)
from autorole.data.battledim_continuous_matrix_config import (
    LEGAL_STATISTICS,
    PRIVILEGED_STATISTICS,
    SELECTORS,
)
from autorole.data.battledim_reporting_opportunity import _leak_hops, _network_distances


def _events(data: BattLeDIMData, identifiers: Sequence[str]) -> tuple[LeakEvent, ...]:
    by_id = {event.pipe_id: event for event in data.leak_events}
    if len(by_id) != len(data.leak_events) or set(identifiers) - set(by_id):
        raise ValueError("BattLeDIM continuous-matrix event roster changed")
    result = tuple(by_id[value] for value in identifiers)
    if any(a.start_step >= b.start_step for a, b in zip(result, result[1:])):
        raise ValueError("BattLeDIM continuous-matrix events are not start ordered")
    return result


def _background_values(
    statistic: np.ndarray,
    events: Iterable[LeakEvent],
    *,
    start: int,
    stop: int,
    horizon: int,
) -> np.ndarray:
    windows = incremental_leak_windows(
        events,
        evaluation_start_step=start,
        evaluation_stop_step=stop,
        response_horizon_steps=horizon,
    )
    background = np.ones(stop - start, dtype=bool)
    for window in windows:
        background[window.start_step - start : window.stop_step_exclusive - start] = False
    values = np.asarray(statistic, dtype=np.float64)[start:stop][background]
    if values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("BattLeDIM continuous-matrix fit background is invalid")
    return values


def _compact(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in summary.items()
        if key not in {"alarm_rows"}
    }


def evaluate_alarm_grid(
    statistic: np.ndarray,
    location: np.ndarray,
    fit_events: Sequence[LeakEvent],
    validation_events: Sequence[LeakEvent],
    fit_hops: np.ndarray,
    validation_hops: np.ndarray,
    *,
    split: Mapping[str, Any],
    alarm_grid: Mapping[str, Any],
) -> list[dict[str, Any]]:
    values = np.asarray(statistic, dtype=np.float64)
    locations = np.asarray(location, dtype=np.int64)
    horizon = int(split["response_horizon_steps"])
    fit_start = int(split["fit_evaluation_start_step"])
    fit_stop = int(split["fit_evaluation_stop_step"])
    validation_start = int(split["validation_evaluation_start_step"])
    validation_stop = int(split["validation_evaluation_stop_step"])
    background = _background_values(
        values, fit_events, start=fit_start, stop=fit_stop, horizon=horizon
    )
    rows = []
    grid_index = 0
    for quantile in alarm_grid["threshold_background_quantiles"]:
        threshold = float(np.quantile(background, float(quantile), method="higher"))
        for persistence in alarm_grid["persistence_steps"]:
            for rearm in alarm_grid["rearm_below_steps"]:
                fit_alarms = emit_hysteretic_alarms(
                    values,
                    locations,
                    start_step=fit_start,
                    stop_step=fit_stop,
                    threshold=threshold,
                    persistence_steps=int(persistence),
                    rearm_below_steps=int(rearm),
                )
                validation_alarms = emit_hysteretic_alarms(
                    values,
                    locations,
                    start_step=validation_start,
                    stop_step=validation_stop,
                    threshold=threshold,
                    persistence_steps=int(persistence),
                    rearm_below_steps=int(rearm),
                )
                fit = evaluate_incremental_alarm_stream(
                    fit_alarms,
                    fit_events,
                    fit_hops,
                    evaluation_start_step=fit_start,
                    evaluation_stop_step=fit_stop,
                    response_horizon_steps=horizon,
                )
                validation = evaluate_incremental_alarm_stream(
                    validation_alarms,
                    validation_events,
                    validation_hops,
                    evaluation_start_step=validation_start,
                    evaluation_stop_step=validation_stop,
                    response_horizon_steps=horizon,
                )
                rows.append(
                    {
                        "grid_index": grid_index,
                        "threshold_background_quantile": float(quantile),
                        "threshold": threshold,
                        "persistence_steps": int(persistence),
                        "rearm_below_steps": int(rearm),
                        "fit": _compact(fit),
                        "validation": _compact(validation),
                    }
                )
                grid_index += 1
    return rows


def select_fit_operating_points(
    grid_rows: Sequence[Mapping[str, Any]],
    *,
    budgets_per_event: Sequence[int],
    fit_event_count: int,
) -> list[dict[str, Any]]:
    if not grid_rows or fit_event_count < 1:
        raise ValueError("BattLeDIM fit operating-point inputs are invalid")
    selected = []
    for budget in budgets_per_event:
        cap = int(budget) * fit_event_count

        def nuisance(row: Mapping[str, Any]) -> int:
            fit = row["fit"]
            return int(fit["false_positives"]) + int(fit["redundant_alarms"])

        feasible = [row for row in grid_rows if nuisance(row) <= cap]
        if feasible:
            choice = min(
                feasible,
                key=lambda row: (
                    row["fit"]["mean_censored_detection_delay_steps"],
                    row["fit"]["false_negatives"],
                    nuisance(row),
                    row["grid_index"],
                ),
            )
            fit_budget_met = True
        else:
            choice = min(
                grid_rows,
                key=lambda row: (
                    nuisance(row),
                    row["fit"]["mean_censored_detection_delay_steps"],
                    row["grid_index"],
                ),
            )
            fit_budget_met = False
        selected.append(
            {
                "fit_nuisance_budget_per_event": int(budget),
                "fit_nuisance_budget_total": cap,
                "fit_budget_met": fit_budget_met,
                **dict(choice),
            }
        )
    return selected


def compare_operating_points(
    candidate: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any]:
    candidate_summary = candidate["validation"]
    reference_summary = reference["validation"]
    candidate_delays = np.asarray(
        [row["detection_delay_steps"] for row in candidate_summary["event_rows"]],
        dtype=np.float64,
    )
    reference_delays = np.asarray(
        [row["detection_delay_steps"] for row in reference_summary["event_rows"]],
        dtype=np.float64,
    )
    if candidate_delays.shape != reference_delays.shape or candidate_delays.size < 1:
        raise ValueError("BattLeDIM operating-point event denominators differ")
    gains = np.zeros_like(reference_delays)
    positive = reference_delays > 0.0
    gains[positive] = 1.0 - candidate_delays[positive] / reference_delays[positive]
    reference_mean = float(reference_summary["mean_censored_detection_delay_steps"])
    candidate_mean = float(candidate_summary["mean_censored_detection_delay_steps"])
    nuisance_candidate = int(candidate_summary["false_positives"]) + int(
        candidate_summary["redundant_alarms"]
    )
    nuisance_reference = int(reference_summary["false_positives"]) + int(
        reference_summary["redundant_alarms"]
    )
    return {
        "candidate_grid_index": int(candidate["grid_index"]),
        "reference_grid_index": int(reference["grid_index"]),
        "mean_censored_delay_gain": (
            float(1.0 - candidate_mean / reference_mean) if reference_mean > 0.0 else 0.0
        ),
        "event_delay_gains": gains.tolist(),
        "events_at_or_above_15_percent_gain": int(np.sum(gains >= 0.15)),
        "candidate_false_positives": int(candidate_summary["false_positives"]),
        "reference_false_positives": int(reference_summary["false_positives"]),
        "candidate_redundant_alarms": int(candidate_summary["redundant_alarms"]),
        "reference_redundant_alarms": int(reference_summary["redundant_alarms"]),
        "candidate_false_negatives": int(candidate_summary["false_negatives"]),
        "reference_false_negatives": int(reference_summary["false_negatives"]),
        "candidate_nuisance_alarms": nuisance_candidate,
        "reference_nuisance_alarms": nuisance_reference,
        "no_more_false_alarms": bool(
            candidate_summary["false_positives"] <= reference_summary["false_positives"]
        ),
        "no_more_redundant_alarms": bool(
            candidate_summary["redundant_alarms"] <= reference_summary["redundant_alarms"]
        ),
        "no_more_false_negatives": bool(
            candidate_summary["false_negatives"] <= reference_summary["false_negatives"]
        ),
        "candidate_mean_censored_localization_hops": float(
            candidate_summary["mean_censored_localization_hops"]
        ),
        "reference_mean_censored_localization_hops": float(
            reference_summary["mean_censored_localization_hops"]
        ),
        "no_worse_censored_localization": bool(
            candidate_summary["mean_censored_localization_hops"]
            <= reference_summary["mean_censored_localization_hops"]
        ),
    }


def _work(
    selector: str,
    statistic: str,
    *,
    steps: int,
    nodes: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    work = config["work_accounting"]
    k = int(work["reports_per_step"])
    if statistic == "local_seasonal_tail_max":
        score_compute = (nodes if selector == SELECTORS[2] else k) * steps
        sink_compute = 0
    elif statistic == "selected_pairwise_mre":
        score_compute = nodes * steps if selector == SELECTORS[2] else 0
        sink_compute = int(work["selected_pairwise_compute_units_per_step"]) * steps
    elif statistic == "selected_correlated_hotelling":
        score_compute = nodes * steps if selector == SELECTORS[2] else 0
        sink_compute = int(work["selected_hotelling_compute_units_per_step"]) * steps
    else:
        return {"admission_eligible": False, "reason": "privileged_all_node_current_access"}
    return {
        "admission_eligible": False,
        "reason": "bounded_development_proxy_without_radio_or_matched_dynamic_compute",
        "sensing_ops": nodes * steps,
        "local_score_compute_units": score_compute,
        "sink_statistic_compute_units": sink_compute,
        "reports": k * steps,
        "payload_bytes": k * steps * int(work["payload_bytes_per_report"]),
    }


def _score(
    name: str,
    data: BattLeDIMData,
    selected: np.ndarray,
    models: Any,
) -> tuple[np.ndarray, np.ndarray]:
    pressure = np.asarray(data.sensors.x[:, :, 0], dtype=np.float64)
    if name == "local_seasonal_tail_max":
        return score_local_tail(models.local_tail_scores, selected)
    if name in {"selected_pairwise_mre", "all_node_pairwise_mre"}:
        return score_pairwise_mre(pressure, selected, models)
    if name in {"selected_correlated_hotelling", "all_node_correlated_hotelling"}:
        return score_correlated_hotelling(models, selected)
    raise ValueError(f"unsupported BattLeDIM statistic: {name}")


def run_continuous_mechanism_matrix(
    data: BattLeDIMData,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    split = config["split"]
    fit_events = _events(data, split["fit_event_ids"])
    validation_events = _events(data, split["validation_event_ids"])
    network_distances, node_lookup = _network_distances(data)
    fit_hops = _leak_hops(data, fit_events, network_distances, node_lookup)
    validation_hops = _leak_hops(data, validation_events, network_distances, node_lookup)
    features = config["features"]
    pressure = np.asarray(data.sensors.x[:, :, 0], dtype=np.float64)
    models = fit_continuous_feature_models(
        pressure,
        season_steps=int(features["season_steps"]),
        clean_stop_step=int(split["clean_model_fit_stop_step"]),
        fit_stop_step=int(split["fit_evaluation_stop_step"]),
        local_tail_history_steps=int(features["local_tail_history_steps"]),
        alpha=float(features["local_innovation_alpha"]),
        minimum_scale=float(features["minimum_scale_m"]),
        covariance_shrinkage=float(features["covariance_shrinkage"]),
    )
    k = int(config["selectors"]["reports_per_step"])
    selections = {
        name: selector_indices(
            models.local_tail_scores,
            kind=name,
            reports_per_step=k,
            static_subset=config["selectors"]["fit_detection_static_subset"],
        )
        for name in SELECTORS
    }
    all_nodes = np.tile(np.arange(pressure.shape[1], dtype=np.int16), (len(pressure), 1))
    grids: dict[tuple[str, str], list[dict[str, Any]]] = {}
    selected_points: dict[tuple[str, str, int], dict[str, Any]] = {}
    for selector, selected in selections.items():
        for statistic_name in LEGAL_STATISTICS:
            statistic, location = _score(statistic_name, data, selected, models)
            grid = evaluate_alarm_grid(
                statistic,
                location,
                fit_events,
                validation_events,
                fit_hops,
                validation_hops,
                split=split,
                alarm_grid=config["alarm_grid"],
            )
            grids[(selector, statistic_name)] = grid
            for row in select_fit_operating_points(
                grid,
                budgets_per_event=config["alarm_grid"]["fit_nuisance_alarm_budgets_per_event"],
                fit_event_count=len(fit_events),
            ):
                selected_points[(selector, statistic_name, row["fit_nuisance_budget_per_event"])] = row
    for statistic_name in PRIVILEGED_STATISTICS:
        statistic, location = _score(statistic_name, data, all_nodes, models)
        key = ("privileged_all_node_current", statistic_name)
        grid = evaluate_alarm_grid(
            statistic,
            location,
            fit_events,
            validation_events,
            fit_hops,
            validation_hops,
            split=split,
            alarm_grid=config["alarm_grid"],
        )
        grids[key] = grid
        for row in select_fit_operating_points(
            grid,
            budgets_per_event=config["alarm_grid"]["fit_nuisance_alarm_budgets_per_event"],
            fit_event_count=len(fit_events),
        ):
            selected_points[(key[0], key[1], row["fit_nuisance_budget_per_event"])] = row

    comparisons = []
    for budget in config["alarm_grid"]["fit_nuisance_alarm_budgets_per_event"]:
        for statistic_name in LEGAL_STATISTICS:
            reference = selected_points[(SELECTORS[0], statistic_name, budget)]
            for candidate_selector in SELECTORS[1:]:
                candidate = selected_points[(candidate_selector, statistic_name, budget)]
                comparisons.append(
                    {
                        "axis": "selector_within_statistic",
                        "fit_nuisance_budget_per_event": budget,
                        "statistic": statistic_name,
                        "candidate": candidate_selector,
                        "reference": SELECTORS[0],
                        **compare_operating_points(candidate, reference),
                    }
                )
        for selector in SELECTORS:
            reference = selected_points[(selector, LEGAL_STATISTICS[0], budget)]
            for statistic_name in LEGAL_STATISTICS[1:]:
                candidate = selected_points[(selector, statistic_name, budget)]
                comparisons.append(
                    {
                        "axis": "statistic_within_selector",
                        "fit_nuisance_budget_per_event": budget,
                        "selector": selector,
                        "candidate": statistic_name,
                        "reference": LEGAL_STATISTICS[0],
                        **compare_operating_points(candidate, reference),
                    }
                )
        for privileged, legal in zip(PRIVILEGED_STATISTICS, LEGAL_STATISTICS[1:]):
            candidate = selected_points[("privileged_all_node_current", privileged, budget)]
            reference = selected_points[(SELECTORS[0], legal, budget)]
            comparisons.append(
                {
                    "axis": "privileged_information_ceiling",
                    "fit_nuisance_budget_per_event": budget,
                    "candidate": privileged,
                    "reference": f"{SELECTORS[0]}:{legal}",
                    **compare_operating_points(candidate, reference),
                }
            )

    minimum_gain = float(config["decision"]["diagnostic_minimum_delay_gain"])
    required_wins = int(config["decision"]["diagnostic_required_event_wins"])

    def signal(row: Mapping[str, Any]) -> bool:
        return bool(
            row["mean_censored_delay_gain"] >= minimum_gain
            and row["events_at_or_above_15_percent_gain"] >= required_wins
            and row["no_more_false_alarms"]
            and row["no_more_redundant_alarms"]
            and row["no_more_false_negatives"]
            and row["no_worse_censored_localization"]
        )

    dynamic_signal = any(
        signal(row)
        for row in comparisons
        if row["axis"] == "selector_within_statistic"
        and row["candidate"] == SELECTORS[2]
    )
    statistic_signal = any(
        signal(row) for row in comparisons if row["axis"] == "statistic_within_selector"
    )
    privileged_signal = any(
        signal(row) for row in comparisons if row["axis"] == "privileged_information_ceiling"
    )
    if dynamic_signal:
        decision = "REWORK_DYNAMIC_REPORTING_WITH_MATCHED_COMPUTE_AND_NETWORK"
    elif privileged_signal:
        decision = "FINITE_K4_INFORMATION_BOTTLENECK_DIAGNOSED"
    elif statistic_signal:
        decision = "STATISTIC_DECODER_MISMATCH_DIAGNOSED"
    else:
        decision = "NO_BOUNDED_PRESSURE_ONLY_SIGNAL_PIVOT_TO_FAULT_TASK"
    grid_output = []
    for (selector, statistic_name), rows in grids.items():
        grid_output.append(
            {
                "selector": selector,
                "statistic": statistic_name,
                "admission_eligible": selector != "privileged_all_node_current",
                "rows": rows,
            }
        )
    operating_output = []
    for (selector, statistic_name, budget), row in selected_points.items():
        operating_output.append(
            {
                "selector": selector,
                "statistic": statistic_name,
                "fit_nuisance_budget_per_event": budget,
                **row,
            }
        )
    fit_steps = int(split["fit_evaluation_stop_step"]) - int(split["fit_evaluation_start_step"])
    validation_steps = int(split["validation_evaluation_stop_step"]) - int(
        split["validation_evaluation_start_step"]
    )
    return {
        "schema": "autorole.battledim-continuous-mechanism-matrix-result.v1",
        "decision": decision,
        "root_cause_flags": {
            "dynamic_same_statistic_signal": dynamic_signal,
            "statistic_or_decoder_signal": statistic_signal,
            "privileged_all_node_information_signal": privileged_signal,
        },
        "event_roster": {
            "fit": [event.pipe_id for event in fit_events],
            "validation": [event.pipe_id for event in validation_events],
        },
        "selection_diagnostics": {
            name: {
                "fit": selection_diagnostics(
                    selected[int(split["fit_evaluation_start_step"]):int(split["fit_evaluation_stop_step"])]
                ),
                "validation": selection_diagnostics(
                    selected[int(split["validation_evaluation_start_step"]):int(split["validation_evaluation_stop_step"])]
                ),
            }
            for name, selected in selections.items()
        },
        "work_proxy": {
            f"{selector}:{statistic_name}": {
                "fit": _work(
                    selector,
                    statistic_name,
                    steps=fit_steps,
                    nodes=pressure.shape[1],
                    config=config,
                ),
                "validation": _work(
                    selector,
                    statistic_name,
                    steps=validation_steps,
                    nodes=pressure.shape[1],
                    config=config,
                ),
            }
            for selector in SELECTORS
            for statistic_name in LEGAL_STATISTICS
        },
        "fit_selected_operating_points": operating_output,
        "paired_comparisons": comparisons,
        "complete_grid": grid_output,
        "research_interpretation": {
            "pairwise_method_lineage": config["research_basis"]["pairwise_regression_mre_source"],
            "pairwise_implementation_difference": (
                "The matrix applies the published pairwise regression, MRE sign location and norm "
                "without manual per-leak sensor selection or truth-timed recalibration; alarms use "
                "one shared causal hysteresis grid so the detector factor is held fixed."
            ),
            "why_parallel": (
                "Selectors are compared within each statistic and statistics within each selector "
                "on identical streams, budgets and event matching."
            ),
            "why_not_deployment_evidence": config["decision"]["reason_no_deployment_promotion"],
        },
        "boundaries": config["boundaries"],
    }


__all__ = [
    "compare_operating_points",
    "evaluate_alarm_grid",
    "run_continuous_mechanism_matrix",
    "select_fit_operating_points",
]
