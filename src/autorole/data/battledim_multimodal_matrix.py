"""Paired modality-by-timescale-by-detector BattLeDIM diagnostic."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMAuxiliaryData, BattLeDIMData, LeakEvent
from autorole.data.battledim_continuous_evaluation import (
    emit_hysteretic_alarms,
    evaluate_incremental_alarm_stream,
    incremental_leak_windows,
)
from autorole.data.battledim_continuous_matrix import (
    _events,
    compare_operating_points,
    evaluate_alarm_grid,
    select_fit_operating_points,
)
from autorole.data.battledim_multimodal_config import CHANGE_LAGS, VIEW_ROSTER
from autorole.data.battledim_multimodal_models import build_whitened_feature_trace
from autorole.data.battledim_persistent_selector_detector_models import (
    DETECTOR_ROSTER,
    fit_detector,
    transform_detector_stream,
)
from autorole.data.battledim_reporting_opportunity import _leak_hops, _network_distances


def _background_mask(
    length: int,
    events: Iterable[LeakEvent],
    *,
    start: int,
    stop: int,
    horizon: int,
) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    mask[start:stop] = True
    for window in incremental_leak_windows(
        events,
        evaluation_start_step=start,
        evaluation_stop_step=stop,
        response_horizon_steps=horizon,
    ):
        mask[window.start_step : window.stop_step_exclusive] = False
    if not np.any(mask):
        raise ValueError("BattLeDIM multimodal detector fit lacks background")
    return mask


def _compact(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key != "alarm_rows"}


def _nuisance(summary: Mapping[str, Any]) -> int:
    return int(summary["false_positives"]) + int(summary["redundant_alarms"])


def _evaluate_fixed_point(
    statistic: np.ndarray,
    location: np.ndarray,
    events: Sequence[LeakEvent],
    hops: np.ndarray,
    point: Mapping[str, Any],
    *,
    start: int,
    stop: int,
    horizon: int,
) -> dict[str, Any]:
    alarms = emit_hysteretic_alarms(
        statistic,
        location,
        start_step=start,
        stop_step=stop,
        threshold=float(point["threshold"]),
        persistence_steps=int(point["persistence_steps"]),
        rearm_below_steps=int(point["rearm_below_steps"]),
    )
    return _compact(
        evaluate_incremental_alarm_stream(
            alarms,
            events,
            hops,
            evaluation_start_step=start,
            evaluation_stop_step=stop,
            response_horizon_steps=horizon,
        )
    )


def select_tune_cell(
    rows: Sequence[Mapping[str, Any]],
    *,
    view_order: Sequence[str],
    lag_order: Sequence[int],
    detector_order: Sequence[str],
    nuisance_budget_total: int,
) -> dict[str, Any]:
    if not rows or nuisance_budget_total < 0:
        raise ValueError("BattLeDIM multimodal tune-cell pool is invalid")
    view_rank = {name: index for index, name in enumerate(view_order)}
    lag_rank = {value: index for index, value in enumerate(lag_order)}
    detector_rank = {name: index for index, name in enumerate(detector_order)}
    if (
        len(view_rank) != len(view_order)
        or len(lag_rank) != len(lag_order)
        or len(detector_rank) != len(detector_order)
    ):
        raise ValueError("BattLeDIM multimodal selection order is duplicated")
    for row in rows:
        if (
            row["view"] not in view_rank
            or int(row["lag_steps"]) not in lag_rank
            or row["detector"] not in detector_rank
        ):
            raise ValueError("BattLeDIM multimodal cell leaves its declared pool")

    def key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        tune = row["tune"]
        tune_budget_met = _nuisance(tune) <= nuisance_budget_total
        return (
            not bool(row["detector_fit_budget_met"]),
            not tune_budget_met,
            float(tune["mean_censored_detection_delay_steps"]),
            int(tune["false_negatives"]),
            _nuisance(tune),
            float(tune["mean_censored_localization_hops"]),
            view_rank[row["view"]],
            lag_rank[int(row["lag_steps"])],
            detector_rank[row["detector"]],
            int(row["grid_index"]),
        )

    selected = dict(min(rows, key=key))
    selected["tune_budget_met"] = _nuisance(selected["tune"]) <= nuisance_budget_total
    return selected


def _strict_signal(comparison: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    return bool(
        comparison["mean_censored_delay_gain"] >= decision["minimum_mean_delay_gain"]
        and comparison["events_at_or_above_15_percent_gain"] >= decision["required_event_wins"]
        and comparison["no_more_false_alarms"]
        and comparison["no_more_redundant_alarms"]
        and comparison["no_more_false_negatives"]
        and comparison["no_worse_censored_localization"]
    )


def _aggregate_guard(comparison: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    return bool(
        comparison["mean_censored_delay_gain"] >= decision["minimum_mean_delay_gain"]
        and comparison["no_more_false_alarms"]
        and comparison["no_more_redundant_alarms"]
        and comparison["no_more_false_negatives"]
        and comparison["no_worse_censored_localization"]
    )


def run_multimodal_data_sufficiency_matrix(
    data: BattLeDIMData,
    auxiliary: BattLeDIMAuxiliaryData,
    parent_result: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if parent_result.get("decision") != "QUANTIFY_NATIVE_FAULT_RECOVERY_AND_ADJACENT_CONTROLLED_SENSING":
        raise ValueError("BattLeDIM multimodal parent decision changed")
    if not np.array_equal(
        data.sensors.timestamps.astype("datetime64[s]"), auxiliary.timestamps
    ):
        raise ValueError("BattLeDIM multimodal SCADA timestamps differ")
    split = config["split"]
    detector_fit_events = _events(data, split["detector_fit_event_ids"])
    tune_events = _events(data, split["tune_event_ids"])
    validation_events = _events(data, split["consumed_validation_event_ids"])
    fit_start = int(split["detector_fit_start_step"])
    fit_stop = int(split["detector_fit_stop_step"])
    tune_start = int(split["tune_start_step"])
    tune_stop = int(split["tune_stop_step"])
    validation_start = int(split["consumed_validation_start_step"])
    validation_stop = int(split["consumed_validation_stop_step"])
    horizon = int(split["response_horizon_steps"])
    if not fit_start < fit_stop == tune_start < tune_stop == validation_start < validation_stop:
        raise ValueError("BattLeDIM multimodal partitions are not contiguous")
    pressure = np.asarray(data.sensors.x[:, :, 0], dtype=np.float64)
    fit_background = _background_mask(
        len(pressure),
        detector_fit_events,
        start=fit_start,
        stop=fit_stop,
        horizon=horizon,
    )
    partitions = (
        (fit_start, fit_stop),
        (tune_start, tune_stop),
        (validation_start, validation_stop),
    )
    network_distances, node_lookup = _network_distances(data)
    fit_hops = _leak_hops(data, detector_fit_events, network_distances, node_lookup)
    tune_hops = _leak_hops(data, tune_events, network_distances, node_lookup)
    validation_hops = _leak_hops(data, validation_events, network_distances, node_lookup)
    tune_split = {
        "fit_evaluation_start_step": fit_start,
        "fit_evaluation_stop_step": fit_stop,
        "validation_evaluation_start_step": tune_start,
        "validation_evaluation_stop_step": tune_stop,
        "response_horizon_steps": horizon,
    }
    grid_config = {
        "threshold_background_quantiles": config["alarm_grid"]["threshold_background_quantiles"],
        "persistence_steps": config["alarm_grid"]["persistence_steps"],
        "rearm_below_steps": config["alarm_grid"]["rearm_below_steps"],
    }
    budgets = config["alarm_grid"]["detector_fit_nuisance_budgets_per_event"]
    feature_traces: dict[tuple[str, int], Any] = {}
    grids: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    detector_fits: dict[tuple[str, int, str], Any] = {}
    transformed: dict[tuple[str, int, str], np.ndarray] = {}
    operating: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for view in VIEW_ROSTER:
        for lag in CHANGE_LAGS:
            trace = build_whitened_feature_trace(
                pressure,
                auxiliary,
                view=view,
                lag_steps=lag,
                clean_fit_stop=int(split["clean_feature_fit_stop_step"]),
                minimum_scale=float(config["features"]["minimum_scale"]),
                covariance_shrinkage=float(config["features"]["covariance_shrinkage"]),
            )
            feature_traces[(view, lag)] = trace
            for detector in DETECTOR_ROSTER:
                fitted = fit_detector(detector, trace.score, fit_background)
                statistic = transform_detector_stream(
                    trace.score, fitted, partitions=partitions
                )
                key = (view, lag, detector)
                grid = evaluate_alarm_grid(
                    statistic,
                    trace.pressure_location,
                    detector_fit_events,
                    tune_events,
                    fit_hops,
                    tune_hops,
                    split=tune_split,
                    alarm_grid=grid_config,
                )
                grids[key] = grid
                detector_fits[key] = fitted
                transformed[key] = statistic
                for point in select_fit_operating_points(
                    grid,
                    budgets_per_event=budgets,
                    fit_event_count=len(detector_fit_events),
                ):
                    validation = _evaluate_fixed_point(
                        statistic,
                        trace.pressure_location,
                        validation_events,
                        validation_hops,
                        point,
                        start=validation_start,
                        stop=validation_stop,
                        horizon=horizon,
                    )
                    operating[(view, lag, detector, point["fit_nuisance_budget_per_event"])] = {
                        "view": view,
                        "lag_steps": lag,
                        "detector": detector,
                        "fit_nuisance_budget_per_event": point["fit_nuisance_budget_per_event"],
                        "fit_nuisance_budget_total": point["fit_nuisance_budget_total"],
                        "detector_fit_budget_met": point["fit_budget_met"],
                        "grid_index": point["grid_index"],
                        "threshold_background_quantile": point["threshold_background_quantile"],
                        "threshold": point["threshold"],
                        "persistence_steps": point["persistence_steps"],
                        "rearm_below_steps": point["rearm_below_steps"],
                        "detector_fit": point["fit"],
                        "tune": point["validation"],
                        "validation": validation,
                    }

    primary_budget = int(config["selection"]["primary_nuisance_budget_per_event"])
    primary_rows = [
        row for key, row in operating.items() if key[-1] == primary_budget
    ]
    tune_budget_total = primary_budget * len(tune_events)
    reference = select_tune_cell(
        [row for row in primary_rows if row["view"] == "pressure_only"],
        view_order=("pressure_only",),
        lag_order=CHANGE_LAGS,
        detector_order=DETECTOR_ROSTER,
        nuisance_budget_total=tune_budget_total,
    )
    candidate = select_tune_cell(
        [row for row in primary_rows if row["view"] != "pressure_only"],
        view_order=VIEW_ROSTER[1:],
        lag_order=CHANGE_LAGS,
        detector_order=DETECTOR_ROSTER,
        nuisance_budget_total=tune_budget_total,
    )
    comparison = compare_operating_points(candidate, reference)
    validation_best = min(
        [row for row in primary_rows if row["view"] != "pressure_only"],
        key=lambda row: (
            row["validation"]["mean_censored_detection_delay_steps"],
            row["validation"]["false_negatives"],
            _nuisance(row["validation"]),
            row["validation"]["mean_censored_localization_hops"],
        ),
    )
    validation_best_comparison = compare_operating_points(validation_best, reference)
    strict = _strict_signal(comparison, config["decision"])
    nontransfer = not strict and _aggregate_guard(
        validation_best_comparison, config["decision"]
    )
    if strict:
        decision = config["decision"]["if_pass"]
    elif nontransfer:
        decision = config["decision"]["if_nontransfer_signal"]
    else:
        decision = config["decision"]["otherwise"]
    paired_modality = []
    by_key = {(row["view"], row["lag_steps"], row["detector"]): row for row in primary_rows}
    for view in VIEW_ROSTER[1:]:
        for lag in CHANGE_LAGS:
            for detector in DETECTOR_ROSTER:
                paired_modality.append(
                    {
                        "candidate": f"{view}:lag{lag}:{detector}",
                        "reference": f"pressure_only:lag{lag}:{detector}",
                        **compare_operating_points(
                            by_key[(view, lag, detector)],
                            by_key[("pressure_only", lag, detector)],
                        ),
                    }
                )
    return {
        "schema": "autorole.battledim-multimodal-data-sufficiency-result.v1",
        "decision": decision,
        "gate": {
            "strict_tune_selected_signal": strict,
            "post_validation_aggregate_signal_only": nontransfer,
            "comparison": comparison,
        },
        "tune_selected_reference": reference,
        "tune_selected_candidate": candidate,
        "post_validation_best_diagnostic": {
            "selectable": False,
            "row": validation_best,
            "comparison": validation_best_comparison,
        },
        "paired_modality_comparisons": paired_modality,
        "feature_diagnostics": {
            f"{view}:lag{lag}": trace.diagnostics
            for (view, lag), trace in feature_traces.items()
        },
        "detector_fits": {
            f"{view}:lag{lag}:{detector}": {
                "name": fitted.name,
                "center": fitted.center,
                "scale": fitted.scale,
            }
            for (view, lag, detector), fitted in detector_fits.items()
        },
        "operating_points": list(operating.values()),
        "complete_grid": [
            {
                "view": view,
                "lag_steps": lag,
                "detector": detector,
                "rows": [
                    {"detector_fit": row["fit"], "tune": row["validation"], **{
                        key: value for key, value in row.items() if key not in {"fit", "validation"}
                    }}
                    for row in rows
                ],
            }
            for (view, lag, detector), rows in grids.items()
        ],
        "denominators": {
            "views": len(VIEW_ROSTER),
            "lags": len(CHANGE_LAGS),
            "detectors": len(DETECTOR_ROSTER),
            "cells": len(grids),
            "grid_rows_per_cell": len(next(iter(grids.values()))),
            "complete_grid_rows": sum(len(rows) for rows in grids.values()),
            "operating_points": len(operating),
            "detector_fit_events": len(detector_fit_events),
            "tune_events": len(tune_events),
            "validation_events": len(validation_events),
        },
        "research_interpretation": {
            "why_parallel": "all modality views, change lags and detectors share one split and evaluator",
            "why_diagnostic_only": "auxiliary centralized SCADA and all pressure nodes are unaccounted",
            "why_three_part": "detector settings use fit, whole cells use tune, consumed validation only evaluates",
        },
        "boundaries": config["boundaries"],
    }


__all__ = ["run_multimodal_data_sufficiency_matrix", "select_tune_cell"]
