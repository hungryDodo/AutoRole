"""Paired persistent-selector by temporal-detector BattLeDIM matrix."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData, LeakEvent
from autorole.data.battledim_continuous_evaluation import incremental_leak_windows
from autorole.data.battledim_continuous_matrix import (
    _events,
    compare_operating_points,
    evaluate_alarm_grid,
    select_fit_operating_points,
)
from autorole.data.battledim_continuous_models import (
    fit_continuous_feature_models,
    score_correlated_hotelling,
)
from autorole.data.battledim_persistent_selector_detector_models import (
    CURRENT,
    DETECTOR_ROSTER,
    LAGGED,
    PERSISTENT,
    ROUND_ROBIN,
    SELECTOR_ROSTER,
    STATIC,
    build_selector_roster,
    fit_detector,
    selector_switch_work,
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
        raise ValueError("BattLeDIM matrix has no fit background")
    return mask


def _nuisance(summary: Mapping[str, Any]) -> int:
    return int(summary["false_positives"]) + int(summary["redundant_alarms"])


def select_fit_cell(
    rows: Sequence[Mapping[str, Any]],
    *,
    selector_order: Sequence[str],
    detector_order: Sequence[str],
    switch_work: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("BattLeDIM fit cell pool is empty")
    selector_rank = {name: index for index, name in enumerate(selector_order)}
    detector_rank = {name: index for index, name in enumerate(detector_order)}
    if len(selector_rank) != len(selector_order) or len(detector_rank) != len(detector_order):
        raise ValueError("BattLeDIM cell order is duplicated")
    for row in rows:
        if row["selector"] not in selector_rank or row["detector"] not in detector_rank:
            raise ValueError("BattLeDIM fit cell leaves its declared pool")
    choice = min(
        rows,
        key=lambda row: (
            not bool(row["fit_budget_met"]),
            float(row["fit"]["mean_censored_detection_delay_steps"]),
            int(row["fit"]["false_negatives"]),
            _nuisance(row["fit"]),
            int(switch_work[row["selector"]]["replaced_reporters"]),
            selector_rank[row["selector"]],
            detector_rank[row["detector"]],
            int(row["grid_index"]),
        ),
    )
    return dict(choice)


def _work_proxy(
    selector: str,
    detector: str,
    selected: np.ndarray,
    *,
    start: int,
    stop: int,
    nodes: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    accounting = config["work_accounting"]
    steps = stop - start
    local_dynamic = selector not in {STATIC, ROUND_ROBIN}
    switches = selector_switch_work(selected[start:stop])
    return {
        "admission_eligible": False,
        "reason": "all_nodes_sense_and_dynamic_selection_uses_analytic_global_order",
        "sensing_ops": nodes * steps,
        "local_score_compute_units": nodes * steps if local_dynamic else 0,
        "sink_detector_compute_units": int(
            accounting["detector_compute_units_per_step"][detector]
        )
        * steps,
        "reports": int(accounting["exact_reports_per_step"]) * steps,
        "payload_bytes": int(accounting["exact_reports_per_step"])
        * int(accounting["payload_bytes_per_report"])
        * steps,
        "assignment_payload_bytes_proxy": int(switches["replaced_reporters"])
        * int(accounting["assignment_payload_bytes_per_changed_reporter"]),
        "selection": switches,
    }


def _excursion_diagnostic(
    scores: np.ndarray,
    point: Mapping[str, Any],
    *,
    start: int,
    stop: int,
) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    above = np.flatnonzero(values[start:stop] >= float(point["threshold"])) + start
    gaps = np.diff(above)
    rearm = int(point["rearm_below_steps"])
    return {
        "threshold_exceedance_steps": int(len(above)),
        "clusters_separated_by_more_than_rearm_steps": (
            int(1 + np.sum(gaps > rearm)) if len(above) else 0
        ),
        "exceedance_gap_quantiles": (
            {
                "0.5": float(np.quantile(gaps, 0.5)),
                "0.9": float(np.quantile(gaps, 0.9)),
                "1.0": float(np.max(gaps)),
            }
            if len(gaps)
            else {"0.5": None, "0.9": None, "1.0": None}
        ),
    }


def _signal(comparison: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    return bool(
        comparison["mean_censored_delay_gain"] >= decision["minimum_mean_delay_gain"]
        and comparison["events_at_or_above_15_percent_gain"]
        >= decision["required_event_wins"]
        and comparison["no_more_false_alarms"]
        and comparison["no_more_redundant_alarms"]
        and comparison["no_more_false_negatives"]
        and comparison["no_worse_censored_localization"]
    )


def run_persistent_selector_detector_matrix(
    data: BattLeDIMData,
    matrix_config: Mapping[str, Any],
    root_cause_result: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if root_cause_result.get("decision") != "TEST_PERSISTENT_SELECTOR_WITH_FIXED_DETECTOR_CONTROL":
        raise ValueError("BattLeDIM root-cause decision changed")
    indicators = root_cause_result.get("root_cause_indicators", {})
    if not indicators.get("current_selection_reuse_inflation") or not indicators.get(
        "selector_transition_association"
    ):
        raise ValueError("BattLeDIM root-cause signal is absent")
    split = matrix_config["split"]
    features = matrix_config["features"]
    fit_events = _events(data, split["fit_event_ids"])
    validation_events = _events(data, split["validation_event_ids"])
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
    selectors = build_selector_roster(
        models.local_tail_scores,
        reports_per_step=int(config["selectors"]["reports_per_step"]),
        static_subset=config["selectors"]["persistent_initial_subset"],
    )
    if tuple(selectors) != SELECTOR_ROSTER:
        raise RuntimeError("BattLeDIM persistent selector roster changed")
    raw_statistics = {
        selector: score_correlated_hotelling(models, selected)
        for selector, selected in selectors.items()
    }
    fit_start = int(split["fit_evaluation_start_step"])
    fit_stop = int(split["fit_evaluation_stop_step"])
    validation_start = int(split["validation_evaluation_start_step"])
    validation_stop = int(split["validation_evaluation_stop_step"])
    horizon = int(split["response_horizon_steps"])
    fit_background = _background_mask(
        len(pressure), fit_events, start=fit_start, stop=fit_stop, horizon=horizon
    )
    partitions = ((fit_start, fit_stop), (validation_start, validation_stop))
    network_distances, node_lookup = _network_distances(data)
    fit_hops = _leak_hops(data, fit_events, network_distances, node_lookup)
    validation_hops = _leak_hops(data, validation_events, network_distances, node_lookup)

    grids: dict[tuple[str, str], list[dict[str, Any]]] = {}
    detector_fits: dict[tuple[str, str], Any] = {}
    transformed: dict[tuple[str, str], np.ndarray] = {}
    operating: dict[tuple[str, str, int], dict[str, Any]] = {}
    for selector, (raw_score, location) in raw_statistics.items():
        for detector in DETECTOR_ROSTER:
            fitted = fit_detector(detector, raw_score, fit_background)
            statistic = transform_detector_stream(
                raw_score, fitted, partitions=partitions
            )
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
            key = (selector, detector)
            grids[key] = grid
            detector_fits[key] = fitted
            transformed[key] = statistic
            for point in select_fit_operating_points(
                grid,
                budgets_per_event=config["alarm_grid"][
                    "fit_nuisance_alarm_budgets_per_event"
                ],
                fit_event_count=len(fit_events),
            ):
                operating[(selector, detector, point["fit_nuisance_budget_per_event"])] = point

    selector_work = {
        selector: selector_switch_work(selected[fit_start:fit_stop])
        for selector, selected in selectors.items()
    }
    primary_budget = int(config["selection"]["primary_fit_nuisance_budget_per_event"])

    def cells(names: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {
                "selector": selector,
                "detector": detector,
                **operating[(selector, detector, primary_budget)],
            }
            for selector in names
            for detector in DETECTOR_ROSTER
        ]

    reference = select_fit_cell(
        cells((STATIC, ROUND_ROBIN)),
        selector_order=(STATIC, ROUND_ROBIN),
        detector_order=DETECTOR_ROSTER,
        switch_work=selector_work,
    )
    candidate = select_fit_cell(
        cells(PERSISTENT),
        selector_order=PERSISTENT,
        detector_order=DETECTOR_ROSTER,
        switch_work=selector_work,
    )
    current = select_fit_cell(
        cells((CURRENT,)),
        selector_order=(CURRENT,),
        detector_order=DETECTOR_ROSTER,
        switch_work=selector_work,
    )
    lagged = select_fit_cell(
        cells((LAGGED,)),
        selector_order=(LAGGED,),
        detector_order=DETECTOR_ROSTER,
        switch_work=selector_work,
    )
    comparison = {
        "candidate_vs_fit_selected_whole_control": {
            "candidate": f"{candidate['selector']}:{candidate['detector']}",
            "reference": f"{reference['selector']}:{reference['detector']}",
            **compare_operating_points(candidate, reference),
        },
        "current_dynamic_vs_fit_selected_whole_control": {
            "candidate": f"{current['selector']}:{current['detector']}",
            "reference": f"{reference['selector']}:{reference['detector']}",
            **compare_operating_points(current, reference),
        },
        "lagged_dynamic_vs_fit_selected_whole_control": {
            "candidate": f"{lagged['selector']}:{lagged['detector']}",
            "reference": f"{reference['selector']}:{reference['detector']}",
            **compare_operating_points(lagged, reference),
        },
    }
    primary = comparison["candidate_vs_fit_selected_whole_control"]
    candidate_switch = selector_switch_work(
        selectors[candidate["selector"]][validation_start:validation_stop]
    )
    current_switch = selector_switch_work(
        selectors[CURRENT][validation_start:validation_stop]
    )
    switch_bounded = bool(
        candidate_switch["selection_change_rate"] < current_switch["selection_change_rate"]
    )
    strict = _signal(primary, config["decision"]) and switch_bounded
    delay_only = bool(
        primary["mean_censored_delay_gain"] >= config["decision"]["minimum_mean_delay_gain"]
        and primary["events_at_or_above_15_percent_gain"]
        >= config["decision"]["required_event_wins"]
    )
    if strict:
        decision = config["decision"]["if_pass"]
    elif delay_only:
        decision = config["decision"]["if_delay_only"]
    else:
        decision = config["decision"]["otherwise"]

    selected_cells = {
        "reference": reference,
        "persistent_candidate": candidate,
        "current_dynamic_diagnostic": current,
        "lagged_dynamic_diagnostic": lagged,
    }
    excursion = {}
    for label, row in selected_cells.items():
        key = (row["selector"], row["detector"])
        excursion[label] = {
            "fit": _excursion_diagnostic(
                transformed[key], row, start=fit_start, stop=fit_stop
            ),
            "validation": _excursion_diagnostic(
                transformed[key], row, start=validation_start, stop=validation_stop
            ),
        }
    fit_steps = fit_stop - fit_start
    validation_steps = validation_stop - validation_start
    work = {
        f"{selector}:{detector}": {
            "fit": _work_proxy(
                selector,
                detector,
                selected,
                start=fit_start,
                stop=fit_stop,
                nodes=pressure.shape[1],
                config=config,
            ),
            "validation": _work_proxy(
                selector,
                detector,
                selected,
                start=validation_start,
                stop=validation_stop,
                nodes=pressure.shape[1],
                config=config,
            ),
        }
        for selector, selected in selectors.items()
        for detector in DETECTOR_ROSTER
    }
    return {
        "schema": "autorole.battledim-persistent-selector-detector-matrix-result.v1",
        "decision": decision,
        "gate": {
            "strict_task_signal": strict,
            "delay_signal_only": delay_only,
            "candidate_switch_rate_below_current_dynamic": switch_bounded,
            "comparison": primary,
        },
        "fit_selected_cells": selected_cells,
        "paired_comparisons": comparison,
        "selector_diagnostics": {
            selector: {
                "fit": selector_switch_work(selected[fit_start:fit_stop]),
                "validation": selector_switch_work(selected[validation_start:validation_stop]),
            }
            for selector, selected in selectors.items()
        },
        "detector_fits": {
            f"{selector}:{detector}": {
                "name": fitted.name,
                "center": fitted.center,
                "scale": fitted.scale,
            }
            for (selector, detector), fitted in detector_fits.items()
        },
        "excursion_diagnostics": excursion,
        "work_proxy": work,
        "denominators": {
            "selectors": len(selectors),
            "detectors": len(DETECTOR_ROSTER),
            "selector_detector_cells": len(grids),
            "grid_rows_per_cell": len(next(iter(grids.values()))),
            "complete_grid_rows": sum(len(rows) for rows in grids.values()),
            "fit_steps": fit_steps,
            "validation_steps": validation_steps,
            "fit_events": len(fit_events),
            "validation_events": len(validation_events),
        },
        "fit_selected_operating_points": [
            {
                "selector": selector,
                "detector": detector,
                "fit_nuisance_budget_per_event": budget,
                **point,
            }
            for (selector, detector, budget), point in operating.items()
        ],
        "complete_grid": [
            {"selector": selector, "detector": detector, "rows": rows}
            for (selector, detector), rows in grids.items()
        ],
        "research_interpretation": {
            "why_parallel": "all seven selectors are crossed with all three detectors",
            "why_not_deployment_evidence": "all nodes sense and analytic global ordering has no matched radio implementation",
            "why_temporal_detectors": "fit exceedances were clustered while validation exceedances were sparse enough to rearm repeatedly",
            "candidate_definition": "only minimum-dwell selectors can satisfy the persistent-state gate",
        },
        "boundaries": config["boundaries"],
    }


__all__ = ["run_persistent_selector_detector_matrix", "select_fit_cell"]
