"""Paired obvious-reporter-dropout opportunity matrix for BattLeDIM."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData
from autorole.data.battledim_continuous_matrix import (
    _events,
    evaluate_alarm_grid,
    select_fit_operating_points,
)
from autorole.data.battledim_continuous_models import (
    fit_continuous_feature_models,
    score_correlated_hotelling,
    selection_diagnostics,
)
from autorole.data.battledim_ordered_graph import exact_top_k_mask
from autorole.data.battledim_reporter_dropout_config import (
    LEGAL_ARMS,
    PRIVILEGED_ARMS,
    UNACCOUNTED_ARMS,
)
from autorole.data.battledim_reporting_opportunity import _leak_hops, _network_distances


def fixed_indices(steps: int, subset: Sequence[int]) -> np.ndarray:
    chosen = np.asarray(tuple(sorted(int(value) for value in subset)), dtype=np.int16)
    if steps < 1 or chosen.size < 1 or len(set(chosen.tolist())) != len(chosen):
        raise ValueError("BattLeDIM fixed reporter subset is invalid")
    return np.tile(chosen, (steps, 1))


def round_robin_skip_indices(
    steps: int, nodes: int, reports_per_step: int, failed: int
) -> np.ndarray:
    if not 0 <= failed < nodes or not 0 < reports_per_step < nodes:
        raise ValueError("BattLeDIM round-robin dropout inputs are invalid")
    result = np.empty((steps, reports_per_step), dtype=np.int16)
    for step in range(steps):
        selected: list[int] = []
        offset = 0
        while len(selected) < reports_per_step:
            node = (step * reports_per_step + offset) % nodes
            offset += 1
            if node != failed:
                selected.append(node)
        result[step] = selected
    return result


def current_tail_skip_indices(
    scores: np.ndarray, reports_per_step: int, failed: int
) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64).copy()
    if values.ndim != 2 or not 0 <= failed < values.shape[1]:
        raise ValueError("BattLeDIM current-tail dropout inputs are invalid")
    values[:, failed] = -np.inf
    mask = exact_top_k_mask(values, reports_per_step)
    result = np.empty((len(values), reports_per_step), dtype=np.int16)
    for step in range(len(values)):
        result[step] = np.flatnonzero(mask[step])
    return result


def _nuisance(summary: Mapping[str, Any]) -> int:
    return int(summary["false_positives"]) + int(summary["redundant_alarms"])


def _event_delays(point: Mapping[str, Any], split: str) -> np.ndarray:
    return np.asarray(
        [row["detection_delay_steps"] for row in point[split]["event_rows"]],
        dtype=np.float64,
    )


def _point_key(point: Mapping[str, Any], split: str) -> tuple[Any, ...]:
    summary = point[split]
    return (
        float(summary["mean_censored_detection_delay_steps"]),
        int(summary["false_negatives"]),
        _nuisance(summary),
        float(summary["mean_censored_localization_hops"]),
        int(point["grid_index"]),
    )


def select_fit_spares(
    points: Mapping[int, Mapping[str, Any]], *, nuisance_cap: int
) -> dict[str, int]:
    """Select two legal spares using fit rows only."""

    if not points:
        raise ValueError("BattLeDIM spare pool is empty")
    feasible = [
        node for node, point in points.items() if _nuisance(point["fit"]) <= nuisance_cap
    ]
    pool = feasible or list(points)
    task = min(pool, key=lambda node: (_point_key(points[node], "fit"), node))

    def stability(node: int) -> tuple[Any, ...]:
        delays = _event_delays(points[node], "fit")
        if delays.size != 8:
            raise ValueError("BattLeDIM fit event denominator changed")
        first, second = float(np.mean(delays[:4])), float(np.mean(delays[4:]))
        return (
            max(first, second),
            abs(first - second),
            _point_key(points[node], "fit"),
            node,
        )

    return {"fit_task_spare": task, "fit_split_stable_spare": min(pool, key=stability)}


def _strict_nondegrade(
    candidate: Mapping[str, Any], reference: Mapping[str, Any]
) -> bool:
    return bool(
        candidate["false_positives"] <= reference["false_positives"]
        and candidate["redundant_alarms"] <= reference["redundant_alarms"]
        and candidate["false_negatives"] <= reference["false_negatives"]
        and candidate["mean_censored_localization_hops"]
        <= reference["mean_censored_localization_hops"]
    )


def select_validation_diagnostics(
    points: Mapping[int, Mapping[str, Any]], reference: Mapping[str, Any]
) -> dict[str, int | None]:
    task = min(points, key=lambda node: (_point_key(points[node], "validation"), node))
    strict = [
        node
        for node, point in points.items()
        if _strict_nondegrade(point["validation"], reference["validation"])
    ]
    return {
        "validation_task_spare": task,
        "validation_strict_spare": (
            min(strict, key=lambda node: (_point_key(points[node], "validation"), node))
            if strict
            else None
        ),
    }


def _evaluate_selected(
    selected: np.ndarray,
    *,
    data: BattLeDIMData,
    models: Any,
    fit_events: Sequence[Any],
    validation_events: Sequence[Any],
    fit_hops: np.ndarray,
    validation_hops: np.ndarray,
    parent: Mapping[str, Any],
    budget: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    statistic, location = score_correlated_hotelling(models, selected)
    grid = evaluate_alarm_grid(
        statistic,
        location,
        fit_events,
        validation_events,
        fit_hops,
        validation_hops,
        split=parent["split"],
        alarm_grid=parent["alarm_grid"],
    )
    point = select_fit_operating_points(
        grid, budgets_per_event=[budget], fit_event_count=len(fit_events)
    )[0]
    return grid, point


def _compact_arm(
    name: str,
    point: Mapping[str, Any],
    selected: np.ndarray,
    *,
    backup_node: int | None,
    data: BattLeDIMData,
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    delays = _event_delays(point, "validation")
    reference_delays = _event_delays(reference, "validation")
    gain = 1.0 - float(np.mean(delays)) / float(np.mean(reference_delays))
    return {
        "arm": name,
        "backup_node": backup_node,
        "backup_sensor_id": None if backup_node is None else data.sensors.node_ids[backup_node],
        "reports_per_step": int(selected.shape[1]),
        "fit": point["fit"],
        "validation": point["validation"],
        "selected_operating_point": {
            key: point[key]
            for key in (
                "grid_index",
                "threshold_background_quantile",
                "threshold",
                "persistence_steps",
                "rearm_below_steps",
                "fit_budget_met",
            )
        },
        "selection_diagnostics": selection_diagnostics(selected),
        "delay_gain_vs_no_replacement_k3": float(gain),
        "events_at_or_above_15_percent_gain": int(
            np.sum(delays <= 0.85 * reference_delays)
        ),
        "strict_nondegrade_vs_no_replacement_k3": _strict_nondegrade(
            point["validation"], reference["validation"]
        ),
    }


def aggregate_arm_rows(
    case_rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for case in case_rows:
        for arm in case["arms"]:
            by_arm.setdefault(arm["arm"], []).append(arm)
    if "no_replacement_k3" not in by_arm:
        raise ValueError("BattLeDIM dropout reference is absent")
    reference = by_arm["no_replacement_k3"]
    reference_delays = np.concatenate(
        [_event_delays(row, "validation") for row in reference]
    )
    reference_summary = {
        key: sum(int(row["validation"][key]) for row in reference)
        for key in ("false_positives", "redundant_alarms", "false_negatives")
    }
    reference_loc = float(
        np.mean([row["validation"]["mean_censored_localization_hops"] for row in reference])
    )
    gate = config["decision"]
    result = []
    for name, rows in by_arm.items():
        if len(rows) != len(reference):
            raise ValueError("BattLeDIM dropout arm denominator changed")
        delays = np.concatenate([_event_delays(row, "validation") for row in rows])
        gain = 1.0 - float(np.mean(delays)) / float(np.mean(reference_delays))
        fault_gains = [float(row["delay_gain_vs_no_replacement_k3"]) for row in rows]
        summary = {
            key: sum(int(row["validation"][key]) for row in rows)
            for key in ("false_positives", "redundant_alarms", "false_negatives")
        }
        location = float(
            np.mean([row["validation"]["mean_censored_localization_hops"] for row in rows])
        )
        checks = {
            "aggregate_delay_gain": gain >= gate["minimum_aggregate_delay_gain"],
            "fault_case_wins": sum(value >= 0.15 for value in fault_gains)
            >= gate["minimum_fault_cases_at_15_percent_gain"],
            "event_case_wins": int(np.sum(delays <= 0.85 * reference_delays))
            >= gate["minimum_event_cases_at_15_percent_gain"],
            "false_positives": summary["false_positives"] <= reference_summary["false_positives"],
            "redundant_alarms": summary["redundant_alarms"]
            <= reference_summary["redundant_alarms"],
            "false_negatives": summary["false_negatives"] <= reference_summary["false_negatives"],
            "localization": location <= reference_loc,
            "full_denominator": len(delays) == 24,
        }
        result.append(
            {
                "arm": name,
                "fault_cases": len(rows),
                "event_cases": len(delays),
                "mean_censored_detection_delay_steps": float(np.mean(delays)),
                "aggregate_delay_gain_vs_no_replacement_k3": float(gain),
                "fault_case_delay_gains": fault_gains,
                "fault_cases_at_or_above_15_percent_gain": int(
                    sum(value >= 0.15 for value in fault_gains)
                ),
                "event_cases_at_or_above_15_percent_gain": int(
                    np.sum(delays <= 0.85 * reference_delays)
                ),
                **summary,
                "mean_censored_localization_hops": location,
                "checks": checks,
                "passes": bool(all(checks.values())),
            }
        )
    return result


def _rank_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    def ranks(values: Sequence[float]) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        return np.argsort(np.argsort(array, kind="stable"), kind="stable").astype(float)

    return float(np.corrcoef(ranks(left), ranks(right))[0, 1])


def run_reporter_dropout_opportunity(
    data: BattLeDIMData,
    parent: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    split, features = parent["split"], parent["features"]
    fit_events = _events(data, split["fit_event_ids"])
    validation_events = _events(data, split["validation_event_ids"])
    distances, lookup = _network_distances(data)
    fit_hops = _leak_hops(data, fit_events, distances, lookup)
    validation_hops = _leak_hops(data, validation_events, distances, lookup)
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
    static = tuple(int(value) for value in config["fault"]["affected_reporter_indices"])
    if static != tuple(parent["selectors"]["fit_detection_static_subset"]):
        raise ValueError("BattLeDIM dropout parent static subset changed")
    if tuple(data.sensors.node_ids[index] for index in static) != tuple(
        config["fault"]["affected_reporter_ids"]
    ):
        raise ValueError("BattLeDIM dropout reporter identities changed")
    budget = int(config["matrix"]["nuisance_budget_per_fit_event"])
    common = {
        "data": data,
        "models": models,
        "fit_events": fit_events,
        "validation_events": validation_events,
        "fit_hops": fit_hops,
        "validation_hops": validation_hops,
        "parent": parent,
        "budget": budget,
    }
    complete_grid = []
    case_rows = []
    root_cause = []
    for failed in static:
        remaining = tuple(node for node in static if node != failed)
        base_selected = fixed_indices(len(pressure), remaining)
        base_grid, base_point = _evaluate_selected(base_selected, **common)
        complete_grid.append(
            {"failed_reporter": failed, "kind": "no_replacement", "subset": list(remaining), "rows": base_grid}
        )
        candidates = [node for node in range(pressure.shape[1]) if node not in static]
        candidate_points: dict[int, dict[str, Any]] = {}
        candidate_selected: dict[int, np.ndarray] = {}
        for backup in candidates:
            selected = fixed_indices(len(pressure), (*remaining, backup))
            grid, point = _evaluate_selected(selected, **common)
            candidate_selected[backup] = selected
            candidate_points[backup] = point
            complete_grid.append(
                {
                    "failed_reporter": failed,
                    "kind": "fixed_spare_candidate",
                    "backup_node": backup,
                    "subset": sorted((*remaining, backup)),
                    "rows": grid,
                }
            )
        nuisance_cap = budget * len(fit_events)
        choices = select_fit_spares(candidate_points, nuisance_cap=nuisance_cap)
        choices["hydraulic_nearest_spare"] = min(
            candidates, key=lambda node: (data.sensor_hop_distances[failed, node], node)
        )
        choices["clean_correlation_spare"] = max(
            candidates,
            key=lambda node: (abs(models.seasonal_correlation[failed, node]), -node),
        )
        choices.update(select_validation_diagnostics(candidate_points, base_point))
        arms = [
            _compact_arm(
                "no_replacement_k3",
                base_point,
                base_selected,
                backup_node=None,
                data=data,
                reference=base_point,
            )
        ]
        for name in (
            "hydraulic_nearest_spare",
            "clean_correlation_spare",
            "fit_task_spare",
            "fit_split_stable_spare",
            "validation_task_spare",
            "validation_strict_spare",
        ):
            backup = choices[name]
            if backup is None:
                continue
            arms.append(
                _compact_arm(
                    name,
                    candidate_points[backup],
                    candidate_selected[backup],
                    backup_node=backup,
                    data=data,
                    reference=base_point,
                )
            )
        for name, selected in (
            (
                "deterministic_round_robin_skip",
                round_robin_skip_indices(len(pressure), pressure.shape[1], 4, failed),
            ),
            (
                "causal_current_tail_skip",
                current_tail_skip_indices(models.local_tail_scores, 4, failed),
            ),
        ):
            grid, point = _evaluate_selected(selected, **common)
            complete_grid.append(
                {"failed_reporter": failed, "kind": name, "subset": None, "rows": grid}
            )
            arms.append(
                _compact_arm(
                    name,
                    point,
                    selected,
                    backup_node=None,
                    data=data,
                    reference=base_point,
                )
            )
        fit_delay = [point["fit"]["mean_censored_detection_delay_steps"] for point in candidate_points.values()]
        validation_delay = [
            point["validation"]["mean_censored_detection_delay_steps"]
            for point in candidate_points.values()
        ]
        fit_order = np.argsort(fit_delay, kind="stable")[:5]
        validation_order = np.argsort(validation_delay, kind="stable")[:5]
        eventwise = np.min(
            np.stack([_event_delays(point, "validation") for point in candidate_points.values()]),
            axis=0,
        )
        root_cause.append(
            {
                "failed_reporter": failed,
                "failed_sensor_id": data.sensors.node_ids[failed],
                "fit_validation_backup_rank_correlation": _rank_correlation(
                    fit_delay, validation_delay
                ),
                "fit_validation_top5_overlap": len(set(fit_order) & set(validation_order)),
                "validation_delay_range": [float(np.min(validation_delay)), float(np.max(validation_delay))],
                "eventwise_post_outcome_delay_only_oracle": eventwise.astype(int).tolist(),
                "eventwise_post_outcome_delay_only_oracle_mean": float(np.mean(eventwise)),
                "eventwise_oracle_has_no_coherent_false_alarm_stream": True,
            }
        )
        case_rows.append(
            {
                "failed_reporter": failed,
                "failed_sensor_id": data.sensors.node_ids[failed],
                "remaining_static_reporters": list(remaining),
                "choices": choices,
                "arms": sorted(arms, key=lambda row: config["matrix"]["arms"].index(row["arm"])),
            }
        )
    aggregate = aggregate_arm_rows(case_rows, config)
    by_name = {row["arm"]: row for row in aggregate}
    legal_pass = any(by_name[name]["passes"] for name in LEGAL_ARMS)
    privileged_pass = any(by_name[name]["passes"] for name in PRIVILEGED_ARMS)
    if legal_pass:
        decision = config["decision"]["if_legal_passes"]
    elif privileged_pass:
        decision = config["decision"]["if_only_privileged_passes"]
    else:
        decision = config["decision"]["otherwise"]
    return {
        "schema": "autorole.battledim-reporter-dropout-opportunity-result.v1",
        "decision": decision,
        "event_roster": {
            "fit": [event.pipe_id for event in fit_events],
            "validation": [event.pipe_id for event in validation_events],
        },
        "fault_case_rows": case_rows,
        "aggregate_rows": aggregate,
        "root_cause_diagnostics": root_cause,
        "complete_grid": complete_grid,
        "interpretation": {
            "parallel_mechanism_reason": (
                "All mechanisms share pressure features, failure identities, chronology, K4 replacement "
                "budget and alarm evaluator; no-replacement K3 exposes the task-versus-extra-work frontier."
            ),
            "root_cause_layers": [
                "fault_creates_task_loss",
                "backup_action_space_contains_task_gain",
                "fit_to_validation_backup_transfer",
                "alarm_nuisance_miss_and_localization_tradeoff",
                "current_information_and_extra_report_cost",
            ],
            "scope": "obvious permanent dropout only; corruption discrimination remains untested",
        },
        "boundaries": config["boundaries"],
    }


__all__ = [
    "aggregate_arm_rows",
    "current_tail_skip_indices",
    "fixed_indices",
    "round_robin_skip_indices",
    "run_reporter_dropout_opportunity",
    "select_fit_spares",
    "select_validation_diagnostics",
]
