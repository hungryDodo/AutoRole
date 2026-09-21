"""Frozen pressure-only BATADAL task and K=4 reporting-opportunity pilot."""

from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Any

import numpy as np

from autorole.data.batadal import BatadalData
from autorole.data.batadal_pressure_config import (
    LEGAL_K4_CONTROLS,
    SCHEMA,
    load_batadal_pressure_config,
    load_batadal_pressure_config_text,
)
from autorole.data.batadal_pressure_metrics import detection_metrics, episode_delays


RESULT_SCHEMA = "autorole.batadal-pressure-suitability-result.v1"


def _hour_of_day(timestamps: np.ndarray) -> np.ndarray:
    values = np.asarray(timestamps)
    if np.issubdtype(values.dtype, np.datetime64):
        hours = values.astype("datetime64[h]").astype(np.int64)
    else:
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("BATADAL timestamps are invalid")
        hours = (
            values.astype(np.int64)
            .astype("datetime64[s]")
            .astype("datetime64[h]")
            .astype(np.int64)
        )
    return np.mod(hours, 24).astype(np.int8)


def fit_hourly_robust_detector(
    pressure: np.ndarray, timestamps: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(pressure, dtype=np.float64)
    hours = _hour_of_day(timestamps)
    if values.ndim != 2 or len(values) != len(hours) or not np.all(np.isfinite(values)):
        raise ValueError("BATADAL detector fit inputs are invalid")
    centers = np.empty((24, values.shape[1]), dtype=np.float64)
    scales = np.empty_like(centers)
    for hour in range(24):
        rows = values[hours == hour]
        if rows.size == 0:
            raise ValueError("BATADAL detector fit lacks an hour-of-day stratum")
        center = np.median(rows, axis=0)
        scale = 1.4826 * np.median(np.abs(rows - center), axis=0)
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError("BATADAL detector has zero or nonfinite train MAD")
        centers[hour] = center
        scales[hour] = scale
    return centers, scales


def hourly_local_scores(
    pressure: np.ndarray,
    timestamps: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    values = np.asarray(pressure, dtype=np.float64)
    hours = _hour_of_day(timestamps)
    if (
        values.ndim != 2
        or len(values) != len(hours)
        or centers.shape != (24, values.shape[1])
        or scales.shape != centers.shape
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(centers))
        or not np.all(np.isfinite(scales))
        or np.any(scales <= 0.0)
    ):
        raise ValueError("BATADAL local-score inputs are invalid")
    return np.abs(values - centers[hours]) / scales[hours]


def report_statistic(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)
    if values.shape != selected.shape or values.ndim != 2 or np.any(np.sum(selected, axis=1) < 1):
        raise ValueError("BATADAL report statistic requires a nonempty per-hour mask")
    return np.max(np.where(selected, values, -np.inf), axis=1)


def persisted_alarm_trace(
    statistic: np.ndarray, threshold: float, *, persistence: int, refractory: int
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(statistic, dtype=np.float64)
    if (
        values.ndim != 1
        or not np.all(np.isfinite(values))
        or not np.isfinite(threshold)
        or persistence < 1
        or refractory < 0
    ):
        raise ValueError("BATADAL alarm inputs are invalid")
    exceedance = values >= threshold
    active = np.zeros(values.shape, dtype=bool)
    run = 0
    for step, value in enumerate(exceedance):
        run = run + 1 if value else 0
        active[step] = run >= persistence
    emitted = np.zeros(values.shape, dtype=bool)
    last_emission = -refractory - 1
    for step in np.flatnonzero(active):
        if int(step) - last_emission > refractory:
            emitted[int(step)] = True
            last_emission = int(step)
    return active, emitted


def fixed_mask(steps: int, nodes: int, subset: tuple[int, ...]) -> np.ndarray:
    if len(subset) != len(set(subset)) or any(not 0 <= node < nodes for node in subset):
        raise ValueError("BATADAL fixed subset is invalid")
    mask = np.zeros((steps, nodes), dtype=bool)
    mask[:, list(subset)] = True
    return mask


def round_robin_mask(steps: int, nodes: int, k: int) -> np.ndarray:
    if not 0 < k < nodes or nodes % k:
        raise ValueError("BATADAL round-robin budget is invalid")
    mask = np.zeros((steps, nodes), dtype=bool)
    for step in range(steps):
        mask[step, [(step * k + offset) % nodes for offset in range(k)]] = True
    return mask


def exact_graph_kcenter_subset(distances: np.ndarray, k: int) -> tuple[int, ...]:
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 2 or not 0 < k < values.shape[0] or np.any(values < 0):
        raise ValueError("BATADAL k-center distances are invalid")
    return min(
        combinations(range(values.shape[0]), k),
        key=lambda subset: (
            float(np.max(np.min(values[list(subset)], axis=0))),
            float(np.mean(np.min(values[list(subset)], axis=0))),
            subset,
        ),
    )


def _sensor_to_network_distances(data: BatadalData) -> np.ndarray:
    node_order = tuple(data.hydraulic_nodes)
    graph = {node: set() for node in node_order}
    for link in data.hydraulic_links:
        graph[link.node_a].add(link.node_b)
        graph[link.node_b].add(link.node_a)
    result = np.full((len(data.normal.node_ids), len(node_order)), -1, dtype=np.int32)
    for sensor_index, source in enumerate(data.normal.node_ids):
        distance = {source: 0}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if neighbor not in distance:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        result[sensor_index] = [distance.get(node, -1) for node in node_order]
    if np.any(result < 0):
        raise ValueError("BATADAL C-Town graph has unreachable nodes")
    return result


def _report_age_summary(mask: np.ndarray) -> dict[str, Any]:
    selected = np.asarray(mask, dtype=bool)
    ages = np.full(selected.shape, -1, dtype=np.int32)
    last = np.full(selected.shape[1], -1, dtype=np.int32)
    for step in range(selected.shape[0]):
        last[selected[step]] = step
        known = last >= 0
        ages[step, known] = step - last[known]
    finite = ages[ages >= 0]
    never = [int(node) for node in np.flatnonzero(np.all(ages < 0, axis=0))]
    return {
        "never_reported_nodes": never,
        "finite_mean_hours": float(np.mean(finite)) if finite.size else None,
        "finite_p95_hours": float(np.quantile(finite, 0.95)) if finite.size else None,
        "finite_max_hours": int(np.max(finite)) if finite.size else None,
        "terminal_age_by_node": ages[-1].tolist(),
    }


def _arm_result(
    name: str,
    calibration_scores: np.ndarray,
    calibration_mask: np.ndarray,
    development_scores: np.ndarray,
    development_mask: np.ndarray,
    data: BatadalData,
    config: dict[str, Any],
    *,
    subset: tuple[int, ...] | None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    cal_stat = report_statistic(calibration_scores, calibration_mask)
    threshold = float(
        np.quantile(
            cal_stat,
            float(config["alarm"]["calibration_quantile"]),
            method=str(config["alarm"]["quantile_method"]),
        )
    )
    dev_stat = report_statistic(development_scores, development_mask)
    active, emitted = persisted_alarm_trace(
        dev_stat,
        threshold,
        persistence=int(config["alarm"]["persistence_hours"]),
        refractory=int(config["alarm"]["refractory_hours"]),
    )
    reports = np.sum(development_mask, axis=1)
    output = {
        "arm": name,
        "subset": None if subset is None else list(subset),
        "threshold": threshold,
        "calibration_exceedances": int(np.sum(cal_stat >= threshold)),
        "calibration_hours": int(len(cal_stat)),
        "metrics": detection_metrics(
            active, emitted, data.official_attack_mask, data.attack_intervals
        ),
        "cost": {
            "sensing_nodes_per_hour": int(config["reporting"]["nodes"]),
            "local_score_computations_per_hour": int(config["reporting"]["nodes"]),
            "total_sensing_actions": int(
                len(development_mask) * int(config["reporting"]["nodes"])
            ),
            "total_local_score_computations": int(
                len(development_mask) * int(config["reporting"]["nodes"])
            ),
            "reports_per_hour_min": int(np.min(reports)),
            "reports_per_hour_max": int(np.max(reports)),
            "total_score_reports": int(np.sum(reports)),
            "logical_payload_bytes": int(
                np.sum(reports) * int(config["reporting"]["logical_bytes_per_score"])
            ),
            "control_messages": 0,
            "membership_changes": int(np.sum(development_mask[1:] ^ development_mask[:-1])),
            "report_age": _report_age_summary(development_mask),
        },
        "emitted_alarm_timestamps": [
            str(np.datetime_as_string(data.development_timestamps[index], unit="h"))
            for index in np.flatnonzero(emitted)
        ],
    }
    return output, active, emitted


def exact_per_attack_k4_oracle(
    calibration_scores: np.ndarray,
    development_scores: np.ndarray,
    data: BatadalData,
    config: dict[str, Any],
) -> dict[str, Any]:
    subsets = tuple(combinations(range(development_scores.shape[1]), 4))
    if len(subsets) != int(config["oracle"]["subsets"]):
        raise ValueError("BATADAL K4 action space changed")
    candidates: list[dict[str, Any]] = []
    for subset in subsets:
        cal_stat = np.max(calibration_scores[:, subset], axis=1)
        threshold = float(
            np.quantile(
                cal_stat,
                float(config["alarm"]["calibration_quantile"]),
                method=str(config["alarm"]["quantile_method"]),
            )
        )
        dev_stat = np.max(development_scores[:, subset], axis=1)
        active, emitted = persisted_alarm_trace(
            dev_stat,
            threshold,
            persistence=int(config["alarm"]["persistence_hours"]),
            refractory=int(config["alarm"]["refractory_hours"]),
        )
        delays, hits, _ = episode_delays(emitted, data.attack_intervals)
        active_hours = [
            int(np.sum(active[event.start_step : event.end_step_exclusive]))
            for event in data.attack_intervals
        ]
        candidates.append(
            {
                "subset": subset,
                "threshold": threshold,
                "delays": delays,
                "hits": hits,
                "active_hours": active_hours,
                "false_events": int(np.sum(emitted & ~data.official_attack_mask)),
            }
        )
    global_best = min(
        candidates,
        key=lambda row: (
            int(np.sum(~np.asarray(row["hits"], dtype=bool))),
            float(np.mean(row["delays"])),
            -int(np.sum(row["active_hours"])),
            row["false_events"],
            row["subset"],
        ),
    )
    selected = []
    for event_index, event in enumerate(data.attack_intervals):
        best = min(
            candidates,
            key=lambda row: (
                not row["hits"][event_index],
                row["delays"][event_index],
                -row["active_hours"][event_index],
                row["false_events"],
                row["subset"],
            ),
        )
        selected.append(
            {
                "attack_id": event.attack_id,
                "subset": list(best["subset"]),
                "threshold": best["threshold"],
                "hit": best["hits"][event_index],
                "operational_censored_delay_hours": best["delays"][event_index],
                "active_hours_within_interval": best["active_hours"][event_index],
                "global_nonattack_emitted_alarms": best["false_events"],
            }
        )
    delays = [int(row["operational_censored_delay_hours"]) for row in selected]
    hits = [bool(row["hit"]) for row in selected]
    durations = np.asarray(
        [event.duration_hours for event in data.attack_intervals], dtype=np.float64
    )
    return {
        "arm": "per_attack_exact_hindsight_fixed_k4_oracle",
        "deployable": False,
        "subsets_evaluated": len(subsets),
        "best_global_fixed": {
            "subset": list(global_best["subset"]),
            "threshold": global_best["threshold"],
            "operational_episode_hits": [bool(value) for value in global_best["hits"]],
            "operational_censored_delay_hours": [
                int(value) for value in global_best["delays"]
            ],
            "operational_mean_censored_delay_hours": float(
                np.mean(global_best["delays"])
            ),
            "detection_failures": int(
                np.sum(~np.asarray(global_best["hits"], dtype=bool))
            ),
            "active_hours_within_intervals": [
                int(value) for value in global_best["active_hours"]
            ],
            "global_nonattack_emitted_alarms": global_best["false_events"],
            "deployable": False,
        },
        "selected_per_attack": selected,
        "operational_episode_hits": hits,
        "operational_episode_recall": float(np.mean(hits)),
        "operational_censored_delay_hours": delays,
        "operational_mean_censored_delay_hours": float(np.mean(delays)),
        "detection_failures": int(np.sum(~np.asarray(hits, dtype=bool))),
        "operational_S_TTD": 1.0 - float(np.mean(np.asarray(delays) / durations)),
        "reports_per_hour": 4,
        "global_confusion_metrics_defined": False,
    }


def evaluate_suitability_gate(
    all12: dict[str, Any],
    controls: dict[str, dict[str, Any]],
    oracle: dict[str, Any],
    gate: dict[str, Any],
) -> dict[str, Any]:
    if tuple(controls) != LEGAL_K4_CONTROLS:
        raise ValueError("BATADAL gate requires both legal K4 controls in order")
    all12_metrics = all12["metrics"]
    all12_checks = {
        "all_official_intervals_hit": int(
            sum(all12_metrics["operational_episode_hits"])
        )
        == int(gate["all12_required_episode_hits"]),
        "false_alarm_rate": all12_metrics[
            "emitted_false_alarms_per_1000_nonattack_hours"
        ]
        <= float(gate["all12_maximum_false_alarms_per_1000_nonattack_hours"]),
    }
    oracle_delays = np.asarray(
        oracle["operational_censored_delay_hours"], dtype=np.float64
    )
    comparison_rows = {
        name: {
            "delays": control["metrics"]["operational_censored_delay_hours"],
            "hits": control["metrics"]["operational_episode_hits"],
        }
        for name, control in controls.items()
    }
    comparison_rows["hindsight_best_global_fixed_k4_diagnostic"] = {
        "delays": oracle["best_global_fixed"][
            "operational_censored_delay_hours"
        ],
        "hits": oracle["best_global_fixed"]["operational_episode_hits"],
    }
    comparison = {}
    for name, row in comparison_rows.items():
        control_delays = np.asarray(row["delays"], dtype=np.float64)
        control_mean = float(np.mean(control_delays))
        comparison[name] = {
            "oracle_no_more_misses": oracle["detection_failures"]
            <= int(np.sum(~np.asarray(row["hits"], dtype=bool))),
            "oracle_mean_delay_ratio": (
                float(np.mean(oracle_delays) / control_mean) if control_mean > 0.0 else None
            ),
            "oracle_relative_delay_pass": bool(
                control_mean > 0.0
                and float(np.mean(oracle_delays) / control_mean)
                <= float(gate["oracle_maximum_relative_mean_delay"])
            ),
            "oracle_episode_wins": int(np.sum(oracle_delays < control_delays)),
        }
        comparison[name]["oracle_episode_wins_pass"] = comparison[name][
            "oracle_episode_wins"
        ] >= int(gate["oracle_minimum_episode_wins_vs_each_comparator"])
    budget_pass = oracle["reports_per_hour"] == int(gate["required_reports_per_hour"])
    opportunity_pass = budget_pass and all(
        row["oracle_no_more_misses"]
        and row["oracle_relative_delay_pass"]
        and row["oracle_episode_wins_pass"]
        for row in comparison.values()
    )
    task_pass = all(all12_checks.values())
    if not task_pass:
        decision = "REJECT_FROZEN_SEASONAL_DETECTOR_RULE"
    elif not opportunity_pass:
        decision = "REJECT_EPISODE_LEVEL_FIXED_K4_IDENTITY_OPPORTUNITY"
    else:
        decision = "ADVANCE_OBSERVATION_CONDITIONED_K4_REPORTER_PILOT"
    return {
        "decision": decision,
        "all12_checks": all12_checks,
        "oracle_vs_comparators": comparison,
        "oracle_report_budget": budget_pass,
        "task_signal_gate": task_pass,
        "k4_action_space_opportunity_gate": opportunity_pass,
    }


def run_batadal_pressure_suitability(
    data: BatadalData, config: dict[str, Any]
) -> dict[str, Any]:
    normal = data.normal
    if normal.split is None or normal.x.shape != (8761, 12, 1):
        raise ValueError("BATADAL normal split or shape changed")
    fit = normal.split.train
    calibration = normal.split.val
    if len(fit) != 7008 or len(calibration) != 1753 or len(normal.split.test):
        raise ValueError("BATADAL frozen fit/calibration boundary changed")
    pressure = normal.x[:, :, 0].astype(np.float64)
    centers, scales = fit_hourly_robust_detector(pressure[fit], normal.timestamps[fit])
    normal_scores = hourly_local_scores(pressure, normal.timestamps, centers, scales)
    development_scores = hourly_local_scores(
        data.development_pressure_m,
        data.development_timestamps,
        centers,
        scales,
    )
    cal_scores = normal_scores[calibration]
    nodes = development_scores.shape[1]
    k = int(config["reporting"]["reports_per_hour_k4"])
    graph_subset = exact_graph_kcenter_subset(_sensor_to_network_distances(data), k)
    masks = {
        "graph_kcenter_fixed_k4": (
            fixed_mask(len(cal_scores), nodes, graph_subset),
            fixed_mask(len(development_scores), nodes, graph_subset),
            graph_subset,
        ),
        "deterministic_round_robin_k4": (
            round_robin_mask(len(cal_scores), nodes, k),
            round_robin_mask(len(development_scores), nodes, k),
            None,
        ),
        "all12_pressure_ceiling": (
            np.ones_like(cal_scores, dtype=bool),
            np.ones_like(development_scores, dtype=bool),
            tuple(range(nodes)),
        ),
    }
    arms: dict[str, dict[str, Any]] = {}
    for name, (cal_mask, dev_mask, subset) in masks.items():
        arms[name] = _arm_result(
            name,
            cal_scores,
            cal_mask,
            development_scores,
            dev_mask,
            data,
            config,
            subset=subset,
        )[0]
    oracle = exact_per_attack_k4_oracle(
        cal_scores, development_scores, data, config
    )
    controls = {name: arms[name] for name in LEGAL_K4_CONTROLS}
    gate = evaluate_suitability_gate(
        arms["all12_pressure_ceiling"], controls, oracle, config["gate"]
    )
    partial_positive = data.partial_attack_flag == 1
    return {
        "schema": RESULT_SCHEMA,
        "source_scope": "dataset03_fit_calibration_and_consumed_dataset04_only",
        "detector": {
            "centers_by_hour_node": centers.tolist(),
            "scales_by_hour_node": scales.tolist(),
            "minimum_scale": float(np.min(scales)),
            "maximum_scale": float(np.max(scales)),
        },
        "truth_reconciliation": {
            "official_attack_hours": int(np.sum(data.official_attack_mask)),
            "partial_ATT_FLAG_positive_hours": int(np.sum(partial_positive)),
            "partial_positive_outside_official_intervals": int(
                np.sum(partial_positive & ~data.official_attack_mask)
            ),
            "official_attack_hours_without_partial_positive_flag": int(
                np.sum(data.official_attack_mask & ~partial_positive)
            ),
        },
        "graph_kcenter_subset": list(graph_subset),
        "graph_kcenter_node_ids": [normal.node_ids[index] for index in graph_subset],
        "arms": arms,
        "oracle": oracle,
        "gate": gate,
        "boundaries": config["boundaries"],
    }
