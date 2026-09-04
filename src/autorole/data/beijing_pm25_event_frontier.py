"""Continuous-time, mask-aware Beijing event-trigger frontier audit."""

from __future__ import annotations

from datetime import datetime
from itertools import combinations
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_event import (
    ARM_NAMES,
    EVENT_VARIANTS,
    RATES,
    REFERENCE_ARMS,
    TriggerCalibration,
    fit_trigger_calibration,
    run_arm,
)
from autorole.data.beijing_pm25_state_space import (
    complete_blocks,
    fit_model,
    normalized,
)


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_continuous_event_frontier.yaml")
EXPECTED_RANGES = {
    "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
    "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
    "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
    "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
    "reserved_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
}


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_event_frontier_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Beijing event-frontier config is not a mapping")
    if (
        value.get("schema") != "autorole.beijing_pm25_continuous_event_frontier"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_continuous_event_frontier_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_continuous_event_frontier_v1.json"
    ):
        raise ValueError("Beijing event-frontier identity changed")
    parent = value.get("parent", {})
    if parent != {
        "result": "outputs/p1r_beijing/beijing_pm25_consumed_opportunity_audit_v1.json",
        "sha256": "a6f0bb882139720fd974e8140f17099a18984c65c464d83866e04fa03aad4b30",
        "decision": "BEIJING_CONSUMED_AUDIT_REQUIRES_ROUTE_REWORK",
    }:
        raise ValueError("Beijing event-frontier parent evidence changed")
    source = value.get("source", {})
    if any(tuple(source.get(key, ())) != expected for key, expected in EXPECTED_RANGES.items()):
        raise ValueError("Beijing event-frontier split boundary changed")
    if source.get("reserved_evaluation_opened") is not False:
        raise ValueError("Beijing reserved evaluation must remain closed")
    mechanisms, matrix = value.get("mechanisms", {}), value.get("matrix", {})
    if (
        tuple(map(float, mechanisms.get("event_rates", ()))) != RATES
        or tuple(mechanisms.get("variants", ())) != EVENT_VARIANTS
        or int(mechanisms.get("timer_bins", -1)) != 32
        or int(mechanisms.get("age_refresh_hours", -1)) != 12
        or int(mechanisms.get("token_bucket_capacity", -1)) != 4
        or int(mechanisms.get("hard_report_cap_per_hour", -1)) != 3
        or tuple(matrix.get("references", ())) != REFERENCE_ARMS
        or tuple(matrix.get("candidate_selection_pool", ()))
        != tuple(f"event_r{int(rate * 100):02d}_silence" for rate in RATES)
        or int(matrix.get("expected_rows", -1)) != len(ARM_NAMES)
    ):
        raise ValueError("Beijing event-frontier mechanism matrix changed")
    task, decision, limits = value.get("task", {}), value.get("decision", {}), value.get("limits", {})
    if (
        task.get("all_available_nodes_sense_each_hour") is not True
        or int(task.get("report_payload_bytes", -1)) != 2
        or task.get("native_availability_visibility")
        != "exposed_to_estimator_unpriced_diagnostic"
        or float(decision.get("minimum_full_field_relative_gain", -1)) != 0.15
        or float(decision.get("minimum_silence_contribution_relative_gain", -1)) != 0.10
        or float(decision.get("minimum_cross_station_mixing_contribution_relative_gain", -1))
        != 0.10
        or limits.get("consumed_data_only") is not True
        or limits.get("no_reserved_year_access") is not True
        or limits.get("availability_signal_not_yet_priced") is not True
    ):
        raise ValueError("Beijing event-frontier task or decision boundary changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(item)) for item in source[key])  # type: ignore[misc]
        for key in EXPECTED_RANGES
    }  # type: ignore[return-value]


def _change_threshold(
    trace: BeijingPM25Trace, start: datetime, stop: datetime, quantile: float,
) -> float:
    rows = []
    for left, right in zip(range(len(trace.timestamps) - 1), range(1, len(trace.timestamps))):
        if not start <= trace.timestamps[left] < trace.timestamps[right] < stop:
            continue
        common = trace.observed[left] & trace.observed[right]
        if common.any():
            rows.append(float(np.mean(np.abs(trace.values[right, common] - trace.values[left, common]))))
    if not rows:
        raise ValueError("Beijing change threshold has no fit rows")
    return float(np.quantile(rows, quantile))


def _gain(candidate: float, reference: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("Beijing event-frontier gain denominator is invalid")
    return (reference - candidate) / reference


def _paired_interval(candidate: Sequence[float], reference: Sequence[float]) -> list[float]:
    left, right = np.asarray(candidate), np.asarray(reference)
    if len(left) != len(right) or len(left) < 30 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Beijing paired daily roster is invalid")
    rng = np.random.default_rng(20260904)
    indices = rng.integers(0, len(left), size=(4000, len(left)))
    gains = 1.0 - left[indices].mean(axis=1) / right[indices].mean(axis=1)
    return [float(value) for value in np.quantile(gains, (0.025, 0.975))]


def _evaluate(
    trace: BeijingPM25Trace, model, start: datetime, stop: datetime,
    calibration: TriggerCalibration, static_nodes: tuple[int, ...],
    change_threshold: float, pollution_threshold: float, payload_bytes: int,
) -> tuple[dict[str, dict], dict[str, list[float]]]:
    rows, days = {}, {}
    for arm in ARM_NAMES:
        rows[arm], days[arm] = run_arm(
            trace, model, start, stop, arm, calibration, static_nodes,
            change_threshold=change_threshold,
            pollution_threshold=pollution_threshold,
            payload_bytes=payload_bytes,
        )
    return rows, days


def _select_static(
    trace: BeijingPM25Trace, model, start: datetime, stop: datetime,
    calibration: TriggerCalibration, change_threshold: float, pollution_threshold: float,
    payload_bytes: int,
) -> tuple[tuple[int, ...], list[dict]]:
    rows = []
    for nodes in combinations(range(12), 3):
        result, _ = run_arm(
            trace, model, start, stop, "static_k3", calibration, nodes,
            change_threshold=change_threshold,
            pollution_threshold=pollution_threshold,
            payload_bytes=payload_bytes,
        )
        rows.append((float(result["full_field_mse"]), nodes))
    rows.sort(key=lambda row: (row[0], row[1]))
    return rows[0][1], [
        {"mse": loss, "nodes": [STATIONS[node] for node in nodes]}
        for loss, nodes in rows[:5]
    ]


def _coverage(trace: BeijingPM25Trace, start: datetime, stop: datetime) -> dict:
    mask = np.asarray([start <= stamp < stop for stamp in trace.timestamps])
    observed = trace.observed[mask]
    segment_lengths, current = [], 0
    for complete in observed.all(axis=1):
        if complete:
            current += 1
        elif current:
            segment_lengths.append(current)
            current = 0
    if current:
        segment_lengths.append(current)
    blocks = complete_blocks(trace, start, stop)
    return {
        "native_hours": int(mask.sum()),
        "observed_cells": int(observed.sum()),
        "missing_cells": int((~observed).sum()),
        "complete_hours": int(observed.all(axis=1).sum()),
        "complete_segments": len(segment_lengths),
        "complete_segment_length_median_p90_max": [
            float(np.median(segment_lengths)),
            float(np.quantile(segment_lengths, 0.9)),
            max(segment_lengths),
        ],
        "legacy_complete_blocks": len(blocks),
        "legacy_complete_hours_kept": len(blocks) * 24,
        "legacy_scored_station_hours": len(blocks) * 22 * 12,
        "legacy_free_bootstrap_values": len(blocks) * 12,
    }


def _calibration_public(calibration: TriggerCalibration) -> dict:
    return {
        str(rate): {
            "thresholds_by_station": {
                station: float(calibration.thresholds[rate][node])
                for node, station in enumerate(STATIONS)
            },
            "fit_reports_by_station": {
                station: calibration.report_counts[rate][node]
                for node, station in enumerate(STATIONS)
            },
        }
        for rate in RATES
    }


def run_event_frontier(
    design_trace: BeijingPM25Trace, audit_trace: BeijingPM25Trace,
    config: Mapping[str, object], parent: Mapping[str, object],
) -> dict:
    """Fit on the design prefix, select on validation, and audit consumed 2015."""

    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing event-frontier parent decision changed")
    ranges, task = _ranges(config), config["task"]
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(task["pm25_quantum_ug_m3"])  # type: ignore[index]
    design = normalized(design_trace, model, quantum)
    audit = normalized(audit_trace, model, quantum)
    calibration = fit_trigger_calibration(
        design, model, *ranges["mechanism_fit"],
        timer_bins=int(config["mechanisms"]["timer_bins"]),  # type: ignore[index]
    )
    change = _change_threshold(
        design, *ranges["model_fit"],
        float(task["change_threshold_quantile_fit_only"]),  # type: ignore[index]
    )
    pollution = float(task["pollution_episode_threshold_ug_m3"])  # type: ignore[index]
    payload_bytes = int(task["report_payload_bytes"])  # type: ignore[index]
    static_nodes, static_fit_top5 = _select_static(
        design, model, *ranges["mechanism_fit"], calibration, change, pollution, payload_bytes,
    )
    selection_rows, _ = _evaluate(
        design, model, *ranges["mechanism_select"], calibration, static_nodes, change, pollution,
        payload_bytes,
    )
    reference = min(
        REFERENCE_ARMS,
        key=lambda arm: (selection_rows[arm]["full_field_mse"], arm),
    )
    candidate_pool = tuple(config["matrix"]["candidate_selection_pool"])  # type: ignore[index]
    report_limit = selection_rows[reference]["reports"]
    feasible = [arm for arm in candidate_pool if selection_rows[arm]["reports"] <= report_limit]
    if not feasible:
        raise RuntimeError("Beijing validation found no report-budget-feasible event candidate")
    candidate = min(feasible, key=lambda arm: (selection_rows[arm]["full_field_mse"], arm))
    audit_rows, daily = _evaluate(
        audit, model, *ranges["consumed_audit"], calibration, static_nodes, change, pollution,
        payload_bytes,
    )
    candidate_row, reference_row = audit_rows[candidate], audit_rows[reference]
    rate = candidate.split("_")[1][1:]
    received = audit_rows[f"event_r{rate}_received"]
    diagonal = audit_rows[f"event_r{rate}_silence_diagonal"]
    paired = _paired_interval(daily[candidate], daily[reference])
    full_denominator = candidate_row["denominators"]["full"]
    checks = {
        "full_field_gain": _gain(candidate_row["full_field_mse"], reference_row["full_field_mse"])
        >= float(config["decision"]["minimum_full_field_relative_gain"]),  # type: ignore[index]
        "silence_contribution": _gain(candidate_row["full_field_mse"], received["full_field_mse"])
        >= float(config["decision"]["minimum_silence_contribution_relative_gain"]),  # type: ignore[index]
        "cross_station_mixing_contribution": _gain(
            candidate_row["full_field_mse"], diagonal["full_field_mse"]
        ) >= float(config["decision"]["minimum_cross_station_mixing_contribution_relative_gain"]),  # type: ignore[index]
        "reports_not_above_reference": candidate_row["reports"] <= reference_row["reports"],
        "payload_not_above_reference": candidate_row["payload_bytes"] <= reference_row["payload_bytes"],
        "maximum_node_reports_not_above_reference": candidate_row["maximum_node_reports"]
        <= reference_row["maximum_node_reports"],
        "paired_daily_interval_positive": paired[0] > 0,
        "shared_full_denominator": all(
            row["denominators"]["full"] == full_denominator for row in audit_rows.values()
        ),
    }
    scientific_checks = all(checks.values())
    if scientific_checks and candidate_row["steady_burst_p95"] > 3:
        decision = "CAUSAL_EVENT_ESTIMATION_HEADROOM_PRESENT__PRICE_AVAILABILITY_AND_SHAPE_BURSTS"
    elif scientific_checks:
        decision = "CAUSAL_EVENT_ESTIMATION_HEADROOM_PRESENT__PRICE_AVAILABILITY"
    else:
        decision = "CONTINUOUS_EVENT_FRONTIER_REQUIRES_ROUTE_REWORK"
    monthly_gain = {
        month: _gain(
            candidate_row["per_month"][month]["full"],
            reference_row["per_month"][month]["full"],
        )
        for month in candidate_row["per_month"]
    }
    return {
        "schema": "autorole.beijing_pm25_continuous_event_frontier_result.v1",
        "decision": decision,
        "checks": checks,
        "selection": {
            "candidate": candidate,
            "reference": reference,
            "validation_candidate": selection_rows[candidate],
            "validation_reference": selection_rows[reference],
            "static_nodes": [STATIONS[node] for node in static_nodes],
            "static_fit_top5": static_fit_top5,
        },
        "consumed_audit": {
            "arms": audit_rows,
            "selected_comparison": {
                "candidate": candidate,
                "reference": reference,
                "absolute_full_field_mse_reduction": reference_row["full_field_mse"]
                - candidate_row["full_field_mse"],
                "relative_full_field_mse_gain": _gain(
                    candidate_row["full_field_mse"], reference_row["full_field_mse"]
                ),
                "silence_contribution_relative_gain": _gain(
                    candidate_row["full_field_mse"], received["full_field_mse"]
                ),
                "cross_station_mixing_contribution_relative_gain": _gain(
                    candidate_row["full_field_mse"], diagonal["full_field_mse"]
                ),
                "paired_daily_relative_gain_interval_95": paired,
                "positive_months": sum(value > 0 for value in monthly_gain.values()),
                "monthly_relative_full_field_mse_gain": monthly_gain,
            },
        },
        "model": {
            "fit_pairs": model.fit_pairs,
            "spectral_radius": float(max(abs(np.linalg.eigvals(model.weights)))),
            "change_threshold_normalized": change,
            "trigger_calibration": _calibration_public(calibration),
        },
        "root_cause": {
            "continuous_coverage": _coverage(audit, *ranges["consumed_audit"]),
            "continuous_scored_fraction_of_observed_cells": full_denominator
            / int(audit_trace.observed.sum()),
            "legacy_scored_fraction_of_observed_cells": (
                len(complete_blocks(audit, *ranges["consumed_audit"])) * 22 * 12
                / int(audit_trace.observed.sum())
            ),
            "old_complete_block_task_used_daily_resets": True,
            "new_split_bootstraps": 1,
            "event_trigger_uses_last_report_affine_center_not_a_recursive_local_filter": True,
            "native_availability_is_currently_exposed_without_message_cost": True,
            "per_station_trigger_calibration_is_not_yet_a_shared_homogeneous_node_model": True,
        },
        "source_audit": {"design": design_trace.audit, "consumed": audit_trace.audit},
        "boundaries": {
            "consumed_2015_exploratory_only": True,
            "reserved_2016_03_to_2017_03_decoded": False,
            "all_available_nodes_sense_every_hour": True,
            "silence_is_informative_only_under_a_shared_trigger_and_availability_model": True,
            "timer_and_hard_cap_rows_are_diagnostics_not_radio_evidence": True,
            "direct_delivery_and_ack_synchronization_are_idealized_and_unpriced": True,
            "cross_station_covariance_is_not_a_physical_radio_topology": True,
            "no_role_learner_radio_energy_firmware_hardware_or_deployment_claim": True,
        },
    }


__all__ = ["DEFAULT_CONFIG", "load_event_frontier_config", "run_event_frontier"]
