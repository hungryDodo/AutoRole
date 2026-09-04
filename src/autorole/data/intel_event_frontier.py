"""Frozen orchestration for the corrected Intel wall-clock event frontier."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from autorole.data.intel_event_mechanisms import (
    ALL_ARMS,
    EVENT_ARMS,
    REFERENCE_ARMS,
    fit_change_threshold,
    fit_trigger_calibration,
    run_arm,
)
from autorole.data.intel_event_model import (
    fit_intel_event_model,
    greedy_covariance_nodes,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_wall_clock_event_frontier.yaml")
RANGE_KEYS = ("model_fit", "trigger_fit", "mechanism_select", "consumed_audit")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_intel_event_frontier_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict) or value.get("schema") != "autorole.intel_wall_clock_event_frontier":
        raise ValueError("Intel event-frontier schema changed")
    if (
        value.get("schema_version") != 1
        or value.get("id") != "intel_wall_clock_event_frontier_v1"
        or value.get("output_json")
        != "outputs/p1r_intel/intel_wall_clock_event_frontier_v1.json"
    ):
        raise ValueError("Intel event-frontier identity changed")
    source, task, model = value.get("source", {}), value.get("task", {}), value.get("model", {})
    boundaries = [tuple(source.get(key, ())) for key in RANGE_KEYS]
    if (
        any(len(row) != 2 or datetime.fromisoformat(row[0]) >= datetime.fromisoformat(row[1]) for row in boundaries)
        or any(boundaries[index][1] > boundaries[index + 1][0] for index in range(3))
        or source.get("historical_source_fully_inspected") is not True
        or int(task.get("node_count", -1)) != 20
        or tuple(task.get("bin_minutes", ())) != (1, 5, 15)
        or tuple(task.get("primary_cells", ()))
        != ("temperature_5", "temperature_15", "humidity_5", "humidity_15")
        or task.get("all_available_nodes_sense") is not True
        or model.get("dynamics") != "one_shared_train_fitted_scalar_AR1"
    ):
        raise ValueError("Intel event-frontier source, task, or model changed")
    channels = task.get("channels", {})
    if set(channels) != {"temperature", "humidity", "light"} or {
        name: channels[name].get("transform") for name in channels
    } != {"temperature": "identity", "humidity": "identity", "light": "log1p"}:
        raise ValueError("Intel event-frontier channels changed")
    matrix, decision, limits = value.get("matrix", {}), value.get("decision", {}), value.get("limits", {})
    if (
        tuple(matrix.get("references", ())) != REFERENCE_ARMS
        or tuple(map(float, matrix.get("candidate_rates", ()))) != (0.10, 0.16, 0.20)
        or tuple(matrix.get("candidate_variants", ())) != ("silence", "received")
        or int(matrix.get("budget_count", -1)) != 4
        or int(matrix.get("expected_arms_per_cell", -1)) != len(ALL_ARMS) == 15
        or value.get("accounting", {}).get("reports_are_current_measurements_used_to_predict_the_next_bin") is not True
        or int(value.get("accounting", {}).get("measurement_payload_bytes", -1)) != 2
        or int(value.get("accounting", {}).get("status_or_probe_payload_bytes", -1)) != 1
        or float(decision.get("minimum_relative_full_field_gain", -1)) != 0.15
        or float(decision.get("minimum_relative_unreported_gain", -1)) != 0.15
        or float(decision.get("minimum_cross_node_mixing_gain", -1)) != 0.05
        or limits.get("exploratory_consumed_source_only") is not True
        or limits.get("no_fresh_claim") is not True
        or decision.get("require_both_temperature_and_humidity_for_multichannel_route") is not True
    ):
        raise ValueError("Intel event-frontier matrix or decision changed")
    return value


def _indices(timestamps: np.ndarray, bounds: Sequence[str]) -> np.ndarray:
    start, stop = (np.datetime64(value, "ns") for value in bounds)
    result = np.flatnonzero((timestamps >= start) & (timestamps < stop))
    if len(result) < 3 or np.any(result[1:] != result[:-1] + 1):
        raise ValueError("Intel interval is not a contiguous wall-clock slice")
    return result


def _source_audit(readings: pd.DataFrame, coordinate_ids: set[int]) -> dict:
    frame = readings[readings["moteid"].isin(coordinate_ids)].dropna(subset=["timestamp"])
    epoch = frame.groupby("epoch").agg(
        first=("timestamp", "min"), last=("timestamp", "max"), motes=("moteid", "nunique")
    )
    shared = epoch[epoch["motes"] > 1]
    spans = (shared["last"] - shared["first"]).dt.total_seconds().to_numpy()
    groups = frame.groupby(["epoch", "moteid"]).size().to_numpy()
    undocumented = sorted(
        set(int(value) for value in readings["moteid"].unique()) - coordinate_ids
    )
    return {
        "raw_rows": len(readings),
        "coordinate_bound_rows": len(frame),
        "undocumented_mote_ids": undocumented,
        "duplicate_epoch_mote_groups": int(np.sum(groups > 1)),
        "duplicate_epoch_mote_extra_rows": int(np.sum(np.maximum(groups - 1, 0))),
        "shared_epoch_wall_clock_span_seconds": {
            "median": float(np.median(spans)),
            "p90": float(np.quantile(spans, 0.90)),
            "p99": float(np.quantile(spans, 0.99)),
            "maximum": float(np.max(spans)),
        },
        "epoch_is_safe_global_join_key": False,
    }


def _paired_interval(candidate: Sequence[dict], reference: Sequence[dict]) -> list[float]:
    if len(candidate) != len(reference) or len(candidate) < 8:
        raise ValueError("Intel paired block roster is too small")
    rng = np.random.default_rng(20260904)
    sampled = rng.integers(0, len(candidate), size=(4000, len(candidate)))
    gains = np.empty(len(sampled))
    for index, roster in enumerate(sampled):
        candidate_mse = sum(candidate[row]["sse"] for row in roster) / sum(candidate[row]["n"] for row in roster)
        reference_mse = sum(reference[row]["sse"] for row in roster) / sum(reference[row]["n"] for row in roster)
        gains[index] = 1.0 - candidate_mse / reference_mse
    return [float(value) for value in np.quantile(gains, (0.025, 0.975))]


def _gain(candidate: float, reference: float) -> float:
    if reference <= 0 or not math.isfinite(candidate) or not math.isfinite(reference):
        raise ValueError("Intel event-frontier gain is invalid")
    return (reference - candidate) / reference


def _node_roster(
    values: np.ndarray,
    mask: np.ndarray,
    timestamps: np.ndarray,
    node_ids: Sequence[str],
    model_bounds: Sequence[str],
    count: int,
) -> tuple[int, ...]:
    fit = _indices(timestamps, model_bounds)
    coverage = mask[fit].mean(axis=(0, 2))
    ranked = sorted(range(len(node_ids)), key=lambda node: (-coverage[node], int(node_ids[node])))
    selected = tuple(ranked[:count])
    if len(selected) != count or min(coverage[list(selected)]) < 0.5:
        raise ValueError("Intel fit-only node roster has insufficient coverage")
    return selected


def _evaluate_cell(
    values: np.ndarray,
    mask: np.ndarray,
    timestamps: np.ndarray,
    coords: np.ndarray,
    channel: str,
    minutes: int,
    config: Mapping[str, object],
) -> dict:
    source, task, model_config = config["source"], config["task"], config["model"]
    ranges = {key: _indices(timestamps, source[key]) for key in RANGE_KEYS}
    channel_config = task["channels"][channel]
    model = fit_intel_event_model(
        values,
        mask,
        ranges["model_fit"],
        transform=str(channel_config["transform"]),
        covariance_shrinkage=float(model_config["covariance_shrinkage"]),
        measurement_fraction=float(model_config["measurement_variance_fraction"]),
        minimum_variance=float(model_config["minimum_variance"]),
        minimum_pairs=int(model_config["minimum_pairs"]),
    )
    normalized = model.normalize(values, mask)
    calibration = fit_trigger_calibration(normalized, mask, ranges["trigger_fit"], model)
    static = greedy_covariance_nodes(
        model.initial_covariance, model.measurement_variance, range(model.node_count), 4
    )
    change = fit_change_threshold(
        normalized, mask, ranges["model_fit"], quantile=float(model_config["change_quantile_fit_only"])
    )
    kwargs = {
        "raw_values": values,
        "observed": mask,
        "coords": coords,
        "model": model,
        "calibration": calibration,
        "static_nodes": static,
        "budget_count": int(config["matrix"]["budget_count"]),
        "change_threshold": change,
        "block_steps": max(8, int(round(240 / minutes))),
        "frame_overhead_bytes": int(config["accounting"]["frame_overhead_bytes"]),
    }
    validation = {
        arm: run_arm(indices=ranges["mechanism_select"], arm=arm, **kwargs)
        for arm in ALL_ARMS
    }
    reference = min(REFERENCE_ARMS, key=lambda arm: (validation[arm]["full_mse"], arm))
    feasible = [
        arm for arm in EVENT_ARMS
        if validation[arm]["steady_reports"] <= validation[reference]["steady_reports"]
    ]
    if not feasible:
        raise RuntimeError("Intel validation found no report-budget-feasible event arm")
    candidate = min(feasible, key=lambda arm: (validation[arm]["full_mse"], arm))
    audit = {
        arm: run_arm(indices=ranges["consumed_audit"], arm=arm, **kwargs)
        for arm in ALL_ARMS
    }
    candidate_row, reference_row = audit[candidate], audit[reference]
    diagonal = audit[f"{candidate}_diagonal"]
    rate = candidate.split("_")[1]
    silence, received = audit[f"event_{rate}_silence"], audit[f"event_{rate}_received"]
    interval = _paired_interval(candidate_row["blocks"], reference_row["blocks"])
    comparison = {
        "candidate": candidate,
        "reference": reference,
        "relative_full_field_gain": _gain(candidate_row["full_mse"], reference_row["full_mse"]),
        "relative_unreported_gain": _gain(candidate_row["unreported_mse"], reference_row["unreported_mse"]),
        "native_rmse_reduction": reference_row["native_rmse"] - candidate_row["native_rmse"],
        "cross_node_mixing_gain": _gain(candidate_row["full_mse"], diagonal["full_mse"]),
        "informative_silence_gain": _gain(silence["full_mse"], received["full_mse"]),
        "paired_four_hour_block_gain_interval_95": interval,
        "report_ratio": candidate_row["steady_reports"] / reference_row["steady_reports"],
        "tx_byte_ratio": candidate_row["tx_frame_bytes"] / reference_row["tx_frame_bytes"],
        "candidate_report_burst_p95": candidate_row["steady_report_burst_p95"],
        "candidate_report_burst_max": candidate_row["steady_report_burst_max"],
    }
    decision = config["decision"]
    checks = {
        "full_gain": comparison["relative_full_field_gain"] >= float(decision["minimum_relative_full_field_gain"]),
        "unreported_gain": comparison["relative_unreported_gain"] >= float(decision["minimum_relative_unreported_gain"]),
        "native_effect": comparison["native_rmse_reduction"] >= float(channel_config["minimum_useful_rmse_reduction"]),
        "cross_node_mixing": comparison["cross_node_mixing_gain"] >= float(decision["minimum_cross_node_mixing_gain"]),
        "paired_interval_positive": interval[0] > 0,
        "report_budget": candidate_row["steady_reports"] <= reference_row["steady_reports"],
        "same_denominator": len({row["denominators"]["full"] for row in audit.values()}) == 1,
        "same_sensing": len({row["sensing_ops"] for row in audit.values()}) == 1,
        "same_action_diagonal_control": candidate_row["action_sha256"] == diagonal["action_sha256"],
    }
    return {
        "channel": channel,
        "bin_minutes": minutes,
        "selection": {
            "candidate": candidate,
            "reference": reference,
            "static_nodes": list(static),
            "validation_candidate": validation[candidate],
            "validation_reference": validation[reference],
        },
        "audit_arms": audit,
        "comparison": comparison,
        "checks": checks,
        "passes_primary_cell": all(checks.values()),
        "model": {
            "transform": model.transform,
            "mean": model.transform_mean,
            "scale": model.transform_scale,
            "alpha": model.alpha,
            "bias": model.bias,
            "fit_pairs": model.fit_pairs,
            "pair_counts_min_median": list(model.pair_counts_min_median),
            "change_threshold_normalized": change,
            "trigger_thresholds": {str(key): value for key, value in calibration.thresholds.items()},
            "trigger_achieved_rates": {str(key): value for key, value in calibration.achieved_rates.items()},
        },
    }


def run_intel_event_frontier(
    readings: pd.DataFrame,
    coordinates: pd.DataFrame,
    config: Mapping[str, object],
) -> dict:
    """Run all channel/time/mechanism cells with fit-only roster selection."""

    task, source = config["task"], config["source"]
    coordinate_ids = set(int(value) for value in coordinates["moteid"].tolist())
    bounded = readings[readings["moteid"].isin(coordinate_ids)].copy()
    channels = tuple(task["channels"])
    bounds = {
        name: tuple(map(float, task["channels"][name]["plausible_range"]))
        for name in channels
    }
    overall_start = source["model_fit"][0]
    overall_stop = source["consumed_audit"][1]
    prepared: dict[int, tuple] = {}
    for minutes in task["bin_minutes"]:
        prepared[int(minutes)] = build_wall_clock_node_tensor(
            bounded,
            channels=channels,
            bin_minutes=int(minutes),
            plausibility_bounds=bounds,
            start=overall_start,
            end=overall_stop,
        )
    one_values, one_mask, one_times, one_names, _, _ = prepared[1]
    roster = _node_roster(
        one_values, one_mask, one_times, one_names, source["model_fit"], int(task["node_count"])
    )
    selected_names = tuple(one_names[index] for index in roster)
    coordinate_map = {
        str(int(row.moteid)): (float(row.x), float(row.y))
        for row in coordinates.itertuples(index=False)
    }
    selected_coords = np.asarray([coordinate_map[name] for name in selected_names])
    cells = []
    clock_audit = {}
    for minutes in task["bin_minutes"]:
        values, mask, timestamps, names, channel_names, metadata = prepared[int(minutes)]
        index = np.asarray([names.index(name) for name in selected_names])
        clock_audit[str(minutes)] = metadata
        for channel_offset, channel in enumerate(channel_names):
            cells.append(_evaluate_cell(
                values[:, index, channel_offset],
                mask[:, index, channel_offset].astype(bool),
                timestamps,
                selected_coords,
                channel,
                int(minutes),
                config,
            ))
    primary_ids = set(task["primary_cells"])
    primary = [row for row in cells if f"{row['channel']}_{row['bin_minutes']}" in primary_ids]
    passing = [row for row in primary if row["passes_primary_cell"]]
    represented = {row["channel"] for row in passing}
    decision_config = config["decision"]
    multichannel = (
        len(passing) >= int(decision_config["minimum_primary_cells_for_multichannel_route"])
        and represented == {"temperature", "humidity"}
    )
    if multichannel:
        decision = "INTEL_WALL_CLOCK_EVENT_HEADROOM_MULTI_CHANNEL_EXPLORATORY"
    elif len(passing) >= int(decision_config["minimum_primary_cells_for_narrow_route"]):
        decision = "INTEL_WALL_CLOCK_EVENT_HEADROOM_NARROW_ROUTE_EXPLORATORY"
    else:
        decision = "INTEL_WALL_CLOCK_EVENT_ROUTE_REQUIRES_REWORK"
    return {
        "schema": "autorole.intel_wall_clock_event_frontier_result.v1",
        "decision": decision,
        "primary_cells_passing": len(passing),
        "primary_cells_total": len(primary),
        "node_roster": list(selected_names),
        "cells": cells,
        "source_audit": _source_audit(readings, coordinate_ids),
        "clock_bin_audit": clock_audit,
        "prior_negative_evidence": {
            "p1_o2_lite_relative_results": {
                "intel_fixed_k4": -0.65829,
                "intel_fixed_20pct": -0.81426,
            },
            "interpretation": "epoch-aligned O2-lite failure is retained but cannot establish task saturation",
        },
        "boundaries": {
            "wall_clock_not_epoch_alignment": True,
            "node_roster_selected_on_model_fit_only": True,
            "all_cells_use_one_step_ahead_targets_without_reporter_copying": True,
            "missing_source_rows_may_conflate_sensor_collection_and_radio_loss": True,
            "current_result_is_exploratory_on_fully_inspected_data": True,
            "no_fresh_radio_energy_role_learner_firmware_hardware_or_ui_claim": True,
        },
    }


__all__ = ["DEFAULT_CONFIG", "load_intel_event_frontier_config", "run_intel_event_frontier"]
