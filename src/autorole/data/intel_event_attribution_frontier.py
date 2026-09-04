"""Orchestration for the corrected Intel selector/decoder attribution matrix."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from autorole.data.intel_event_attribution import (
    EVENT_DECODERS,
    EVENT_SELECTORS,
    REFERENCE_DECODERS,
    REFERENCE_SELECTORS,
    build_action_trace,
    common_mask_comparison,
    decode_action_trace,
    phasewise_node_circular_shift,
)
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model, greedy_covariance_nodes
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_event_selector_decoder_attribution.yaml")
RANGE_KEYS = ("model_fit", "trigger_fit", "mechanism_select", "consumed_audit")
EXPECTED_NODE_ROSTER = (
    "22", "48", "47", "7", "21", "45", "28", "20", "31", "46",
    "18", "23", "35", "38", "44", "36", "37", "24", "26", "25",
)


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_intel_event_attribution_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict) or (
        value.get("schema") != "autorole.intel_event_selector_decoder_attribution"
        or value.get("schema_version") != 1
        or value.get("id") != "intel_event_selector_decoder_attribution_v1"
        or value.get("output_json")
        != "outputs/p1r_intel/intel_event_selector_decoder_attribution_v1.json"
    ):
        raise ValueError("Intel attribution identity changed")
    parent = value.get("parent", {})
    if (
        parent.get("evidence_id")
        != "autorole-p1r-intel-wall-clock-event-frontier-v1-20260904"
        or parent.get("raw_result")
        != "outputs/p1r_intel/intel_wall_clock_event_frontier_v1.json"
        or parent.get("raw_sha256")
        != "ca34f579d306b82d4a47dc927ba5686901614f8df8dde7ee71c4feadf24251b8"
        or parent.get("config") != "configs/tasks/intel_wall_clock_event_frontier.yaml"
        or parent.get("config_sha256")
        != "7c8e1f2360fea98ba186ecf5d67a16c80313ec488937e021f9b4205b8870ac10"
    ):
        raise ValueError("Intel attribution parent identity changed")
    source, task = value.get("source", {}), value.get("task", {})
    ranges = [tuple(source.get(key, ())) for key in RANGE_KEYS]
    if (
        any(
            len(bounds) != 2
            or datetime.fromisoformat(bounds[0]) >= datetime.fromisoformat(bounds[1])
            for bounds in ranges
        )
        or any(ranges[index][1] > ranges[index + 1][0] for index in range(3))
        or source.get("dataset_id") != "intel_lab"
        or source.get("data_relative_to_root") != "intel_lab_data/data.txt"
        or source.get("historical_source_fully_inspected") is not True
        or task.get("channel") != "temperature"
        or task.get("transform") != "identity"
        or tuple(map(float, task.get("plausible_range", ()))) != (-10.0, 60.0)
        or int(task.get("node_count", -1)) != 20
        or tuple(task.get("expected_node_roster", ())) != EXPECTED_NODE_ROSTER
        or tuple(map(int, task.get("bin_minutes", ()))) != (5, 15)
        or task.get("all_available_nodes_sense") is not True
    ):
        raise ValueError("Intel attribution source or task changed")
    matrix = value.get("matrix", {})
    if (
        tuple(matrix.get("reference_selectors", ())) != REFERENCE_SELECTORS
        or tuple(matrix.get("event_selectors", ())) != EVENT_SELECTORS
        or tuple(matrix.get("reference_decoders", ())) != REFERENCE_DECODERS
        or tuple(matrix.get("event_decoders", ())) != EVENT_DECODERS
        or tuple(matrix.get("data_controls", ()))
        != ("native", "phasewise_node_circular_shift")
        or int(matrix.get("budget_count", -1)) != 4
        or int(matrix.get("expected_rows_per_horizon_and_control", -1)) != 22
        or matrix.get("all_decoders_receive_the_same_frozen_action_trace") is not True
    ):
        raise ValueError("Intel attribution matrix changed")
    model = value.get("model", {})
    selection, metrics = value.get("selection", {}), value.get("metrics", {})
    decision, limits = value.get("decision", {}), value.get("limits", {})
    if (
        model.get("dynamics") != "one_shared_train_fitted_scalar_AR1"
        or selection.get("no_consumed_audit_reselection") is not True
        or metrics.get("own_unreported_is_not_a_shared_denominator") is not True
        or float(decision.get("minimum_relative_full_gain", -1)) != 0.15
        or float(decision.get("minimum_relative_common_unreported_gain", -1)) != 0.15
        or float(decision.get("minimum_native_rmse_reduction", -1)) != 0.05
        or float(decision.get("minimum_spatial_covariance_by_silence_interaction", -1)) != 0.05
        or decision.get("require_both_horizons_for_temporal_route") is not True
        or decision.get("spatial_route_requires_both_horizons") is not True
        or limits.get("consumed_source_root_cause_only") is not True
        or limits.get("node_shift_is_a_diagnostic_not_a_candidate") is not True
        or limits.get("no_link_radio_energy_role_learner_firmware_hardware_fresh_or_ui_claim") is not True
        or int(limits.get("maximum_matrix_rows", -1)) != 88
        or int(limits.get("numerical_threads", -1)) != 1
    ):
        raise ValueError("Intel attribution decision boundary changed")
    return value


def _indices(timestamps: np.ndarray, bounds: Sequence[str]) -> np.ndarray:
    start, stop = (np.datetime64(value, "ns") for value in bounds)
    result = np.flatnonzero((timestamps >= start) & (timestamps < stop))
    if len(result) < 3 or np.any(result[1:] != result[:-1] + 1):
        raise ValueError("Intel attribution interval is not contiguous")
    return result


def _gain(candidate: float, reference: float) -> float:
    if reference <= 0 or not all(map(math.isfinite, (candidate, reference))):
        raise ValueError("Intel attribution gain is invalid")
    return 1.0 - candidate / reference


def _paired_interval(candidate: Mapping[str, object], reference: Mapping[str, object]) -> list[float]:
    left, right = candidate["blocks"], reference["blocks"]
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or len(left) < 8:
        raise ValueError("Intel attribution block roster is invalid")
    generator = np.random.default_rng(20260904)
    samples = generator.integers(0, len(left), size=(4000, len(left)))
    gains = np.empty(len(samples), dtype=np.float64)
    for offset, roster in enumerate(samples):
        candidate_mse = sum(left[index]["sse"] for index in roster) / sum(
            left[index]["n"] for index in roster
        )
        reference_mse = sum(right[index]["sse"] for index in roster) / sum(
            right[index]["n"] for index in roster
        )
        gains[offset] = _gain(candidate_mse, reference_mse)
    return list(map(float, np.quantile(gains, (0.025, 0.975))))


def _arm_id(selector: str, decoder: str) -> str:
    return f"{selector}__{decoder}"


def _model(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    config: Mapping[str, object],
):
    model = config["model"]
    return fit_intel_event_model(
        values,
        observed,
        ranges["model_fit"],
        transform=str(config["task"]["transform"]),
        covariance_shrinkage=float(model["covariance_shrinkage"]),
        measurement_fraction=float(model["measurement_variance_fraction"]),
        minimum_variance=float(model["minimum_variance"]),
        minimum_pairs=int(model["minimum_pairs"]),
    )


def _run_rows(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    config: Mapping[str, object],
    *,
    minutes: int,
) -> dict[str, object]:
    model = _model(values, observed, ranges, config)
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(
        normalized, observed, ranges["trigger_fit"], model
    )
    budget = int(config["matrix"]["budget_count"])
    static = greedy_covariance_nodes(
        model.initial_covariance,
        model.measurement_variance,
        range(model.node_count),
        budget,
    )
    diagonal_static = greedy_covariance_nodes(
        np.diag(np.diag(model.initial_covariance)),
        model.measurement_variance,
        range(model.node_count),
        budget,
    )
    block_steps = max(8, int(round(240 / minutes)))
    phases: dict[str, dict[str, object]] = {}
    decoded_internal: dict[str, dict[str, object]] = {}
    for phase in ("mechanism_select", "consumed_audit"):
        traces = {
            selector: build_action_trace(
                normalized,
                observed,
                ranges[phase],
                model,
                calibration,
                (
                    diagonal_static
                    if selector == "static_diagonal_information_k4"
                    else static
                ),
                selector,
                budget_count=budget,
            )
            for selector in (*REFERENCE_SELECTORS, *EVENT_SELECTORS)
        }
        decoded = {}
        for selector in REFERENCE_SELECTORS:
            for decoder in REFERENCE_DECODERS:
                decoded[_arm_id(selector, decoder)] = decode_action_trace(
                    values, observed, model, traces[selector], decoder, block_steps=block_steps
                )
        for selector in EVENT_SELECTORS:
            for decoder in EVENT_DECODERS:
                decoded[_arm_id(selector, decoder)] = decode_action_trace(
                    values, observed, model, traces[selector], decoder, block_steps=block_steps
                )
        phases[phase] = {
            arm: row.summary for arm, row in decoded.items()
        }
        decoded_internal[phase] = decoded
    validation = decoded_internal["mechanism_select"]
    audit = decoded_internal["consumed_audit"]
    reference_arms = [
        _arm_id(selector, decoder)
        for selector in REFERENCE_SELECTORS for decoder in REFERENCE_DECODERS
    ]
    reference = min(
        reference_arms,
        key=lambda arm: (float(validation[arm].summary["full_mse"]), arm),
    )
    reference_reports = int(validation[reference].summary["steady_reports"])
    candidate_arms = [
        _arm_id(selector, decoder)
        for selector in EVENT_SELECTORS for decoder in EVENT_DECODERS
        if int(validation[_arm_id(selector, decoder)].summary["steady_reports"])
        <= reference_reports
    ]
    if not candidate_arms:
        raise RuntimeError("Intel attribution has no validation-feasible event arm")
    candidate = min(
        candidate_arms,
        key=lambda arm: (float(validation[arm].summary["full_mse"]), arm),
    )
    candidate_row, reference_row = audit[candidate], audit[reference]
    common = common_mask_comparison(
        candidate_row, reference_row, values, observed, model
    )
    interval = _paired_interval(candidate_row.summary, reference_row.summary)
    comparison = {
        "candidate": candidate,
        "reference": reference,
        "relative_full_gain": _gain(
            float(candidate_row.summary["full_mse"]),
            float(reference_row.summary["full_mse"]),
        ),
        "relative_own_unreported_gain_descriptive_only": _gain(
            float(candidate_row.summary["unreported_mse"]),
            float(reference_row.summary["unreported_mse"]),
        ),
        "native_rmse_reduction": (
            float(reference_row.summary["native_rmse"])
            - float(candidate_row.summary["native_rmse"])
        ),
        "local_anomaly_gain": _gain(
            float(candidate_row.summary["local_anomaly_mse"]),
            float(reference_row.summary["local_anomaly_mse"]),
        ),
        "paired_four_hour_gain_interval_95": interval,
        "report_ratio": (
            int(candidate_row.summary["steady_reports"])
            / max(int(reference_row.summary["steady_reports"]), 1)
        ),
        "common_masks": common,
    }
    diagonal_reference = min(
        (_arm_id(selector, "diagonal_received") for selector in REFERENCE_SELECTORS),
        key=lambda arm: (float(validation[arm].summary["full_mse"]), arm),
    )
    diagonal_reference_reports = int(validation[diagonal_reference].summary["steady_reports"])
    diagonal_event_candidates = tuple(
        _arm_id(selector, "diagonal_received")
        for selector in EVENT_SELECTORS
        if int(validation[_arm_id(selector, "diagonal_received")].summary["steady_reports"])
        <= diagonal_reference_reports
    )
    if not diagonal_event_candidates:
        raise RuntimeError("Intel attribution has no diagonal-report-budget-feasible event arm")
    diagonal_event = min(
        diagonal_event_candidates,
        key=lambda arm: (float(validation[arm].summary["full_mse"]), arm),
    )
    comparison["matched_diagonal_temporal_allocation"] = {
        "candidate": diagonal_event,
        "reference": diagonal_reference,
        "relative_full_gain": _gain(
            float(audit[diagonal_event].summary["full_mse"]),
            float(audit[diagonal_reference].summary["full_mse"]),
        ),
        "native_rmse_reduction": (
            float(audit[diagonal_reference].summary["native_rmse"])
            - float(audit[diagonal_event].summary["native_rmse"])
        ),
    }
    reference_decoder_effects = {
        selector: _gain(
            float(audit[_arm_id(selector, "full_received")].summary["full_mse"]),
            float(audit[_arm_id(selector, "diagonal_received")].summary["full_mse"]),
        )
        for selector in REFERENCE_SELECTORS
    }
    interactions = {}
    for selector in EVENT_SELECTORS:
        full_silence = audit[_arm_id(selector, "full_silence")].summary
        diagonal_silence = audit[_arm_id(selector, "diagonal_silence")].summary
        full_received = audit[_arm_id(selector, "full_received")].summary
        diagonal_received = audit[_arm_id(selector, "diagonal_received")].summary
        interactions[selector] = {
            "spatial_covariance_with_silence_gain": _gain(
                float(full_silence["full_mse"]), float(diagonal_silence["full_mse"])
            ),
            "spatial_covariance_without_silence_gain": _gain(
                float(full_received["full_mse"]), float(diagonal_received["full_mse"])
            ),
            "informative_silence_with_full_covariance_gain": _gain(
                float(full_silence["full_mse"]), float(full_received["full_mse"])
            ),
            "informative_silence_with_diagonal_gain": _gain(
                float(diagonal_silence["full_mse"]), float(diagonal_received["full_mse"])
            ),
            "all_four_rows_share_actions": len({
                full_silence["action_sha256"],
                diagonal_silence["action_sha256"],
                full_received["action_sha256"],
                diagonal_received["action_sha256"],
            }) == 1,
        }
    spatial_selector = min(
        EVENT_SELECTORS,
        key=lambda selector: (
            float(validation[_arm_id(selector, "full_silence")].summary["full_mse"]),
            selector,
        ),
    )
    decision = config["decision"]
    checks = {
        "full_gain": comparison["relative_full_gain"] >= float(decision["minimum_relative_full_gain"]),
        "common_unreported_gain": (
            common["intersection_unreported"]["relative_gain"]
            >= float(decision["minimum_relative_common_unreported_gain"])
        ),
        "native_effect": comparison["native_rmse_reduction"] >= float(decision["minimum_native_rmse_reduction"]),
        "positive_paired_interval": interval[0] > 0,
        "report_budget": comparison["report_ratio"] <= 1.0,
        "same_full_denominator": len({
            int(row.summary["denominators"]["full"]) for row in audit.values()
        }) == 1,
        "same_sensing": len({int(row.summary["sensing_ops"]) for row in audit.values()}) == 1,
        "same_actions_across_each_decoder_family": all(
            len({
                audit[_arm_id(selector, decoder)].summary["action_sha256"]
                for decoder in (
                    EVENT_DECODERS if selector in EVENT_SELECTORS else REFERENCE_DECODERS
                )
            }) == 1
            for selector in (*REFERENCE_SELECTORS, *EVENT_SELECTORS)
        ),
    }
    spatial_gain = interactions[spatial_selector]["spatial_covariance_with_silence_gain"]
    return {
        "model": {
            "alpha": model.alpha,
            "bias": model.bias,
            "transform_mean": model.transform_mean,
            "transform_scale": model.transform_scale,
            "fit_pairs": model.fit_pairs,
            "full_covariance_static_nodes": list(static),
            "diagonal_covariance_static_nodes": list(diagonal_static),
            "trigger_thresholds": {
                str(rate): threshold for rate, threshold in calibration.thresholds.items()
            },
        },
        "validation_arms": phases["mechanism_select"],
        "audit_arms": phases["consumed_audit"],
        "selection": {"candidate": candidate, "reference": reference},
        "comparison": comparison,
        "reference_full_vs_diagonal_decoder_gains": reference_decoder_effects,
        "event_factorial_interactions": interactions,
        "spatial_interaction_selector": spatial_selector,
        "spatial_interaction_gain": spatial_gain,
        "temporal_route_checks": checks,
        "passes_temporal_route": all(checks.values()),
        "passes_spatial_interaction": (
            spatial_gain
            >= float(decision["minimum_spatial_covariance_by_silence_interaction"])
        ),
    }


def run_intel_event_attribution_frontier(
    readings: pd.DataFrame,
    config: Mapping[str, object],
) -> dict:
    """Run native and de-synchronized controls for both supported horizons."""

    source, task = config["source"], config["task"]
    expected_nodes = tuple(task["expected_node_roster"])
    overall_start, overall_stop = source["model_fit"][0], source["consumed_audit"][1]
    cells = []
    for minutes in task["bin_minutes"]:
        values, mask, timestamps, node_names, channels, metadata = build_wall_clock_node_tensor(
            readings,
            channels=(task["channel"],),
            bin_minutes=int(minutes),
            plausibility_bounds={task["channel"]: tuple(task["plausible_range"])},
            node_ids=tuple(map(int, expected_nodes)),
            start=overall_start,
            end=overall_stop,
        )
        if set(node_names) != set(expected_nodes) or tuple(channels) != (task["channel"],):
            raise ValueError("Intel attribution node/channel roster changed")
        node_order = np.asarray([node_names.index(node) for node in expected_nodes], dtype=np.int64)
        scalar_values = values[:, node_order, 0]
        scalar_mask = mask[:, node_order, 0].astype(bool)
        ranges = {key: _indices(timestamps, source[key]) for key in RANGE_KEYS}
        controls = {
            "native": (scalar_values, scalar_mask, tuple(0 for _ in expected_nodes)),
        }
        shifted_values, shifted_mask, offsets = phasewise_node_circular_shift(
            scalar_values,
            scalar_mask,
            tuple(ranges[key] for key in RANGE_KEYS),
            steps_per_day=int(round(1440 / int(minutes))),
        )
        controls["phasewise_node_circular_shift"] = (
            shifted_values, shifted_mask, offsets
        )
        for control, (controlled_values, controlled_mask, control_offsets) in controls.items():
            cells.append({
                "data_control": control,
                "bin_minutes": int(minutes),
                "node_shift_offsets": list(control_offsets),
                "clock_metadata": metadata,
                **_run_rows(
                    controlled_values,
                    controlled_mask,
                    ranges,
                    config,
                    minutes=int(minutes),
                ),
            })
    native = [row for row in cells if row["data_control"] == "native"]
    temporal_pass = all(row["passes_temporal_route"] for row in native)
    spatial_pass = all(row["passes_spatial_interaction"] for row in native)
    if temporal_pass and spatial_pass:
        decision = "INTEL_EVENT_TEMPORAL_AND_SPATIAL_INTERACTION_SUPPORTED_CONSUMED"
    elif temporal_pass:
        decision = "INTEL_EVENT_TEMPORAL_ALLOCATION_SUPPORTED_SPATIAL_ROUTE_REWORK"
    else:
        decision = "INTEL_EVENT_MATCHED_DECODER_ROUTE_REQUIRES_REWORK"
    return {
        "schema": "autorole.intel_event_selector_decoder_attribution_result.v1",
        "decision": decision,
        "cells": cells,
        "native_horizons_passing_temporal": sum(row["passes_temporal_route"] for row in native),
        "native_horizons_passing_spatial_interaction": sum(
            row["passes_spatial_interaction"] for row in native
        ),
        "boundaries": {
            "all_decoders_use_frozen_shared_action_traces": True,
            "own_unreported_metrics_are_descriptive_not_shared_denominators": True,
            "node_shift_preserves_each_declared_phase_but_breaks_synchronous_alignment": True,
            "clock_task_horizon_trigger_and_decoder_changed_together_from_legacy_o2": True,
            "no_link_radio_energy_role_learner_firmware_hardware_fresh_or_ui_claim": True,
        },
    }


__all__ = [
    "DEFAULT_CONFIG",
    "load_intel_event_attribution_config",
    "run_intel_event_attribution_frontier",
]
