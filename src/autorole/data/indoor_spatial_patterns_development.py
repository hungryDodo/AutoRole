"""Bounded fit-to-validation matrix for Indoor Spatial Patterns reporting."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_patterns_loader import (
    DEFAULT_DATA_ROOT,
    POSITIONS_M,
    load_development_campaign,
)
from autorole.data.indoor_spatial_patterns_matrix_config import (
    DEFAULT_CONFIG,
    EVENT_DECODERS,
    EXPECTED_VIEWS,
    REFERENCE_DECODERS,
    load_development_matrix_config,
    sha256_path,
)
from autorole.data.indoor_spatial_patterns_reporting import (
    EVENT_SELECTORS,
    REFERENCE_SELECTORS,
    ActionTrace,
    DecodeResult,
    FieldModel,
    bin_field,
    build_action_trace,
    calibrate_event_threshold,
    common_unreported_comparison,
    decode_action_trace,
    fit_field_model,
    geometry_kcenter_nodes,
    information_nodes,
)


def _segments(length: int) -> dict[str, slice]:
    halfway = int(math.floor(length * 0.5))
    three_quarters = int(math.floor(length * 0.75))
    if halfway < 100 or three_quarters - halfway < 100 or length - three_quarters < 100:
        raise ValueError("Indoor fit campaign is too short for frozen chronological segments")
    return {
        "model": slice(0, halfway),
        "trigger": slice(halfway, three_quarters),
        "arm_selection": slice(three_quarters, length),
    }


def _thresholds(
    values: np.ndarray,
    model: FieldModel,
    *,
    target_rate: float,
    maximum_silence_steps: int,
) -> dict[str, dict[str, float | int | None]]:
    output: dict[str, dict[str, float | int | None]] = {}
    for selector in EVENT_SELECTORS:
        maximum = maximum_silence_steps if selector == "model_innovation_heartbeat" else None
        threshold, achieved = calibrate_event_threshold(
            values,
            model,
            selector,
            target_rate=target_rate,
            maximum_silence_steps=maximum,
        )
        output[selector] = {
            "threshold": threshold,
            "fit_report_rate": achieved,
            "maximum_silence_steps": maximum,
        }
    return output


def _traces(
    values: np.ndarray,
    model: FieldModel,
    thresholds: Mapping[str, Mapping[str, float | int | None]],
    geometry_nodes: tuple[int, ...],
    information_static_nodes: tuple[int, ...],
) -> dict[str, ActionTrace]:
    traces = {
        "periodic_round_robin": build_action_trace(values, model, "periodic_round_robin"),
        "geometry_static": build_action_trace(
            values, model, "geometry_static", static_nodes=geometry_nodes
        ),
        "information_static": build_action_trace(
            values, model, "information_static", static_nodes=information_static_nodes
        ),
    }
    for selector in EVENT_SELECTORS:
        parameters = thresholds[selector]
        traces[selector] = build_action_trace(
            values,
            model,
            selector,
            threshold=float(parameters["threshold"]),
            maximum_silence_steps=(
                None
                if parameters["maximum_silence_steps"] is None
                else int(parameters["maximum_silence_steps"])
            ),
        )
    return traces


def _decode_matrix(
    values: np.ndarray,
    model: FieldModel,
    traces: Mapping[str, ActionTrace],
    *,
    block_steps: int,
) -> dict[str, DecodeResult]:
    output: dict[str, DecodeResult] = {}
    for selector in REFERENCE_SELECTORS:
        for decoder in REFERENCE_DECODERS:
            output[f"{selector}__{decoder}"] = decode_action_trace(
                values, model, traces[selector], decoder, block_steps=block_steps
            )
    for selector in EVENT_SELECTORS:
        for decoder in EVENT_DECODERS:
            output[f"{selector}__{decoder}"] = decode_action_trace(
                values, model, traces[selector], decoder, block_steps=block_steps
            )
    if len(output) != 15:
        raise RuntimeError("Indoor decoded matrix cardinality changed")
    return output


def _select(
    decoded: Mapping[str, DecodeResult],
) -> tuple[str, str, tuple[str, ...]]:
    references = [
        name
        for name in decoded
        if name.split("__", 1)[0] in {"periodic_round_robin", "geometry_static"}
    ]
    reference = min(
        references, key=lambda name: (float(decoded[name].summary["full_mse"]), name)
    )
    maximum_reports = int(decoded[reference].summary["steady_reports"])
    event_arms = [
        name
        for name in decoded
        if name.split("__", 1)[0] in EVENT_SELECTORS
    ]
    candidates = tuple(
        name
        for name in event_arms
        if int(decoded[name].summary["steady_reports"]) <= maximum_reports
    )
    # A missing feasible arm is a scientific negative result, not an execution
    # failure.  Retain the best task-only event arm for diagnosis while the
    # explicit feasibility check below keeps the gate fail-closed.
    selection_pool = candidates if candidates else tuple(event_arms)
    candidate = min(
        selection_pool,
        key=lambda name: (float(decoded[name].summary["full_mse"]), name),
    )
    return candidate, reference, candidates


def _paired_interval(
    candidate: Mapping[str, object], reference: Mapping[str, object]
) -> list[float]:
    left, right = candidate["blocks"], reference["blocks"]
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or len(left) < 8:
        raise ValueError("Indoor paired block roster is invalid")
    generator = np.random.default_rng(20260904)
    rosters = generator.integers(0, len(left), size=(4000, len(left)))
    gains = np.empty(len(rosters), dtype=np.float64)
    for index, roster in enumerate(rosters):
        candidate_mse = sum(left[item]["sse"] for item in roster) / sum(
            left[item]["n"] for item in roster
        )
        reference_mse = sum(right[item]["sse"] for item in roster) / sum(
            right[item]["n"] for item in roster
        )
        gains[index] = 1.0 - candidate_mse / reference_mse
    return [float(value) for value in np.quantile(gains, (0.025, 0.975))]


def _detailed(
    values: np.ndarray,
    model: FieldModel,
    traces: Mapping[str, ActionTrace],
    name: str,
    *,
    block_steps: int,
) -> DecodeResult:
    selector, decoder = name.split("__", 1)
    return decode_action_trace(
        values,
        model,
        traces[selector],
        decoder,
        block_steps=block_steps,
        retain_squared_error=True,
    )


def _comparison(
    values: np.ndarray,
    model: FieldModel,
    traces: Mapping[str, ActionTrace],
    candidate_name: str,
    reference_name: str,
    decoded: Mapping[str, DecodeResult],
    *,
    fit_selection_budget_feasible: bool,
    block_steps: int,
    minimum_full_gain: float,
    minimum_common_gain: float,
) -> dict[str, object]:
    candidate = decoded[candidate_name].summary
    reference = decoded[reference_name].summary
    candidate_detail = _detailed(
        values, model, traces, candidate_name, block_steps=block_steps
    )
    reference_detail = _detailed(
        values, model, traces, reference_name, block_steps=block_steps
    )
    common = common_unreported_comparison(
        candidate_detail,
        reference_detail,
        traces[candidate_name.split("__", 1)[0]],
        traces[reference_name.split("__", 1)[0]],
    )
    full_gain = 1.0 - float(candidate["full_mse"]) / float(reference["full_mse"])
    interval = _paired_interval(candidate, reference)
    checks = {
        "fit_selection_budget_feasible": fit_selection_budget_feasible,
        "full_gain_at_least_15_percent": full_gain >= minimum_full_gain,
        "common_unreported_gain_at_least_15_percent": (
            float(common["relative_gain"]) >= minimum_common_gain
        ),
        "paired_interval_lower_bound_positive": interval[0] > 0,
        "candidate_reports_not_greater": (
            int(candidate["steady_reports"]) <= int(reference["steady_reports"])
        ),
        "same_full_denominator": int(candidate["full_n"]) == int(reference["full_n"]),
    }
    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "full_gain": full_gain,
        "full_mse_candidate": candidate["full_mse"],
        "full_mse_reference": reference["full_mse"],
        "common_unreported": common,
        "paired_24_hour_block_gain_interval_95": interval,
        "report_ratio": int(candidate["steady_reports"]) / int(reference["steady_reports"]),
        "scheduled_receive_opportunity_ratio": (
            int(candidate["scheduled_receive_opportunities"])
            / int(reference["scheduled_receive_opportunities"])
        ),
        "checks": checks,
        "passes": all(checks.values()),
    }


def _phasewise_time_shift(values: np.ndarray, block_steps: int) -> np.ndarray:
    output = np.empty_like(values)
    for start in range(0, len(values), block_steps):
        stop = min(start + block_steps, len(values))
        block = values[start:stop]
        for node in range(values.shape[1]):
            shift = ((node + 1) * 17) % len(block)
            output[start:stop, node] = np.roll(block[:, node], shift)
    return output


def _node_remap(values: np.ndarray) -> np.ndarray:
    permutation = np.asarray((7, 2, 11, 0, 9, 4, 12, 5, 1, 10, 3, 8, 6), dtype=np.int64)
    return values[:, permutation]


def _control_pair(
    values: np.ndarray,
    model: FieldModel,
    thresholds: Mapping[str, Mapping[str, float | int | None]],
    geometry_nodes: tuple[int, ...],
    information_static_nodes: tuple[int, ...],
    candidate_name: str,
    reference_name: str,
    *,
    block_steps: int,
) -> dict[str, object]:
    traces = _traces(values, model, thresholds, geometry_nodes, information_static_nodes)
    rows = {}
    for name in (candidate_name, reference_name):
        selector, decoder = name.split("__", 1)
        rows[name] = decode_action_trace(
            values, model, traces[selector], decoder, block_steps=block_steps
        ).summary
    return {
        "candidate_mse": rows[candidate_name]["full_mse"],
        "reference_mse": rows[reference_name]["full_mse"],
        "relative_gain": 1.0
        - float(rows[candidate_name]["full_mse"]) / float(rows[reference_name]["full_mse"]),
        "candidate_reports": rows[candidate_name]["steady_reports"],
        "reference_reports": rows[reference_name]["steady_reports"],
    }


def run_development_view(
    fit_native: np.ndarray,
    validation_native: np.ndarray,
    positions: np.ndarray,
    config: Mapping[str, object],
    view_name: str,
) -> dict[str, object]:
    view = EXPECTED_VIEWS[view_name]
    width = int(view["native_rows_per_bin"])
    fit = bin_field(fit_native, width)
    validation = bin_field(validation_native, width)
    segments = _segments(len(fit))
    fit_config = config["fit"]
    model = fit_field_model(
        fit[segments["model"]],
        covariance_shrinkage=float(fit_config["covariance_shrinkage"]),
        minimum_variance=float(fit_config["minimum_variance"]),
    )
    thresholds = _thresholds(
        fit[segments["trigger"]],
        model,
        target_rate=float(config["matrix"]["target_report_rate"]),
        maximum_silence_steps=int(view["maximum_silence_bins"]),
    )
    geometry_nodes = geometry_kcenter_nodes(positions, 3)
    information_static_nodes = information_nodes(model, 3)
    block_steps = int(round(86400 / (width * int(config["task"]["native_period_seconds"]))))

    selection_values = fit[segments["arm_selection"]]
    selection_traces = _traces(
        selection_values, model, thresholds, geometry_nodes, information_static_nodes
    )
    selection_rows = _decode_matrix(
        selection_values, model, selection_traces, block_steps=block_steps
    )
    candidate, reference, feasible_candidates = _select(selection_rows)

    validation_traces = _traces(
        validation, model, thresholds, geometry_nodes, information_static_nodes
    )
    validation_rows = _decode_matrix(
        validation, model, validation_traces, block_steps=block_steps
    )
    decision = config["decision"]
    comparison = _comparison(
        validation,
        model,
        validation_traces,
        candidate,
        reference,
        validation_rows,
        fit_selection_budget_feasible=bool(feasible_candidates),
        block_steps=block_steps,
        minimum_full_gain=float(decision["minimum_full_field_gain"]),
        minimum_common_gain=float(decision["minimum_common_unreported_gain"]),
    )
    controls = {
        "independent_node_circular_time_shift": _control_pair(
            _phasewise_time_shift(validation, block_steps),
            model,
            thresholds,
            geometry_nodes,
            information_static_nodes,
            candidate,
            reference,
            block_steps=block_steps,
        ),
        "fixed_node_value_remap": _control_pair(
            _node_remap(validation),
            model,
            thresholds,
            geometry_nodes,
            information_static_nodes,
            candidate,
            reference,
            block_steps=block_steps,
        ),
    }
    return {
        "view": view_name,
        "native_rows_per_bin": width,
        "fit_complete_bins": len(fit),
        "validation_complete_bins": len(validation),
        "discarded_fit_native_rows": len(fit_native) - len(fit) * width,
        "discarded_validation_native_rows": len(validation_native) - len(validation) * width,
        "segments": {
            name: [window.start or 0, window.stop or len(fit)]
            for name, window in segments.items()
        },
        "model": {
            "mean": model.mean.tolist(),
            "alpha": model.alpha.tolist(),
            "initial_covariance": model.initial_covariance.tolist(),
            "process_covariance": model.process_covariance.tolist(),
            "measurement_variance": model.measurement_variance.tolist(),
        },
        "thresholds": thresholds,
        "geometry_static_nodes_zero_based": list(geometry_nodes),
        "information_static_nodes_zero_based": list(information_static_nodes),
        "fit_selection": {
            "candidate": candidate,
            "reference": reference,
            "candidate_budget_feasible": bool(feasible_candidates),
            "budget_feasible_event_arms": list(feasible_candidates),
            "candidate_is_task_only_diagnostic_when_infeasible": not bool(
                feasible_candidates
            ),
            "rows": {name: row.summary for name, row in selection_rows.items()},
        },
        "validation": {
            "rows": {name: row.summary for name, row in validation_rows.items()},
            "comparison": comparison,
            "root_cause_controls": controls,
        },
    }


def run_development_matrix(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_development_matrix_config(config_path)
    fit = load_development_campaign("Sample00", root=data_root)
    validation = load_development_campaign("Sample01", root=data_root)
    if fit.location != "LAB1" or validation.location != "LAB1":
        raise ValueError("Indoor development campaigns are not the frozen LAB1 pair")
    views = {
        name: run_development_view(
            fit.temperature_c,
            validation.temperature_c,
            POSITIONS_M["LAB1"],
            config,
            name,
        )
        for name in EXPECTED_VIEWS
    }
    passes = all(view["validation"]["comparison"]["passes"] for view in views.values())
    return {
        "schema": "autorole.indoor_spatial_patterns_development_matrix_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "source_boundary_sha256": config["source"]["boundary_sha256"],
        "fit_campaign": "Sample00",
        "validation_campaign": "Sample01",
        "held_deployment_opened": False,
        "views": views,
        "passes_development_gate": passes,
        "decision": "OPEN_HELD_ONCE" if passes else "REWORK_OR_CLOSE_WITHOUT_HELD",
        "claim_boundary": config["claim_boundary"],
    }


__all__ = ["run_development_matrix", "run_development_view"]
