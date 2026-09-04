"""Parallel leak-versus-hidden-sensor-fault opportunity diagnostic for BattLeDIM."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData
from autorole.data.battledim_joint_fault_config import (
    CAUSAL_DIAGNOSTICS,
    FAULT_FAMILIES,
    MECHANISMS,
    PRIVILEGED_DIAGNOSTICS,
    REPORT_LIMITED,
)
from autorole.data.battledim_joint_fault_metrics import (
    FaultCase,
    FaultInterval,
    SignalTrace,
    evaluate_trace,
    leak_onset_mask,
    select_operating_point,
)


@dataclass(frozen=True)
class FaultModels:
    season_steps: int
    local_center: np.ndarray
    local_scale: np.ndarray
    pairwise_center: np.ndarray
    pairwise_scale: np.ndarray
    pairwise_intercept: np.ndarray
    pairwise_slope: np.ndarray
    hydraulic_peers: np.ndarray
    predictive_peers: np.ndarray


def _robust_location_scale(values: np.ndarray, minimum: float) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = np.maximum(
        np.median(np.abs(values - center[None, ...]), axis=0) * 1.4826,
        minimum,
    )
    return center, scale


def fit_fault_models(data: BattLeDIMData, config: Mapping[str, Any]) -> FaultModels:
    pressure = np.asarray(data.sensors.x[:, :, 0], dtype=np.float64)
    split, fault, mechanism = config["split"], config["fault_tapes"], config["mechanisms"]
    clean_start = int(split["clean_model_fit_start_step"])
    clean_stop = int(split["clean_model_fit_stop_step"])
    season = int(fault["season_steps"])
    minimum = float(fault["minimum_scale_m"])
    if clean_start != 0 or not season < clean_stop or not np.all(np.isfinite(pressure)):
        raise ValueError("BattLeDIM joint-fault clean fit is invalid")
    seasonal = pressure[season:clean_stop] - pressure[: clean_stop - season]
    local_center, local_scale = _robust_location_scale(seasonal, minimum)
    clean = pressure[:clean_stop]
    mean = np.mean(clean, axis=0)
    centered = clean - mean
    covariance_sum = centered.T @ centered
    denominator = np.diag(covariance_sum)
    if np.any(denominator <= 0.0):
        raise ValueError("BattLeDIM joint-fault clean reporter is constant")
    slope = covariance_sum / denominator[None, :]
    intercept = mean[:, None] - slope * mean[None, :]
    residual = clean[:, :, None] - (
        intercept[None, :, :] + slope[None, :, :] * clean[:, None, :]
    )
    pairwise_center, pairwise_scale = _robust_location_scale(residual, minimum)
    nodes = pressure.shape[1]
    diagonal = np.arange(nodes)
    pairwise_scale[diagonal, diagonal] = np.inf
    hops = np.asarray(data.sensor_hop_distances, dtype=np.float64)
    if hops.shape != (nodes, nodes) or np.any(hops < 0.0):
        raise ValueError("BattLeDIM hydraulic sensor distances changed")
    count = int(mechanism["hydraulic_neighbors_per_target"])
    hydraulic_rank = hops + np.eye(nodes) * (float(np.max(hops)) + 1.0)
    hydraulic = np.argsort(hydraulic_rank, axis=1, kind="stable")[:, :count]
    predictive = np.argsort(pairwise_scale, axis=1, kind="stable")[:, :count]
    return FaultModels(
        season,
        local_center,
        local_scale,
        pairwise_center,
        pairwise_scale,
        intercept,
        slope,
        hydraulic.astype(np.int16),
        predictive.astype(np.int16),
    )


def _fault_digest(
    corrupt: np.ndarray, labels: np.ndarray, intervals: Sequence[FaultInterval]
) -> str:
    digest = hashlib.sha256()
    for array in (corrupt, labels):
        canonical = np.ascontiguousarray(array)
        digest.update(str(canonical.dtype).encode())
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    digest.update(
        json.dumps(
            [row.__dict__ for row in intervals],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    return digest.hexdigest()


def build_fault_case(
    pressure: np.ndarray,
    models: FaultModels,
    spec: Mapping[str, Any],
    *,
    partition_start: int,
    partition_stop: int,
    duration_steps: int,
    recovery_steps: int,
    prefix_steps: int,
    suffix_steps: int,
) -> FaultCase:
    values = np.asarray(pressure, dtype=np.float64)
    nodes = values.shape[1]
    seed = int(spec["seed"])
    severity = float(spec["severity_train_scale"])
    first = partition_start + prefix_steps
    last = partition_stop - suffix_steps - duration_steps - recovery_steps
    if values.ndim != 2 or first >= last or nodes < 4:
        raise ValueError("BattLeDIM joint-fault tape bounds are invalid")
    starts = np.linspace(first, last, nodes, dtype=np.int64)
    if np.any(np.diff(starts) < duration_steps + recovery_steps):
        raise ValueError("BattLeDIM joint-fault intervals overlap")
    rng = np.random.default_rng(seed)
    node_order = rng.permutation(nodes)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=nodes)
    family_offset = seed % len(FAULT_FAMILIES)
    corrupt = values.copy()
    labels = np.zeros((partition_stop - partition_start, nodes), dtype=bool)
    intervals: list[FaultInterval] = []
    for ordinal, (node_value, start_value) in enumerate(
        zip(node_order.tolist(), starts.tolist(), strict=True)
    ):
        node, start = int(node_value), int(start_value)
        stop = start + duration_steps
        recovery_stop = stop + recovery_steps
        family = FAULT_FAMILIES[(ordinal + family_offset) % len(FAULT_FAMILIES)]
        magnitude = severity * float(models.local_scale[node])
        sign = float(signs[ordinal])
        if family == "bias":
            corrupt[start:stop, node] += sign * magnitude
        elif family == "drift":
            corrupt[start:stop, node] += sign * np.linspace(
                0.2 * magnitude, magnitude, duration_steps
            )
        elif family == "stuck":
            corrupt[start:stop, node] = corrupt[start, node]
        else:  # pragma: no cover - fixed config guards this
            raise AssertionError(family)
        labels[start - partition_start : stop - partition_start, node] = True
        intervals.append(
            FaultInterval(node, family, start, stop, recovery_stop, sign * magnitude)
        )
    if not np.all(np.isfinite(corrupt)):
        raise ValueError("BattLeDIM joint-fault tape is non-finite")
    corrupt.setflags(write=False)
    labels.setflags(write=False)
    interval_tuple = tuple(intervals)
    return FaultCase(
        str(spec["case_id"]),
        seed,
        severity,
        partition_start,
        partition_stop,
        corrupt,
        labels,
        interval_tuple,
        _fault_digest(corrupt[partition_start:partition_stop], labels, interval_tuple),
    )


def _local_scores(case: FaultCase, models: FaultModels) -> np.ndarray:
    start, stop, season = case.partition_start, case.partition_stop, models.season_steps
    difference = (
        case.corrupt_pressure[start:stop]
        - case.corrupt_pressure[start - season : stop - season]
    )
    return np.abs((difference - models.local_center[None, :]) / models.local_scale[None, :])


def _target_score(
    pressure: np.ndarray,
    step: int,
    target: int,
    peers: np.ndarray,
    models: FaultModels,
    *,
    peer_step: int | None = None,
) -> float:
    use_step = step if peer_step is None else peer_step
    return float(
        _target_score_rows(
            pressure,
            np.asarray([step], dtype=np.int64),
            target,
            peers,
            models,
            peer_steps=np.asarray([use_step], dtype=np.int64),
        )[0]
    )


def _target_score_rows(
    pressure: np.ndarray,
    steps: np.ndarray,
    target: int,
    peers: np.ndarray,
    models: FaultModels,
    *,
    peer_steps: np.ndarray | None = None,
) -> np.ndarray:
    target_steps = np.asarray(steps, dtype=np.int64)
    source_steps = target_steps if peer_steps is None else np.asarray(peer_steps, dtype=np.int64)
    prediction = models.pairwise_intercept[target, peers][None, :] + (
        models.pairwise_slope[target, peers][None, :]
        * pressure[source_steps[:, None], peers[None, :]]
    )
    residual = pressure[target_steps, target, None] - prediction
    standardized = np.abs(
        (residual - models.pairwise_center[target, peers][None, :])
        / models.pairwise_scale[target, peers][None, :]
    )
    return np.median(standardized, axis=1)


def mechanism_trace(
    case: FaultCase,
    models: FaultModels,
    mechanism: str,
    static_reporters: Sequence[int],
) -> SignalTrace:
    if mechanism not in MECHANISMS:
        raise ValueError(f"unsupported BattLeDIM joint-fault mechanism: {mechanism}")
    start, stop = case.partition_start, case.partition_stop
    steps, nodes = stop - start, case.labels.shape[1]
    scores = np.zeros((steps, nodes), dtype=np.float64)
    observed = np.zeros((steps, nodes), dtype=bool)
    pressure = case.corrupt_pressure
    if mechanism == "exact_current_fault_label":
        scores[:] = case.labels.astype(np.float64)
        observed[:] = True
        return SignalTrace(scores, observed, 0, 0)
    if mechanism == "all_node_local_temporal":
        scores[:] = _local_scores(case, models)
        observed[:] = True
        return SignalTrace(scores, observed, nodes * steps, 0)
    if mechanism in {"all_node_lag1_hydraulic", "all_node_current_hydraulic"}:
        lag = mechanism == "all_node_lag1_hydraulic"
        step_rows = np.arange(start, stop, dtype=np.int64)
        peer_rows = step_rows - 1 if lag else step_rows
        for node in range(nodes):
            scores[:, node] = _target_score_rows(
                pressure,
                step_rows,
                node,
                models.hydraulic_peers[node],
                models,
                peer_steps=peer_rows,
            )
        observed[:] = True
        return SignalTrace(scores, observed, nodes * steps, 3 * nodes * steps)
    static = np.asarray(static_reporters, dtype=np.int64)
    if static.shape != (4,) or len(set(static.tolist())) != 4:
        raise ValueError("BattLeDIM joint-fault static reporters changed")
    if mechanism == "static_k4":
        step_rows = np.arange(start, stop, dtype=np.int64)
        for target in static:
            peers = static[static != target]
            scores[:, target] = _target_score_rows(
                pressure, step_rows, int(target), peers, models
            )
            observed[:, target] = True
        return SignalTrace(scores, observed, steps * 4, steps * 12)
    all_ordinals = np.arange(steps, dtype=np.int64)
    for target in range(nodes):
        ordinals = np.arange(target, steps, nodes, dtype=np.int64)
        absolute_steps = start + ordinals
        peers = (
            models.hydraulic_peers[target]
            if mechanism == "hydraulic_probe_cycle_k4"
            else models.predictive_peers[target]
        )
        values = _target_score_rows(
            pressure, absolute_steps, target, peers, models
        )
        observed[ordinals, target] = True
        held_index = np.searchsorted(ordinals, all_ordinals, side="right") - 1
        available = held_index >= 0
        scores[available, target] = values[held_index[available]]
    return SignalTrace(scores, observed, steps * 4, steps * 3)


def run_joint_fault_signal_matrix(
    data: BattLeDIMData, config: Mapping[str, Any]
) -> dict[str, Any]:
    pressure = np.asarray(data.sensors.x[:, :, 0], dtype=np.float64)
    models = fit_fault_models(data, config)
    split, fault = config["split"], config["fault_tapes"]
    tape_kwargs = {
        "duration_steps": int(fault["duration_steps"]),
        "recovery_steps": int(fault["recovery_steps"]),
        "prefix_steps": int(fault["interval_prefix_steps"]),
        "suffix_steps": int(fault["interval_suffix_steps"]),
    }
    fit_cases = [
        build_fault_case(
            pressure,
            models,
            row,
            partition_start=int(split["fit_start_step"]),
            partition_stop=int(split["fit_stop_step"]),
            **tape_kwargs,
        )
        for row in fault["fit_cases"]
    ]
    validation_cases = [
        build_fault_case(
            pressure,
            models,
            row,
            partition_start=int(split["validation_start_step"]),
            partition_stop=int(split["validation_stop_step"]),
            **tape_kwargs,
        )
        for row in fault["validation_cases"]
    ]
    static = config["mechanisms"]["fit_static_reporters"]
    fit_selection, complete_fit_grid, validation_rows = [], [], []
    for mechanism in MECHANISMS:
        fit_traces = [mechanism_trace(case, models, mechanism, static) for case in fit_cases]
        if mechanism == "exact_current_fault_label":
            selected = {
                "grid_index": -1,
                "threshold_quantile": None,
                "threshold": 0.5,
                "positive_observations_required": 1,
                "interval_recall": 1.0,
                "mean_censored_detection_delay_steps": 0.0,
                "false_positive_observation_rate": 0.0,
                "fit_false_positive_cap_met": True,
            }
            grid_rows: list[dict[str, Any]] = []
        else:
            selected, grid_rows = select_operating_point(
                fit_cases, fit_traces, data, config
            )
        fit_selection.append({"mechanism": mechanism, **selected})
        complete_fit_grid.append({"mechanism": mechanism, "rows": grid_rows})
        for case in validation_cases:
            trace = mechanism_trace(case, models, mechanism, static)
            summary = evaluate_trace(
                case,
                trace,
                threshold=float(selected["threshold"]),
                persistence=int(selected["positive_observations_required"]),
                leak_onset_mask=leak_onset_mask(
                    data,
                    case.partition_start,
                    case.partition_stop,
                    int(config["metrics"]["process_onset_window_steps"]),
                ),
            )
            validation_rows.append(
                {
                    "mechanism": mechanism,
                    "report_limited": mechanism in REPORT_LIMITED,
                    "causal_diagnostic": mechanism in CAUSAL_DIAGNOSTICS,
                    "privileged_diagnostic": mechanism in PRIVILEGED_DIAGNOSTICS,
                    **summary,
                }
            )
    aggregate_rows = []
    decision_config = config["decision"]
    for mechanism in MECHANISMS:
        rows = [row for row in validation_rows if row["mechanism"] == mechanism]
        probe_passes = sum(
            row["full_node_step_score_auprc"]
            >= float(decision_config["bounded_probe_minimum_auprc"])
            and row["interval_recall"]
            >= float(decision_config["bounded_probe_minimum_interval_recall"])
            and row["false_positive_observation_rate"]
            <= float(decision_config["require_false_positive_observation_rate_at_most"])
            for row in rows
        )
        aggregate_rows.append(
            {
                "mechanism": mechanism,
                "cases": len(rows),
                "mean_full_node_step_score_auprc": float(
                    np.mean([row["full_node_step_score_auprc"] for row in rows])
                ),
                "mean_observed_sample_auprc": float(
                    np.mean([row["observed_sample_auprc"] for row in rows])
                ),
                "mean_interval_recall": float(np.mean([row["interval_recall"] for row in rows])),
                "mean_censored_detection_delay_steps": float(
                    np.mean([row["mean_censored_detection_delay_steps"] for row in rows])
                ),
                "mean_false_positive_observation_rate": float(
                    np.mean([row["false_positive_observation_rate"] for row in rows])
                ),
                "validation_cases_passing_probe_gate": int(probe_passes),
                "sample_reports_per_case": int(rows[0]["sample_reports"]),
                "peer_values_consumed_per_case": int(rows[0]["peer_values_consumed"]),
            }
        )
    by_name = {row["mechanism"]: row for row in aggregate_rows}
    required = int(decision_config["minimum_validation_cases_passing"])
    bounded = [
        name
        for name in REPORT_LIMITED
        if by_name[name]["validation_cases_passing_probe_gate"] >= required
    ]
    current_spatial_cases = sum(
        row["full_node_step_score_auprc"]
        >= float(decision_config["current_spatial_minimum_auprc"])
        and row["false_positive_observation_rate"]
        <= float(decision_config["require_false_positive_observation_rate_at_most"])
        for row in validation_rows
        if row["mechanism"] == "all_node_current_hydraulic"
    )
    if bounded:
        decision = decision_config["if_bounded_probe_passes"]
    elif current_spatial_cases >= required:
        decision = decision_config["if_only_current_spatial_passes"]
    else:
        decision = decision_config["otherwise"]
    return {
        "schema": "autorole.battledim-joint-fault-signal-matrix-result.v1",
        "decision": decision,
        "fit_selection": fit_selection,
        "aggregate_rows": aggregate_rows,
        "validation_rows": validation_rows,
        "complete_fit_grid": complete_fit_grid,
        "fault_tapes": {
            "fit": [
                {
                    "case_id": case.case_id,
                    "seed": case.seed,
                    "severity_train_scale": case.severity_train_scale,
                    "tape_sha256": case.tape_sha256,
                    "intervals": [row.__dict__ for row in case.intervals],
                }
                for case in fit_cases
            ],
            "validation": [
                {
                    "case_id": case.case_id,
                    "seed": case.seed,
                    "severity_train_scale": case.severity_train_scale,
                    "tape_sha256": case.tape_sha256,
                    "intervals": [row.__dict__ for row in case.intervals],
                }
                for case in validation_cases
            ],
        },
        "root_cause": {
            "bounded_probe_mechanisms_passing": bounded,
            "current_spatial_validation_cases_passing": int(current_spatial_cases),
            "local_to_current_spatial_auprc_gap": float(
                by_name["all_node_current_hydraulic"]["mean_full_node_step_score_auprc"]
                - by_name["all_node_local_temporal"]["mean_full_node_step_score_auprc"]
            ),
            "current_to_lag1_spatial_auprc_gap": float(
                by_name["all_node_current_hydraulic"]["mean_full_node_step_score_auprc"]
                - by_name["all_node_lag1_hydraulic"]["mean_full_node_step_score_auprc"]
            ),
            "interpretation": (
                "The parallel rows separate raw data opportunity, process-versus-sensor spatial "
                "information, one-step causality loss, finite-report probing, and exact-label ceiling."
            ),
        },
        "boundaries": config["boundaries"],
    }


__all__ = [
    "FaultCase",
    "FaultInterval",
    "FaultModels",
    "SignalTrace",
    "build_fault_case",
    "evaluate_trace",
    "fit_fault_models",
    "mechanism_trace",
    "run_joint_fault_signal_matrix",
]
