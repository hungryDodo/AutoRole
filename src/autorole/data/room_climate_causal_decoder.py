"""Causal fixed-trace decoders for the Room Climate event stream."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate_event_code import encode_event_code
from autorole.data.room_climate_reporting_models import (
    RidgeLogistic,
    evenly_spaced_indices,
)
from autorole.data.room_climate_timing_content import EventFeatureTrace, SparseReportTrace


DEFAULT_CONFIG = Path("configs/tasks/room_climate_causal_decoder_factorial.yaml")
MAXIMUM_NODES = 4
MARK_COUNT = 6


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_causal_decoder_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate causal-decoder config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_causal_decoder_factorial",
        "schema_version": 1,
        "id": "room_climate_causal_decoder_factorial_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate causal-decoder identity changed")
    expected_split = {
        "model_fit": {"location": "A", "measurement_ids": "1-30"},
        "mechanism_select": {"location": "A", "measurement_ids": "31-40"},
        "validation": {"location": "A", "measurement_ids": "41-60"},
        "development_transfer": {"location": "B", "measurement_ids": "1-44"},
        "held_evaluation": {
            "location": "C",
            "measurement_ids": "1-40",
            "opened": False,
        },
        "reset_unit": "complete_measurement_file",
    }
    if value.get("split") != expected_split:
        raise ValueError("Room Climate causal-decoder split changed")
    if value.get("source", {}).get("held_location_C_opened") is not False:
        raise ValueError("Room Climate held location C was opened")
    budget = value.get("budget", {})
    if (
        budget.get("report_rate_ceilings") != [0.1, 0.16, 0.25]
        or int(budget.get("payload_bytes_per_report", -1)) != 1
        or budget.get("required_same_trace_work_axes")
        != ["source_sensor_reads", "reports", "payload_bytes", "reporter_switches"]
    ):
        raise ValueError("Room Climate causal-decoder budget changed")
    model = value.get("model", {})
    if (
        model.get("history_decay_seconds") != [15.0, 60.0, 240.0]
        or model.get("transition_row_weights") != [2.0, 4.0, 8.0]
        or model.get("mixture_scales") != [0.5, 1.0, 2.0, 4.0]
        or int(model.get("maximum_fit_rows_per_measurement", 0)) != 1024
    ):
        raise ValueError("Room Climate causal-decoder model roster changed")
    mechanisms = value.get("mechanisms", {})
    if mechanisms.get("selectable_decoders") != [
        "parent_ridge_cache",
        "multiscale_history_uniform",
        "multiscale_history_transition_w2",
        "multiscale_history_transition_w4",
        "multiscale_history_transition_w8",
        "causal_transition_mixture",
        "markov_mark_filter",
        "marked_point_process_filter",
    ] or mechanisms.get("diagnostics") != [
        "timing_only_point_process",
        "within_node_mark_reversal",
    ]:
        raise ValueError("Room Climate causal-decoder mechanism roster changed")
    if value.get("limits", {}).get("no_location_C_access") is not True:
        raise ValueError("Room Climate causal-decoder held boundary changed")
    return value


def transition_region_mask(trace: EventFeatureTrace | SparseReportTrace, horizon_s: float) -> np.ndarray:
    labels = trace.labels.astype(bool)
    result = np.zeros(len(labels), dtype=bool)
    for start in np.flatnonzero(labels[1:] != labels[:-1]) + 1:
        stop = np.searchsorted(
            trace.absolute_time_ms,
            int(trace.absolute_time_ms[start] + horizon_s * 1000.0),
        )
        result[start:stop] = True
    return result


def _payloads(trace: SparseReportTrace, reverse_within_node: bool) -> np.ndarray:
    result = np.array(trace.payload_values, copy=True)
    if reverse_within_node:
        for node in range(1, MAXIMUM_NODES + 1):
            rows = np.flatnonzero(trace.reports & (trace.native_node_id == node))
            result[rows] = result[rows[::-1]]
    return result


def build_multiscale_history_trace(
    trace: SparseReportTrace,
    config: Mapping[str, object],
    *,
    timing_only: bool = False,
    reverse_marks_within_node: bool = False,
) -> EventFeatureTrace:
    """Project only received events and continuously decayed wall-clock state."""
    taus = np.asarray(config["model"]["history_decay_seconds"], dtype=np.float64)
    payloads = _payloads(trace, reverse_marks_within_node)
    last_state = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    last_time = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    direction = np.zeros((len(taus), MAXIMUM_NODES, 2), dtype=np.float64)
    node_counts = np.zeros((len(taus), MAXIMUM_NODES), dtype=np.float64)
    mark_counts = np.zeros((len(taus), MARK_COUNT), dtype=np.float64)
    rows = []
    previous_time = int(trace.absolute_time_ms[0])
    for row, raw_now in enumerate(trace.absolute_time_ms):
        now = int(raw_now)
        elapsed = max(0.0, (now - previous_time) / 1000.0)
        previous_time = now
        decay = np.exp(-elapsed / taus)
        direction *= decay[:, None, None]
        node_counts *= decay[:, None]
        mark_counts *= decay[:, None]
        current_node = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        current_mark = np.zeros(MARK_COUNT, dtype=np.float64)
        if trace.reports[row]:
            node = int(trace.native_node_id[row]) - 1
            current_node[node] = 1.0
            initialized[node] = True
            last_time[node] = now
            node_counts[:, node] += 1.0
            if not timing_only:
                state, change = (float(value) for value in payloads[row])
                code = encode_event_code(state, change)
                last_state[node] = state
                current_mark[code] = 1.0
                mark_counts[:, code] += 1.0
                if change < 0.0:
                    direction[:, node, 0] += 1.0
                elif change > 0.0:
                    direction[:, node, 1] += 1.0
        age = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        age[initialized] = np.log1p(
            np.maximum(0.0, (now - last_time[initialized]) / 1000.0)
        )
        content = (
            np.zeros(MAXIMUM_NODES + direction.size + mark_counts.size + MARK_COUNT)
            if timing_only
            else np.concatenate(
                (last_state, direction.ravel(), mark_counts.ravel(), current_mark)
            )
        )
        rows.append(
            np.concatenate(
                (
                    content,
                    initialized.astype(np.float64),
                    age,
                    node_counts.ravel(),
                    current_node,
                )
            )
        )
    features = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(features).all():
        raise RuntimeError("Room Climate multiscale history became nonfinite")
    return EventFeatureTrace(
        trace.case_id,
        trace.location,
        trace.measurement_id,
        features,
        trace.labels,
        trace.native_node_id,
        trace.absolute_time_ms,
        trace.reports,
        trace.report_count,
        trace.payload_bytes,
        trace.reporter_switches,
    )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float64)
    positive = values >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def _fit_weighted_ridge(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    multipliers: np.ndarray,
    config: Mapping[str, object],
) -> RidgeLogistic:
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    groups = np.asarray(groups, dtype=np.int64)
    multipliers = np.asarray(multipliers, dtype=np.float64)
    if (
        features.ndim != 2
        or labels.shape != (len(features),)
        or groups.shape != labels.shape
        or multipliers.shape != labels.shape
        or not np.isfinite(features).all()
        or not np.isfinite(multipliers).all()
        or np.any(multipliers <= 0.0)
        or len(np.unique(labels)) != 2
    ):
        raise ValueError("Room Climate weighted decoder inputs are invalid")
    unique = np.unique(groups)
    weights = np.empty(len(groups), dtype=np.float64)
    for group in unique:
        chosen = groups == group
        local = multipliers[chosen]
        weights[chosen] = local / np.sum(local) * len(groups) / len(unique)
    mean = np.average(features, axis=0, weights=weights)
    scale = np.sqrt(np.average(np.square(features - mean), axis=0, weights=weights))
    scale[scale < 1.0e-8] = 1.0
    design = np.concatenate(
        ((features - mean) / scale, np.ones((len(features), 1))), axis=1
    )
    ridge = float(config["model"]["ridge"])
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    prevalence = float(np.clip(np.average(labels, weights=weights), 1e-6, 1.0 - 1e-6))
    coefficients[-1] = np.log(prevalence / (1.0 - prevalence))

    def objective(candidate: np.ndarray) -> float:
        logits = design @ candidate
        return float(
            np.sum(weights * (np.logaddexp(0.0, logits) - labels * logits))
            + 0.5 * np.sum(penalty * np.square(candidate))
        )

    converged = False
    iteration = 0
    for iteration in range(1, int(config["model"]["maximum_iterations"]) + 1):
        probabilities = _sigmoid(design @ coefficients)
        gradient = design.T @ (weights * (probabilities - labels)) + penalty * coefficients
        curvature = weights * np.maximum(probabilities * (1.0 - probabilities), 1.0e-8)
        hessian = design.T @ (curvature[:, None] * design)
        hessian[np.diag_indices_from(hessian)] += penalty
        step = np.linalg.solve(hessian, gradient)
        prior = objective(coefficients)
        predicted = float(gradient @ step)
        multiplier = 1.0
        while multiplier >= 1.0e-6:
            proposed = coefficients - multiplier * step
            if objective(proposed) <= prior - 1.0e-4 * multiplier * predicted:
                break
            multiplier *= 0.5
        if multiplier < 1.0e-6:
            break
        coefficients = proposed
        if float(np.max(np.abs(multiplier * step))) <= float(
            config["model"]["convergence_tolerance"]
        ):
            converged = True
            break
    if not np.isfinite(coefficients).all():
        raise RuntimeError("Room Climate weighted decoder became nonfinite")
    for value in (mean, scale, coefficients):
        value.setflags(write=False)
    return RidgeLogistic(mean, scale, coefficients, iteration, converged)


def fit_history_decoder(
    traces: Sequence[EventFeatureTrace],
    config: Mapping[str, object],
    *,
    transition_weight: float = 1.0,
    transition_target: bool = False,
) -> RidgeLogistic:
    maximum = int(config["model"]["maximum_fit_rows_per_measurement"])
    horizon = float(config["model"]["transition_horizon_seconds"])
    features, labels, groups, multipliers = [], [], [], []
    for group, trace in enumerate(traces):
        chosen = evenly_spaced_indices(len(trace.labels), maximum)
        transition = transition_region_mask(trace, horizon)[chosen]
        target = transition.astype(np.int8) if transition_target else trace.labels[chosen]
        local_weights = np.where(transition, transition_weight, 1.0)
        if transition_target:
            positives = max(int(np.count_nonzero(target)), 1)
            negatives = max(len(target) - positives, 1)
            local_weights = np.where(target == 1, len(target) / (2 * positives), len(target) / (2 * negatives))
        features.append(trace.sink_features[chosen])
        labels.append(target)
        groups.append(np.full(len(chosen), group, dtype=np.int64))
        multipliers.append(local_weights)
    return _fit_weighted_ridge(
        np.concatenate(features),
        np.concatenate(labels),
        np.concatenate(groups),
        np.concatenate(multipliers),
        config,
    )


@dataclass(frozen=True)
class MarkovEventModel:
    mode: str
    generator: np.ndarray
    event_intensity: np.ndarray
    mark_probability: np.ndarray
    initial_probability: np.ndarray

    def __post_init__(self) -> None:
        arrays = (
            (self.generator, (2, 2)),
            (self.event_intensity, (2,)),
            (self.mark_probability, (2, MARK_COUNT)),
            (self.initial_probability, (2,)),
        )
        if (
            self.mode not in {"mark", "point", "timing"}
            or any(value.shape != shape or not np.isfinite(value).all() for value, shape in arrays)
            or np.any(self.event_intensity <= 0.0)
            or np.any(self.mark_probability <= 0.0)
        ):
            raise ValueError("Room Climate Markov event model is invalid")

    def manifest(self) -> dict:
        return {
            "mode": self.mode,
            "generator": self.generator.tolist(),
            "event_intensity_per_second": self.event_intensity.tolist(),
            "mark_probability": self.mark_probability.tolist(),
            "initial_probability": self.initial_probability.tolist(),
        }


def fit_markov_event_model(
    traces: Sequence[SparseReportTrace],
    config: Mapping[str, object],
    *,
    mode: str,
) -> MarkovEventModel:
    pseudo = float(config["model"]["point_process_pseudocount"])
    exposure_prior = float(config["model"]["point_process_exposure_prior_seconds"])
    dwell = np.zeros(2, dtype=np.float64)
    transitions = np.zeros((2, 2), dtype=np.float64)
    events = np.zeros(2, dtype=np.float64)
    marks = np.zeros((2, MARK_COUNT), dtype=np.float64)
    initial = np.zeros(2, dtype=np.float64)
    for trace in traces:
        labels = trace.labels.astype(np.int8)
        initial[labels[0]] += 1.0
        for row, elapsed in enumerate(np.diff(trace.absolute_time_ms) / 1000.0):
            dwell[labels[row]] += float(elapsed)
            if labels[row + 1] != labels[row]:
                transitions[labels[row], labels[row + 1]] += 1.0
        for row in np.flatnonzero(trace.reports):
            state, change = (float(value) for value in trace.payload_values[row])
            code = encode_event_code(state, change)
            events[labels[row]] += 1.0
            marks[labels[row], code] += 1.0
    generator = np.zeros((2, 2), dtype=np.float64)
    generator[0, 1] = (transitions[0, 1] + pseudo) / (dwell[0] + exposure_prior)
    generator[1, 0] = (transitions[1, 0] + pseudo) / (dwell[1] + exposure_prior)
    generator[0, 0] = -generator[0, 1]
    generator[1, 1] = -generator[1, 0]
    intensity = (events + pseudo) / (dwell + exposure_prior)
    mark_probability = (marks + pseudo) / (events[:, None] + MARK_COUNT * pseudo)
    initial_probability = (initial + pseudo) / (np.sum(initial) + 2.0 * pseudo)
    for value in (generator, intensity, mark_probability, initial_probability):
        value.setflags(write=False)
    return MarkovEventModel(mode, generator, intensity, mark_probability, initial_probability)


def predict_markov_event(
    trace: SparseReportTrace, model: MarkovEventModel
) -> np.ndarray:
    system = np.array(model.generator, copy=True)
    if model.mode in {"point", "timing"}:
        system -= np.diag(model.event_intensity)
    eigenvalues, eigenvectors = np.linalg.eig(system)
    inverse = np.linalg.inv(eigenvectors)
    shift = float(np.max(np.real(eigenvalues)))
    cache: dict[int, np.ndarray] = {}

    def transition(milliseconds: int) -> np.ndarray:
        if milliseconds not in cache:
            exponent = np.exp((eigenvalues - shift) * (milliseconds / 1000.0))
            value = np.real_if_close(eigenvectors @ np.diag(exponent) @ inverse)
            cache[milliseconds] = np.maximum(np.asarray(value, dtype=np.float64), 0.0)
        return cache[milliseconds]

    state = np.array(model.initial_probability, copy=True)
    result = np.empty(len(trace.labels), dtype=np.float64)
    previous = int(trace.absolute_time_ms[0])
    for row, raw_now in enumerate(trace.absolute_time_ms):
        now = int(raw_now)
        state = state @ transition(0 if row == 0 else now - previous)
        previous = now
        state = np.maximum(state, 1.0e-300)
        state /= np.sum(state)
        if trace.reports[row]:
            state_value, change = (float(value) for value in trace.payload_values[row])
            code = encode_event_code(state_value, change)
            if model.mode in {"point", "timing"}:
                state *= model.event_intensity
            if model.mode in {"point", "mark"}:
                state *= model.mark_probability[:, code]
            state = np.maximum(state, 1.0e-300)
            state /= np.sum(state)
        result[row] = state[1]
    if not np.isfinite(result).all():
        raise RuntimeError("Room Climate Markov-event prediction became nonfinite")
    return result


__all__ = [
    "DEFAULT_CONFIG",
    "MarkovEventModel",
    "build_multiscale_history_trace",
    "fit_history_decoder",
    "fit_markov_event_model",
    "load_causal_decoder_config",
    "predict_markov_event",
    "transition_region_mask",
]
