"""State-space models and matched action traces for EPA AQS opportunity diagnosis."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace


SELECTORS = (
    "periodic_k2",
    "oldest_k2",
    "fit_static_full_k2",
    "fit_static_diagonal_k2",
    "geometry_k_center_k2",
    "causal_covariance_greedy_k2",
    "local_innovation_topk_k2",
    "receiver_singleton_topk_k2",
    "receiver_conditional_greedy_k2",
    "privileged_current_exact_k2",
    "noncausal_future_oracle_k2",
)
DECODERS = ("full", "diagonal")
PRECURRENT_SELECTORS = SELECTORS[:6]
CURRENT_VALUE_SELECTORS = SELECTORS[6:10]


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def _array_hash(digest: "hashlib._Hash", value: np.ndarray) -> None:
    array = np.ascontiguousarray(value)
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(array.shape).encode())
    digest.update(array.tobytes())


@dataclass(frozen=True)
class AQSForecastModel:
    deployment: str
    fit_year: int
    node_ids: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    full_weights: np.ndarray
    full_bias: np.ndarray
    full_process_covariance: np.ndarray
    diagonal_weights: np.ndarray
    diagonal_bias: np.ndarray
    diagonal_process_variance: np.ndarray
    measurement_variance: np.ndarray
    local_residual_variance: np.ndarray
    fit_pairs: int
    spectral_radius: float
    sha256: str

    def __post_init__(self) -> None:
        size = len(self.node_ids)
        vectors = (
            self.mean, self.scale, self.full_bias, self.diagonal_weights,
            self.diagonal_bias, self.diagonal_process_variance,
            self.measurement_variance, self.local_residual_variance,
        )
        matrices = (self.full_weights, self.full_process_covariance)
        if (
            size < 3
            or any(row.shape != (size,) for row in vectors)
            or any(row.shape != (size, size) for row in matrices)
            or any(row.flags.writeable for row in (*vectors, *matrices))
            or np.any(self.scale <= 0)
            or np.any(self.measurement_variance <= 0)
            or np.any(self.local_residual_variance <= 0)
            or self.fit_pairs < 48
            or not 0 <= self.spectral_radius < 1
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid EPA AQS forecast model")

    def dynamics(self, decoder: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if decoder == "full":
            return self.full_weights, self.full_bias, self.full_process_covariance
        if decoder == "diagonal":
            return (
                np.diag(self.diagonal_weights), self.diagonal_bias,
                np.diag(self.diagonal_process_variance),
            )
        raise ValueError(f"unsupported EPA AQS decoder: {decoder}")


@dataclass(frozen=True)
class AQSActionTrace:
    deployment: str
    year: int
    model_sha256: str
    selector: str
    decision_indices: tuple[int, ...]
    reset_before: tuple[bool, ...]
    selected: tuple[tuple[int, ...], ...]
    reports: int
    minimum_sensing_ops: int
    padded_all_sensing_ops: int
    uses_all_current_values: bool
    privileged: bool
    noncausal: bool
    admission_eligible: bool
    action_sha256: str

    def __post_init__(self) -> None:
        length = len(self.decision_indices)
        if (
            self.selector not in SELECTORS
            or length < 24
            or len(self.reset_before) != length
            or len(self.selected) != length
            or not self.reset_before[0]
            or any(len(row) != 2 or len(set(row)) != 2 for row in self.selected)
            or self.reports != length * 2
            or not self.reports <= self.minimum_sensing_ops <= self.padded_all_sensing_ops
            or self.noncausal != (self.selector == "noncausal_future_oracle_k2")
            or self.admission_eligible != (self.selector in PRECURRENT_SELECTORS)
            or self.privileged != self.uses_all_current_values
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid EPA AQS action trace")


@dataclass(frozen=True)
class AQSReplay:
    action: AQSActionTrace
    decoder: str
    target_indices: np.ndarray
    predictions: np.ndarray
    squared_error: np.ndarray
    absolute_error: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.decoder not in DECODERS
            or self.target_indices.shape != (len(self.action.decision_indices),)
            or self.predictions.shape != self.squared_error.shape
            or self.predictions.shape != self.absolute_error.shape
            or self.predictions.shape[0] != len(self.target_indices)
            or self.predictions.shape[1] < 3
            or not np.isfinite(self.predictions).all()
            or not np.isfinite(self.squared_error).all()
            or not np.isfinite(self.absolute_error).all()
            or any(row.flags.writeable for row in (
                self.target_indices, self.predictions, self.squared_error, self.absolute_error
            ))
        ):
            raise ValueError("invalid EPA AQS replay")


def _complete_pairs(trace: EPAAQSFieldTrace) -> np.ndarray:
    complete = trace.observed.all(axis=1)
    return complete[:-1] & complete[1:]


def _decision_segments(trace: EPAAQSFieldTrace) -> tuple[tuple[int, ...], ...]:
    complete = trace.observed.all(axis=1)
    segments: list[tuple[int, ...]] = []
    start: int | None = None
    for index, available in enumerate(complete):
        if available and start is None:
            start = index
        if start is not None and (not available or index == len(complete) - 1):
            stop = index if not available else index + 1
            if stop - start >= 3:
                segments.append(tuple(range(start + 1, stop - 1)))
            start = None
    if not segments:
        raise ValueError("EPA AQS trace has no complete three-hour segment")
    return tuple(segments)


def fit_forecast_model(
    trace: EPAAQSFieldTrace, *, ridge: float, measurement_fraction: float,
    minimum_variance: float, maximum_spectral_radius: float,
) -> AQSForecastModel:
    if (
        ridge <= 0 or not 0 < measurement_fraction <= 1 or minimum_variance <= 0
        or not 0 < maximum_spectral_radius < 1
    ):
        raise ValueError("invalid EPA AQS model parameters")
    count = trace.values.shape[1]
    mean = np.asarray([
        trace.values[trace.observed[:, node], node].mean() for node in range(count)
    ])
    scale = np.asarray([
        trace.values[trace.observed[:, node], node].std() for node in range(count)
    ])
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(scale)) or np.any(scale < 0.1):
        raise ValueError("EPA AQS fit scale is degenerate")
    normalized = (trace.values - mean) / scale
    pairs = _complete_pairs(trace)
    left, right = normalized[:-1][pairs], normalized[1:][pairs]
    if len(left) < 48:
        raise ValueError("EPA AQS fit has too few complete consecutive pairs")
    design = np.column_stack((left, np.ones(len(left))))
    penalty = np.eye(count + 1) * ridge
    penalty[-1, -1] = 0
    coefficients = np.linalg.solve(
        design.T @ design + penalty, design.T @ right
    )
    weights, bias = coefficients[:-1], coefficients[-1]
    residual = right - (left @ weights + bias)
    process = np.cov(residual, rowvar=False, bias=True) + np.eye(count) * minimum_variance
    diagonal_weights = np.empty(count)
    diagonal_bias = np.empty(count)
    diagonal_process = np.empty(count)
    for node in range(count):
        local_design = np.column_stack((left[:, node], np.ones(len(left))))
        local = np.linalg.solve(
            local_design.T @ local_design + np.diag((ridge, 0.0)),
            local_design.T @ right[:, node],
        )
        diagonal_weights[node], diagonal_bias[node] = local
        node_residual = right[:, node] - local_design @ local
        diagonal_process[node] = max(float(np.mean(node_residual**2)), minimum_variance)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(weights))))
    if not math.isfinite(spectral_radius) or spectral_radius > maximum_spectral_radius:
        raise ValueError(f"EPA AQS full VAR is not stably fitted: {spectral_radius}")
    measurement = np.maximum(np.diag(process) * measurement_fraction, minimum_variance)
    arrays = tuple(_readonly(row) for row in (
        mean, scale, weights, bias, process, diagonal_weights, diagonal_bias,
        diagonal_process, measurement, diagonal_process,
    ))
    digest = hashlib.sha256()
    digest.update(f"{trace.deployment}/{trace.year}/{ridge}/{measurement_fraction}/".encode())
    for row in arrays:
        _array_hash(digest, row)
    return AQSForecastModel(
        trace.deployment, trace.year, trace.node_ids, *arrays, len(left),
        spectral_radius, digest.hexdigest(),
    )


def _update(
    mean: np.ndarray, covariance: np.ndarray, current: np.ndarray,
    nodes: Sequence[int], measurement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(tuple(nodes), dtype=np.int64)
    innovation = covariance[np.ix_(selected, selected)] + np.diag(measurement[selected])
    gain = covariance[:, selected] @ np.linalg.inv(innovation)
    posterior = covariance - gain @ covariance[selected, :]
    posterior = (posterior + posterior.T) / 2
    if not np.isfinite(posterior).all() or np.min(np.linalg.eigvalsh(posterior)) < -1e-8:
        raise ValueError("EPA AQS posterior covariance lost validity")
    return mean + gain @ (current[selected] - mean[selected]), posterior


def _covariance_choice(
    covariance: np.ndarray, model: AQSForecastModel, count: int,
) -> tuple[int, ...]:
    remaining, chosen, current = list(range(len(model.node_ids))), [], covariance.copy()
    for _ in range(count):
        options = []
        for node in remaining:
            _, posterior = _update(
                np.zeros(len(remaining) + len(chosen)), current,
                np.zeros(len(remaining) + len(chosen)), (node,), model.measurement_variance,
            )
            loss = float(np.trace(model.full_weights.T @ posterior @ model.full_weights))
            options.append((loss, node, posterior))
        _, node, current = min(options, key=lambda row: (row[0], row[1]))
        chosen.append(node)
        remaining.remove(node)
    return tuple(sorted(chosen))


def _fixed_loss(
    trace: EPAAQSFieldTrace, model: AQSForecastModel,
    nodes: tuple[int, int], decoder: str,
) -> float:
    action = _fixed_trace(trace, model, nodes, f"fit_static_{decoder}_k2")
    return float(replay_action_trace(trace, model, action, decoder).squared_error.mean())


def fit_static_subsets(
    trace: EPAAQSFieldTrace, model: AQSForecastModel,
) -> Mapping[str, tuple[int, int]]:
    if trace.deployment != model.deployment or trace.year != model.fit_year:
        raise ValueError("EPA AQS static fit is not bound to its model field")
    subsets = tuple(combinations(range(len(model.node_ids)), 2))
    return {
        decoder: min(subsets, key=lambda row: (_fixed_loss(trace, model, row, decoder), row))
        for decoder in DECODERS
    }


def _trace_identity(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, selector: str,
    indices: Sequence[int], resets: Sequence[bool], selected: Sequence[Sequence[int]],
) -> str:
    document = {
        "deployment": trace.deployment, "year": trace.year, "model": model.sha256,
        "selector": selector, "indices": list(indices), "resets": list(resets),
        "selected": [list(row) for row in selected],
    }
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _make_trace(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, selector: str,
    indices: Sequence[int], resets: Sequence[bool], selected: Sequence[Sequence[int]],
) -> AQSActionTrace:
    rows = tuple(tuple(sorted(int(node) for node in row)) for row in selected)
    if any(node < 0 or node >= len(model.node_ids) for row in rows for node in row):
        raise ValueError("EPA AQS action selected a node outside the roster")
    current = selector in CURRENT_VALUE_SELECTORS or selector == "noncausal_future_oracle_k2"
    privileged = current
    reports = 2 * len(rows)
    padded = len(rows) * len(model.node_ids)
    return AQSActionTrace(
        trace.deployment, trace.year, model.sha256, selector, tuple(indices), tuple(resets),
        rows, reports, padded if current else reports, padded, current, privileged,
        selector == "noncausal_future_oracle_k2", selector in PRECURRENT_SELECTORS,
        _trace_identity(trace, model, selector, indices, resets, rows),
    )


def _fixed_trace(
    trace: EPAAQSFieldTrace, model: AQSForecastModel,
    nodes: tuple[int, int], selector: str,
) -> AQSActionTrace:
    segments = _decision_segments(trace)
    indices = tuple(index for segment in segments for index in segment)
    resets = tuple(position == 0 for segment in segments for position, _ in enumerate(segment))
    return _make_trace(trace, model, selector, indices, resets, (nodes,) * len(indices))


def _geometry_k_center(trace: EPAAQSFieldTrace) -> tuple[int, int]:
    coordinates = np.radians(trace.coordinates_lat_lon)
    latitude = coordinates[:, 0]
    longitude = coordinates[:, 1]
    delta_latitude = latitude[:, None] - latitude[None, :]
    delta_longitude = longitude[:, None] - longitude[None, :]
    haversine = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(latitude[:, None]) * np.cos(latitude[None, :])
        * np.sin(delta_longitude / 2) ** 2
    )
    distance = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    return min(
        combinations(range(len(trace.node_ids)), 2),
        key=lambda nodes: (
            float(np.max(np.min(distance[:, nodes], axis=1))),
            float(np.mean(np.min(distance[:, nodes], axis=1))),
            nodes,
        ),
    )


def build_action_trace(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, selector: str,
    static_subsets: Mapping[str, tuple[int, int]],
) -> AQSActionTrace:
    if (
        selector not in SELECTORS or trace.deployment != model.deployment
        or trace.node_ids != model.node_ids
        or set(static_subsets) != set(DECODERS)
    ):
        raise ValueError("invalid EPA AQS action input")
    if selector == "fit_static_full_k2":
        return _fixed_trace(trace, model, static_subsets["full"], selector)
    if selector == "fit_static_diagonal_k2":
        return _fixed_trace(trace, model, static_subsets["diagonal"], selector)
    if selector == "geometry_k_center_k2":
        return _fixed_trace(trace, model, _geometry_k_center(trace), selector)
    normalized = (trace.values - model.mean) / model.scale
    count = len(model.node_ids)
    all_subsets = tuple(combinations(range(count), 2))
    indices, resets, actions = [], [], []
    for segment in _decision_segments(trace):
        state = normalized[segment[0] - 1].copy()
        covariance = np.diag(model.measurement_variance)
        age = np.zeros(count, dtype=np.int64)
        for offset, index in enumerate(segment):
            prior = state @ model.full_weights + model.full_bias
            prior_covariance = (
                model.full_weights.T @ covariance @ model.full_weights
                + model.full_process_covariance
            )
            current, target = normalized[index], normalized[index + 1]
            if selector == "periodic_k2":
                chosen = tuple(sorted(((2 * index) % count, (2 * index + 1) % count)))
            elif selector == "oldest_k2":
                chosen = tuple(sorted(np.argsort(-age, kind="stable")[:2].tolist()))
            elif selector == "causal_covariance_greedy_k2":
                chosen = _covariance_choice(prior_covariance, model, 2)
            elif selector == "local_innovation_topk_k2":
                center = normalized[index - 1] * model.diagonal_weights + model.diagonal_bias
                score = (
                    (current - center) ** 2 / model.local_residual_variance
                    * np.sum(model.full_weights**2, axis=1)
                )
                chosen = tuple(sorted(np.argsort(-score, kind="stable")[:2].tolist()))
            else:
                baseline = prior @ model.full_weights + model.full_bias
                full_state, _ = _update(
                    prior, prior_covariance, current, range(count), model.measurement_variance
                )
                full_reference = full_state @ model.full_weights + model.full_bias
                if selector == "receiver_singleton_topk_k2":
                    scores = []
                    for node in range(count):
                        posterior, _ = _update(
                            prior, prior_covariance, current, (node,), model.measurement_variance
                        )
                        scores.append(float(np.sum((posterior @ model.full_weights + model.full_bias - baseline) ** 2)))
                    chosen = tuple(sorted(np.argsort(-np.asarray(scores), kind="stable")[:2].tolist()))
                elif selector == "receiver_conditional_greedy_k2":
                    available, ordered = list(range(count)), []
                    work_mean, work_covariance = prior.copy(), prior_covariance.copy()
                    for _ in range(2):
                        options = []
                        for node in available:
                            posterior, next_covariance = _update(
                                work_mean, work_covariance, current, (node,), model.measurement_variance
                            )
                            prediction = posterior @ model.full_weights + model.full_bias
                            options.append((float(np.mean((prediction - full_reference) ** 2)), node, posterior, next_covariance))
                        _, node, work_mean, work_covariance = min(options, key=lambda row: (row[0], row[1]))
                        ordered.append(node)
                        available.remove(node)
                    chosen = tuple(sorted(ordered))
                else:
                    reference = target if selector == "noncausal_future_oracle_k2" else full_reference
                    options = []
                    for nodes in all_subsets:
                        posterior, _ = _update(
                            prior, prior_covariance, current, nodes, model.measurement_variance
                        )
                        prediction = posterior @ model.full_weights + model.full_bias
                        options.append((float(np.mean((prediction - reference) ** 2)), nodes))
                    chosen = min(options, key=lambda row: (row[0], row[1]))[1]
            state, covariance = _update(
                prior, prior_covariance, current, chosen, model.measurement_variance
            )
            age += 1
            age[list(chosen)] = 0
            indices.append(index)
            resets.append(offset == 0)
            actions.append(chosen)
    return _make_trace(trace, model, selector, indices, resets, actions)


def replay_action_trace(
    trace: EPAAQSFieldTrace, model: AQSForecastModel,
    action: AQSActionTrace, decoder: str,
) -> AQSReplay:
    if (
        decoder not in DECODERS or trace.deployment != action.deployment
        or trace.year != action.year or trace.node_ids != model.node_ids
        or action.model_sha256 != model.sha256
    ):
        raise ValueError("EPA AQS replay identity changed")
    weights, bias, process = model.dynamics(decoder)
    normalized = (trace.values - model.mean) / model.scale
    predictions, targets = [], []
    state: np.ndarray | None = None
    covariance: np.ndarray | None = None
    for index, reset, nodes in zip(
        action.decision_indices, action.reset_before, action.selected
    ):
        if reset:
            state = normalized[index - 1].copy()
            covariance = np.diag(model.measurement_variance)
        if state is None or covariance is None:
            raise AssertionError("EPA AQS replay begins without a reset")
        prior = state @ weights + bias
        prior_covariance = weights.T @ covariance @ weights + process
        state, covariance = _update(
            prior, prior_covariance, normalized[index], nodes, model.measurement_variance
        )
        prediction = (state @ weights + bias) * model.scale + model.mean
        target = trace.values[index + 1]
        if not np.isfinite(prediction).all() or not trace.observed[index + 1].all():
            raise ValueError("EPA AQS replay target or prediction is invalid")
        predictions.append(prediction)
        targets.append(target)
    output = np.stack(predictions)
    truth = np.stack(targets)
    squared = (output - truth) ** 2
    return AQSReplay(
        action, decoder, _readonly(np.asarray(action.decision_indices) + 1),
        _readonly(output), _readonly(squared), _readonly(np.sqrt(squared)),
    )


__all__ = [
    "AQSActionTrace", "AQSForecastModel", "AQSReplay", "CURRENT_VALUE_SELECTORS",
    "DECODERS", "PRECURRENT_SELECTORS", "SELECTORS", "build_action_trace",
    "fit_forecast_model", "fit_static_subsets", "replay_action_trace",
]
