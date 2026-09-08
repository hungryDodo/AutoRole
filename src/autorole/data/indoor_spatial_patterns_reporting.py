"""Causal reporting mechanisms for synchronous Indoor Spatial Patterns fields."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from statistics import NormalDist
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_model_weights import predictive_log_density


REFERENCE_SELECTORS = (
    "periodic_round_robin",
    "geometry_static",
    "information_static",
)
EVENT_SELECTORS = (
    "send_on_delta",
    "model_innovation",
    "model_innovation_heartbeat",
)
RANK_SELECTORS = ('local_current_rank', 'local_lagged_rank')
DECODERS = ("diagonal_received", "full_received", "full_censored")
_NORMAL = NormalDist()


@dataclass(frozen=True)
class FieldModel:
    mean: np.ndarray
    alpha: np.ndarray
    initial_covariance: np.ndarray
    process_covariance: np.ndarray
    measurement_variance: np.ndarray

    def __post_init__(self) -> None:
        nodes = len(self.mean)
        if (
            nodes < 2
            or self.alpha.shape != (nodes,)
            or self.initial_covariance.shape != (nodes, nodes)
            or self.process_covariance.shape != (nodes, nodes)
            or self.measurement_variance.shape != (nodes,)
            or any(
                not np.all(np.isfinite(array))
                for array in (
                    self.mean,
                    self.alpha,
                    self.initial_covariance,
                    self.process_covariance,
                    self.measurement_variance,
                )
            )
            or np.any(self.alpha < 0)
            or np.any(self.alpha > 0.9999)
            or np.any(self.measurement_variance <= 0)
        ):
            raise ValueError("Indoor field model is invalid")
        for array in (
            self.mean,
            self.alpha,
            self.initial_covariance,
            self.process_covariance,
            self.measurement_variance,
        ):
            array.setflags(write=False)

    @property
    def node_count(self) -> int:
        return len(self.mean)

    def predict_mean(self, state: np.ndarray) -> np.ndarray:
        return self.mean + self.alpha * (state - self.mean)

    def predict_covariance(self, covariance: np.ndarray, *, diagonal: bool) -> np.ndarray:
        transition = self.alpha[:, None] * covariance * self.alpha[None, :]
        process = (
            np.diag(np.diag(self.process_covariance)) if diagonal else self.process_covariance
        )
        result = transition + process
        if diagonal:
            result = np.diag(np.diag(result))
        return (result + result.T) * 0.5

    def local_center(self, last_value: np.ndarray, age: np.ndarray) -> np.ndarray:
        powers = np.power(self.alpha, age, dtype=np.float64)
        return self.mean + powers * (last_value - self.mean)

    def local_forecast_variance(self, age: np.ndarray) -> np.ndarray:
        process = np.diag(self.process_covariance)
        squared = self.alpha**2
        denominator = np.maximum(1.0 - squared, 1.0e-12)
        accumulated = process * (1.0 - np.power(squared, age)) / denominator
        return np.maximum(accumulated + self.measurement_variance, 1.0e-12)


@dataclass(frozen=True)
class ActionTrace:
    selector: str
    actions: np.ndarray
    threshold: float | None
    maximum_silence_steps: int | None
    static_nodes: tuple[int, ...]
    action_sha256: str

    def __post_init__(self) -> None:
        expected_sha = hashlib.sha256(np.packbits(self.actions, axis=None).tobytes()).hexdigest()
        if (
            self.selector not in {*REFERENCE_SELECTORS, *EVENT_SELECTORS, *RANK_SELECTORS,
                'exact_covariance', 'age_error_index', 'coverage_covariance', 'train_random_K3',
                'pair_balanced_13', 'adjacent_balanced_13', 'pair_burst4_13'}
            or self.actions.ndim != 2
            or self.actions.shape[0] < 3
            or self.actions.shape[1] < 2
            or self.actions.dtype != np.bool_
            or not np.all(self.actions[0])
            or self.action_sha256 != expected_sha
            or len(set(self.static_nodes)) != len(self.static_nodes)
            or any(node < 0 or node >= self.actions.shape[1] for node in self.static_nodes)
        ):
            raise ValueError("Indoor reporting action trace is invalid")
        is_event = self.selector in EVENT_SELECTORS
        if is_event != (self.threshold is not None):
            raise ValueError("Indoor reporting threshold does not match selector kind")
        if self.selector == "model_innovation_heartbeat":
            if self.maximum_silence_steps is None or self.maximum_silence_steps < 2:
                raise ValueError("heartbeat selector lacks a valid maximum silence")
        elif self.maximum_silence_steps is not None:
            raise ValueError("non-heartbeat selector has a maximum silence")
        self.actions.setflags(write=False)


@dataclass(frozen=True)
class DecodeResult:
    summary: Mapping[str, object]
    squared_error: np.ndarray | None = None
    posterior_variance: np.ndarray | None = None
    predictions: np.ndarray | None = None
    received_log_density: np.ndarray | None = None

    def __post_init__(self) -> None:
        for array in (self.squared_error, self.posterior_variance, self.predictions, self.received_log_density):
            if array is not None:
                array.setflags(write=False)


def bin_field(values: np.ndarray, width: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] < 2 or width < 1 or not np.all(np.isfinite(source)):
        raise ValueError("Indoor field binning input is invalid")
    complete = len(source) // width
    if complete < 4:
        raise ValueError("Indoor field binning has too few complete bins")
    result = source[: complete * width].reshape(complete, width, source.shape[1]).mean(axis=1)
    result.setflags(write=False)
    return result


def _psd_covariance(values: np.ndarray, shrinkage: float, minimum: float) -> np.ndarray:
    covariance = np.cov(values, rowvar=False, bias=True)
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) * 0.5)
    eigenvalues = np.maximum(eigenvalues, minimum)
    result = (eigenvectors * eigenvalues) @ eigenvectors.T
    return (result + result.T) * 0.5


def fit_field_model(
    values: np.ndarray,
    *,
    covariance_shrinkage: float = 0.15,
    minimum_variance: float = 1.0e-8,
) -> FieldModel:
    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or source.shape[0] < 100
        or source.shape[1] < 2
        or not np.all(np.isfinite(source))
        or not 0 <= covariance_shrinkage < 1
        or minimum_variance <= 0
    ):
        raise ValueError("Indoor field model fit input is invalid")
    mean = source.mean(axis=0)
    previous = source[:-1] - mean
    current = source[1:] - mean
    denominator = np.sum(previous * previous, axis=0)
    if np.any(denominator <= minimum_variance):
        raise ValueError("Indoor field model has a degenerate node")
    alpha = np.clip(np.sum(previous * current, axis=0) / denominator, 0.0, 0.9999)
    residual = source[1:] - (mean + alpha * (source[:-1] - mean))
    initial = _psd_covariance(source - mean, covariance_shrinkage, minimum_variance)
    process = _psd_covariance(residual, covariance_shrinkage, minimum_variance)
    measurement = np.maximum(np.diag(process) * 1.0e-4, minimum_variance)
    return FieldModel(mean, alpha, initial, process, measurement)


def geometry_kcenter_nodes(positions: np.ndarray, count: int) -> tuple[int, ...]:
    coords = np.asarray(positions, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or not 1 <= count <= len(coords):
        raise ValueError("Indoor geometry selector input is invalid")
    centroid = coords.mean(axis=0)
    first = min(range(len(coords)), key=lambda node: (float(np.linalg.norm(coords[node] - centroid)), node))
    selected = [first]
    while len(selected) < count:
        node = max(
            (candidate for candidate in range(len(coords)) if candidate not in selected),
            key=lambda candidate: (
                min(float(np.linalg.norm(coords[candidate] - coords[prior])) for prior in selected),
                -candidate,
            ),
        )
        selected.append(node)
    return tuple(selected)


def information_nodes(model: FieldModel, count: int) -> tuple[int, ...]:
    if not 1 <= count <= model.node_count:
        raise ValueError("Indoor information selector budget is invalid")
    covariance = model.initial_covariance.copy()
    remaining = list(range(model.node_count))
    selected: list[int] = []
    for _ in range(count):
        choices = []
        for node in remaining:
            denominator = covariance[node, node] + model.measurement_variance[node]
            posterior = covariance - np.outer(covariance[:, node], covariance[node, :]) / denominator
            choices.append((float(np.trace(posterior)), node, posterior))
        _, node, covariance = min(choices, key=lambda row: (row[0], row[1]))
        selected.append(node)
        remaining.remove(node)
    return tuple(selected)


def _static_mask(step: int, nodes: tuple[int, ...], node_count: int) -> np.ndarray:
    if len(nodes) != 3:
        raise ValueError("Indoor static 20-percent schedule requires three nodes")
    selected = np.zeros(node_count, dtype=bool)
    phase = (step - 1) % 5
    cycle = (step - 1) // 5
    selected[list(nodes)] = True
    if phase >= 3:
        selected[nodes[(cycle + phase - 3) % len(nodes)]] = False
    return selected


def _event_center_scale(
    selector: str,
    model: FieldModel,
    last_value: np.ndarray,
    age: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if selector == "send_on_delta":
        center = last_value
        variance = np.maximum(np.diag(model.process_covariance), 1.0e-12)
    elif selector in {"model_innovation", "model_innovation_heartbeat"}:
        center = model.local_center(last_value, age)
        variance = model.local_forecast_variance(age)
    else:
        raise ValueError("Indoor event selector is invalid")
    return center, variance


def build_action_trace(
    values: np.ndarray,
    model: FieldModel,
    selector: str,
    *,
    threshold: float | None = None,
    maximum_silence_steps: int | None = None,
    static_nodes: tuple[int, ...] = (),
) -> ActionTrace:
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != model.node_count or not np.all(np.isfinite(source)):
        raise ValueError("Indoor action source is invalid")
    if selector not in {*REFERENCE_SELECTORS, *EVENT_SELECTORS}:
        raise ValueError("Indoor action selector is invalid")
    actions = np.zeros(source.shape, dtype=bool)
    actions[0] = True
    if selector in REFERENCE_SELECTORS:
        if threshold is not None or maximum_silence_steps is not None:
            raise ValueError("reference action has event parameters")
        if selector == "periodic_round_robin" and static_nodes:
            raise ValueError("periodic action has static nodes")
        if selector != "periodic_round_robin" and len(static_nodes) != 3:
            raise ValueError("static action lacks three nodes")
        for step in range(1, len(source)):
            if selector == "periodic_round_robin":
                actions[step] = (np.arange(model.node_count) + step - 1) % 5 == 0
            else:
                actions[step] = _static_mask(step, static_nodes, model.node_count)
    else:
        if threshold is None or not math.isfinite(threshold) or threshold < 0:
            raise ValueError("event action lacks a finite threshold")
        if selector == "model_innovation_heartbeat":
            if maximum_silence_steps is None or maximum_silence_steps < 2:
                raise ValueError("heartbeat action lacks maximum silence")
        elif maximum_silence_steps is not None:
            raise ValueError("non-heartbeat action has maximum silence")
        last_value = source[0].copy()
        last_step = np.zeros(model.node_count, dtype=np.int64)
        for step in range(1, len(source)):
            age = step - last_step
            center, variance = _event_center_scale(selector, model, last_value, age)
            score = (source[step] - center) ** 2 / variance
            selected = score >= threshold
            if maximum_silence_steps is not None:
                selected |= age >= maximum_silence_steps
            actions[step] = selected
            last_value[selected] = source[step, selected]
            last_step[selected] = step
    digest = hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest()
    return ActionTrace(selector, actions, threshold, maximum_silence_steps, static_nodes, digest)


def calibrate_event_threshold(
    values: np.ndarray,
    model: FieldModel,
    selector: str,
    *,
    target_rate: float,
    maximum_silence_steps: int | None = None,
) -> tuple[float, float]:
    if selector not in EVENT_SELECTORS or not 0 < target_rate < 1:
        raise ValueError("Indoor trigger calibration input is invalid")
    source = np.asarray(values, dtype=np.float64)
    denominator = (len(source) - 1) * model.node_count

    def rate(threshold: float) -> float:
        trace = build_action_trace(
            source,
            model,
            selector,
            threshold=threshold,
            maximum_silence_steps=maximum_silence_steps,
        )
        return float(trace.actions[1:].sum() / denominator)

    high = 1.0
    while rate(high) > target_rate:
        high *= 4.0
        if high > 1.0e12:
            raise RuntimeError("Indoor event threshold cannot meet the report target")
    low = 0.0
    for _ in range(48):
        midpoint = (low + high) * 0.5
        if rate(midpoint) > target_rate:
            low = midpoint
        else:
            high = midpoint
    return high, rate(high)


def _kalman_update(
    state: np.ndarray,
    covariance: np.ndarray,
    nodes: np.ndarray,
    observations: np.ndarray,
    noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(nodes) == 0:
        return state, covariance
    innovation = covariance[np.ix_(nodes, nodes)] + np.diag(noise)
    gain = np.linalg.solve(innovation, covariance[nodes, :]).T
    updated = state + gain @ (observations - state[nodes])
    posterior = covariance - gain @ covariance[nodes, :]
    return updated, (posterior + posterior.T) * 0.5


def _condition_interval(
    state: np.ndarray,
    covariance: np.ndarray,
    node: int,
    center: float,
    half_width: float,
    measurement_variance: float,
) -> tuple[np.ndarray, np.ndarray]:
    observation_variance = float(covariance[node, node] + measurement_variance)
    if observation_variance <= 0 or half_width < 0:
        raise ValueError("Indoor censored update interval is invalid")
    sigma = math.sqrt(observation_variance)
    lower = (center - half_width - state[node]) / sigma
    upper = (center + half_width - state[node]) / sigma
    probability = _NORMAL.cdf(upper) - _NORMAL.cdf(lower)
    if probability <= 1.0e-14:
        return state, covariance
    density_lower = _NORMAL.pdf(lower)
    density_upper = _NORMAL.pdf(upper)
    ratio = (density_lower - density_upper) / probability
    conditional_mean = state[node] + sigma * ratio
    conditional_ratio = 1.0 + (
        lower * density_lower - upper * density_upper
    ) / probability - ratio**2
    conditional_variance = observation_variance * max(conditional_ratio, 0.0)
    gain = covariance[:, node] / observation_variance
    state = state + gain * (conditional_mean - state[node])
    reduction = max(0.0, 1.0 - conditional_variance / observation_variance)
    covariance = covariance - reduction * np.outer(
        covariance[:, node], covariance[node, :]
    ) / observation_variance
    return state, (covariance + covariance.T) * 0.5


def decode_action_trace(
    values: np.ndarray,
    model: FieldModel,
    trace: ActionTrace,
    decoder: str,
    *,
    block_steps: int,
    retain_squared_error: bool = False,
    retain_posterior_variance: bool = False,
    retain_predictive_diagnostics: bool = False,
    retain_predictions: bool = False,
    informative_silence: np.ndarray | None = None,
    scheduled_opportunities: np.ndarray | None = None,
) -> DecodeResult:
    source = np.asarray(values, dtype=np.float64)
    if (
        decoder not in DECODERS
        or source.shape != trace.actions.shape
        or source.shape[1] != model.node_count
        or block_steps < 1
        or not np.all(np.isfinite(source))
        or (decoder == "full_censored" and trace.selector not in EVENT_SELECTORS)
        or (retain_predictive_diagnostics and (decoder != 'full_received' or trace.selector in (*EVENT_SELECTORS, *RANK_SELECTORS)))
    ):
        raise ValueError("Indoor decoder input is invalid")
    if scheduled_opportunities is None:
        opportunities = (
            np.ones_like(trace.actions)
            if trace.selector in (*EVENT_SELECTORS, *RANK_SELECTORS)
            else trace.actions
        )
    else:
        opportunities = np.asarray(scheduled_opportunities)
    if (
        opportunities.shape != trace.actions.shape
        or opportunities.dtype != np.bool_
        or np.any(trace.actions & ~opportunities)
    ):
        raise ValueError("Indoor scheduled opportunities do not cover reports")
    if informative_silence is None:
        silence = opportunities & ~trace.actions
    else:
        silence = np.asarray(informative_silence)
    if (
        silence.shape != trace.actions.shape
        or silence.dtype != np.bool_
        or np.any(silence & (~opportunities | trace.actions))
    ):
        raise ValueError("Indoor informative-silence mask is invalid")
    diagonal = decoder == "diagonal_received"
    state = source[0].copy()
    covariance = (
        np.diag(np.diag(model.initial_covariance)) if diagonal else model.initial_covariance.copy()
    )
    last_value = source[0].copy()
    last_step = np.zeros(model.node_count, dtype=np.int64)
    squared = np.empty((len(source) - 1, model.node_count), dtype=np.float64)
    posterior_variance = np.empty_like(squared) if retain_posterior_variance else None
    predictions = np.empty_like(squared) if retain_predictive_diagnostics or retain_predictions else None
    received_log_density = np.empty(len(squared)) if retain_predictive_diagnostics else None
    block_sse = np.zeros((math.ceil((len(source) - 1) / block_steps), 2), dtype=np.float64)
    reported_sse = unreported_sse = 0.0
    reported_n = unreported_n = 0
    ages: list[float] = []
    for step in range(1, len(source)):
        state = model.predict_mean(state)
        covariance = model.predict_covariance(covariance, diagonal=diagonal)
        selected = trace.actions[step]
        age = step - last_step
        if decoder == "full_censored":
            assert trace.threshold is not None
            centers, scales = _event_center_scale(trace.selector, model, last_value, age)
            for node in np.flatnonzero(silence[step]):
                state, covariance = _condition_interval(
                    state,
                    covariance,
                    int(node),
                    float(centers[node]),
                    math.sqrt(float(trace.threshold * scales[node])),
                    float(model.measurement_variance[node]),
                )
        nodes = np.flatnonzero(selected)
        if received_log_density is not None:
            received_log_density[step - 1] = predictive_log_density(state[nodes],
                covariance[np.ix_(nodes, nodes)] + np.diag(model.measurement_variance[nodes]), source[step, nodes])
        state, covariance = _kalman_update(
            state,
            covariance,
            nodes,
            source[step, nodes],
            model.measurement_variance[nodes],
        )
        state[nodes] = source[step, nodes]
        if predictions is not None:
            predictions[step - 1] = state
        if posterior_variance is not None:
            posterior_variance[step - 1] = np.diag(covariance)
        errors = (state - source[step]) ** 2
        squared[step - 1] = errors
        reported_sse += float(errors[selected].sum())
        unreported_sse += float(errors[~selected].sum())
        reported_n += int(selected.sum())
        unreported_n += int((~selected).sum())
        block = (step - 1) // block_steps
        block_sse[block, 0] += float(errors.sum())
        block_sse[block, 1] += model.node_count
        ages.extend(age[~selected].astype(float).tolist())
        last_value[selected] = source[step, selected]
        last_step[selected] = step
    if not np.all(np.isfinite(squared)):
        raise ValueError("Indoor decoder produced nonfinite error")
    steady_actions = trace.actions[1:]
    reports = int(steady_actions.sum())
    changes = np.logical_xor(steady_actions[1:], steady_actions[:-1]).sum(axis=1)
    node_reports = steady_actions.sum(axis=0)
    summary: dict[str, object] = {
        "selector": trace.selector,
        "decoder": decoder,
        "action_sha256": trace.action_sha256,
        "steps": len(source) - 1,
        "node_count": model.node_count,
        "full_sse": float(squared.sum()),
        "full_n": int(squared.size),
        "full_mse": float(squared.mean()),
        "full_rmse": float(math.sqrt(squared.mean())),
        "reported_sse": reported_sse,
        "reported_n": reported_n,
        "unreported_sse": unreported_sse,
        "unreported_n": unreported_n,
        "unreported_mse": unreported_sse / max(unreported_n, 1),
        "steady_reports": reports,
        "report_rate": reports / steady_actions.size,
        "payload_bytes": reports * 2,
        "frame_bytes_with_nine_byte_overhead": reports * 11,
        "scheduled_receive_opportunities": int(opportunities[1:].sum()),
        "informative_silence_count": int(silence[1:].sum()),
        "report_burst_p95": float(np.quantile(steady_actions.sum(axis=1), 0.95)),
        "report_burst_max": int(steady_actions.sum(axis=1).max()),
        "node_report_rate_min": float(node_reports.min() / len(steady_actions)),
        "node_report_rate_max": float(node_reports.max() / len(steady_actions)),
        "selection_change_rate": float(np.mean(changes / model.node_count)),
        "unreported_age_mean": float(np.mean(ages)) if ages else 0.0,
        "unreported_age_p95": float(np.quantile(ages, 0.95)) if ages else 0.0,
        "blocks": [
            {"sse": float(row[0]), "n": int(row[1])}
            for row in block_sse
            if row[1] > 0
        ],
    }
    return DecodeResult(summary, squared if retain_squared_error else None, posterior_variance, predictions, received_log_density)


def common_unreported_comparison(
    candidate: DecodeResult,
    reference: DecodeResult,
    candidate_trace: ActionTrace,
    reference_trace: ActionTrace,
) -> dict[str, float | int]:
    if candidate.squared_error is None or reference.squared_error is None:
        raise ValueError("common-mask comparison requires retained errors")
    left = candidate_trace.actions[1:]
    right = reference_trace.actions[1:]
    if candidate.squared_error.shape != left.shape or reference.squared_error.shape != right.shape:
        raise ValueError("common-mask comparison shapes differ")
    mask = ~left & ~right
    count = int(mask.sum())
    if count <= 0:
        raise ValueError("common-unreported mask is empty")
    candidate_mse = float(candidate.squared_error[mask].mean())
    reference_mse = float(reference.squared_error[mask].mean())
    if reference_mse <= 0:
        raise ValueError("common-unreported reference error is not positive")
    return {
        "n": count,
        "candidate_mse": candidate_mse,
        "reference_mse": reference_mse,
        "relative_gain": 1.0 - candidate_mse / reference_mse,
    }


__all__ = [
    "ActionTrace",
    "DECODERS",
    "DecodeResult",
    "EVENT_SELECTORS",
    "FieldModel",
    "REFERENCE_SELECTORS",
    "bin_field",
    "build_action_trace",
    "calibrate_event_threshold",
    "common_unreported_comparison",
    "decode_action_trace",
    "fit_field_model",
    "geometry_kcenter_nodes",
    "information_nodes",
]
