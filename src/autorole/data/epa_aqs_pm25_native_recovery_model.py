"""Native EPA AQS transient-availability actions and matched full-field replay."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import hashlib
import json
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_opportunity_model import AQSForecastModel


SELECTORS = (
    "periodic_no_replacement_k2",
    "fit_static_no_replacement_k2",
    "periodic_fallback_k2",
    "fit_contingency_fallback_k2",
    "covariance_fallback_k2",
    "local_innovation_contention_k2",
    "receiver_singleton_contention_k2",
    "privileged_all_current_conditional_k2",
    "noncausal_future_oracle_k2",
)
UNDERFILL_CONTROLS = SELECTORS[:2]
VALUE_BLIND_FALLBACKS = SELECTORS[2:5]
LOCAL_ONLY_CANDIDATE = SELECTORS[5]
RECEIVER_STATE_CANDIDATE = SELECTORS[6]
CAUSAL_CURRENT_CANDIDATES = (LOCAL_ONLY_CANDIDATE, RECEIVER_STATE_CANDIDATE)
CURRENT_GLOBAL_CEILING = SELECTORS[7]
FUTURE_CEILING = SELECTORS[8]


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


def _update(
    mean: np.ndarray, covariance: np.ndarray, current: np.ndarray,
    nodes: Sequence[int], measurement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(tuple(nodes), dtype=np.int64)
    if selected.size == 0:
        return mean.copy(), covariance.copy()
    innovation = covariance[np.ix_(selected, selected)] + np.diag(measurement[selected])
    gain = covariance[:, selected] @ np.linalg.inv(innovation)
    posterior = covariance - gain @ covariance[selected, :]
    posterior = (posterior + posterior.T) / 2
    if not np.isfinite(posterior).all() or np.min(np.linalg.eigvalsh(posterior)) < -1e-8:
        raise ValueError("EPA AQS recovery posterior covariance lost validity")
    return mean + gain @ (current[selected] - mean[selected]), posterior


def native_recovery_event_indices(trace: EPAAQSFieldTrace) -> tuple[int, ...]:
    observed = trace.observed
    count = observed.shape[1]
    selected = (
        observed[:-2].all(axis=1)
        & (observed[1:-1].sum(axis=1) >= 2)
        & (observed[1:-1].sum(axis=1) < count)
        & observed[2:].all(axis=1)
    )
    return tuple((np.flatnonzero(selected) + 1).tolist())


def _event_prior(
    normalized: np.ndarray, index: int, model: AQSForecastModel,
) -> tuple[np.ndarray, np.ndarray]:
    covariance = np.diag(model.measurement_variance)
    return (
        normalized[index - 1] @ model.full_weights + model.full_bias,
        model.full_weights.T @ covariance @ model.full_weights
        + model.full_process_covariance,
    )


def _prediction(
    normalized: np.ndarray, index: int, model: AQSForecastModel,
    nodes: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    prior, covariance = _event_prior(normalized, index, model)
    posterior, posterior_covariance = _update(
        prior, covariance, normalized[index], nodes, model.measurement_variance
    )
    return (
        posterior @ model.full_weights + model.full_bias,
        model.full_weights.T @ posterior_covariance @ model.full_weights
        + model.full_process_covariance,
    )


@dataclass(frozen=True)
class AQSRecoveryCalibration:
    deployment: str
    fit_year: int
    model_sha256: str
    node_ids: tuple[str, ...]
    complete_fit_triples: int
    pair_losses: np.ndarray
    sha256: str

    def __post_init__(self) -> None:
        pairs = len(tuple(combinations(range(len(self.node_ids)), 2)))
        if (
            len(self.node_ids) < 3
            or self.complete_fit_triples < 48
            or self.pair_losses.shape != (pairs,)
            or self.pair_losses.flags.writeable
            or not np.isfinite(self.pair_losses).all()
            or np.any(self.pair_losses < 0)
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid EPA AQS recovery calibration")

    def loss(self, nodes: Sequence[int]) -> float:
        pair = tuple(sorted(int(node) for node in nodes))
        pairs = tuple(combinations(range(len(self.node_ids)), 2))
        try:
            return float(self.pair_losses[pairs.index(pair)])
        except ValueError as error:
            raise ValueError("EPA AQS recovery calibration pair is invalid") from error


def fit_recovery_calibration(
    trace: EPAAQSFieldTrace, model: AQSForecastModel,
) -> AQSRecoveryCalibration:
    if (
        trace.deployment != model.deployment or trace.year != model.fit_year
        or trace.node_ids != model.node_ids
    ):
        raise ValueError("EPA AQS recovery calibration is not bound to fit field")
    complete = trace.observed.all(axis=1)
    indices = np.flatnonzero(complete[:-2] & complete[1:-1] & complete[2:]) + 1
    if len(indices) < 48:
        raise ValueError("EPA AQS recovery fit has too few complete triples")
    normalized = (trace.values - model.mean) / model.scale
    losses = []
    for pair in combinations(range(len(model.node_ids)), 2):
        squared = 0.0
        for index in indices:
            predicted, _ = _prediction(normalized, int(index), model, pair)
            raw_prediction = predicted * model.scale + model.mean
            squared += float(np.sum((raw_prediction - trace.values[index + 1]) ** 2))
        losses.append(squared / (len(indices) * len(model.node_ids)))
    values = _readonly(np.asarray(losses, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(model.sha256.encode())
    digest.update(json.dumps(indices.tolist(), separators=(",", ":")).encode())
    digest.update(values.tobytes())
    return AQSRecoveryCalibration(
        trace.deployment, trace.year, model.sha256, trace.node_ids,
        len(indices), values, digest.hexdigest(),
    )


@dataclass(frozen=True)
class AQSRecoveryAction:
    deployment: str
    year: int
    model_sha256: str
    calibration_sha256: str
    selector: str
    event_indices: tuple[int, ...]
    missing_nodes: tuple[tuple[int, ...], ...]
    planned: tuple[tuple[int, ...], ...]
    selected: tuple[tuple[int, ...], ...]
    requested_reports: int
    realized_reports: int
    native_available_sensing_ops: int
    uses_local_current_values: bool
    requires_receiver_state: bool
    uses_all_current_values: bool
    privileged: bool
    noncausal: bool
    admission_eligible: bool
    action_sha256: str

    def __post_init__(self) -> None:
        length = len(self.event_indices)
        exact = self.selector not in UNDERFILL_CONTROLS
        if (
            self.selector not in SELECTORS or length < 24
            or len(self.missing_nodes) != length
            or len(self.planned) != length or len(self.selected) != length
            or any(len(row) != 2 for row in self.planned)
            or any(len(row) > 2 or len(set(row)) != len(row) for row in self.selected)
            or any(not row for row in self.missing_nodes)
            or (exact and any(len(row) != 2 for row in self.selected))
            or self.requested_reports != length * 2
            or self.realized_reports != sum(map(len, self.selected))
            or self.native_available_sensing_ops < self.realized_reports
            or self.uses_local_current_values != (self.selector in CAUSAL_CURRENT_CANDIDATES)
            or self.requires_receiver_state != (self.selector == RECEIVER_STATE_CANDIDATE)
            or self.uses_all_current_values != self.selector.startswith("privileged_")
            or self.privileged != (
                self.requires_receiver_state or self.uses_all_current_values or self.noncausal
            )
            or self.noncausal != (self.selector == FUTURE_CEILING)
            or self.admission_eligible
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid EPA AQS recovery action")


def _covariance_loss(
    covariance: np.ndarray, model: AQSForecastModel, pair: Sequence[int],
) -> float:
    _, posterior = _update(
        np.zeros(len(model.node_ids)), covariance, np.zeros(len(model.node_ids)),
        pair, model.measurement_variance,
    )
    predicted = model.full_weights.T @ posterior @ model.full_weights
    return float(np.sum(np.diag(predicted) * model.scale**2))


def _choose(
    selector: str, trace: EPAAQSFieldTrace, model: AQSForecastModel,
    calibration: AQSRecoveryCalibration, static_pair: tuple[int, int],
    normalized: np.ndarray, index: int,
) -> tuple[tuple[int, int], tuple[int, ...]]:
    count = len(model.node_ids)
    available = tuple(np.flatnonzero(trace.observed[index]).tolist())
    pairs = tuple(combinations(available, 2))
    periodic = tuple(sorted(((2 * index) % count, (2 * index + 1) % count)))
    if selector == "periodic_no_replacement_k2":
        return periodic, tuple(node for node in periodic if node in available)
    if selector == "fit_static_no_replacement_k2":
        return static_pair, tuple(node for node in static_pair if node in available)
    if selector == "periodic_fallback_k2":
        order = tuple((2 * index + offset) % count for offset in range(count))
        selected = tuple(sorted(node for node in order if node in available)[:2])
        return selected, selected
    if selector == "fit_contingency_fallback_k2":
        selected = min(pairs, key=lambda row: (calibration.loss(row), row))
        return selected, selected
    prior, covariance = _event_prior(normalized, index, model)
    if selector == "covariance_fallback_k2":
        selected = min(pairs, key=lambda row: (_covariance_loss(covariance, model, row), row))
        return selected, selected
    baseline = prior @ model.full_weights + model.full_bias
    if selector == "local_innovation_contention_k2":
        scored = []
        for node in available:
            center = (
                normalized[index - 1, node] * model.diagonal_weights[node]
                + model.diagonal_bias[node]
            )
            score = (
                (normalized[index, node] - center) ** 2
                / model.local_residual_variance[node]
                * float(np.sum(model.full_weights[node] ** 2))
            )
            scored.append((float(score), node))
        selected = tuple(sorted(node for _, node in sorted(scored, key=lambda row: (-row[0], row[1]))[:2]))
        return selected, selected
    if selector == "receiver_singleton_contention_k2":
        scored = []
        for node in available:
            posterior, _ = _update(
                prior, covariance, normalized[index], (node,), model.measurement_variance
            )
            delta = (posterior @ model.full_weights + model.full_bias - baseline) * model.scale
            scored.append((float(np.sum(delta**2)), node))
        selected = tuple(sorted(node for _, node in sorted(scored, key=lambda row: (-row[0], row[1]))[:2]))
        return selected, selected
    full_state, _ = _update(
        prior, covariance, normalized[index], available, model.measurement_variance
    )
    full_reference = full_state @ model.full_weights + model.full_bias
    options = []
    for pair in pairs:
        posterior, _ = _update(
            prior, covariance, normalized[index], pair, model.measurement_variance
        )
        prediction = posterior @ model.full_weights + model.full_bias
        reference = (
            normalized[index + 1] if selector == FUTURE_CEILING else full_reference
        )
        loss = float(np.mean(((prediction - reference) * model.scale) ** 2))
        options.append((loss, pair))
    selected = min(options, key=lambda row: (row[0], row[1]))[1]
    return selected, selected


def build_recovery_action(
    trace: EPAAQSFieldTrace, model: AQSForecastModel,
    calibration: AQSRecoveryCalibration, selector: str,
    static_pair: tuple[int, int],
) -> AQSRecoveryAction:
    if (
        selector not in SELECTORS or trace.deployment != model.deployment
        or trace.node_ids != model.node_ids
        or calibration.model_sha256 != model.sha256
        or calibration.node_ids != model.node_ids
        or len(static_pair) != 2 or len(set(static_pair)) != 2
    ):
        raise ValueError("invalid EPA AQS recovery action input")
    indices = native_recovery_event_indices(trace)
    normalized = (trace.values - model.mean) / model.scale
    missing, planned, selected = [], [], []
    for index in indices:
        absent = tuple(np.flatnonzero(~trace.observed[index]).tolist())
        request, realized = _choose(
            selector, trace, model, calibration, static_pair, normalized, index
        )
        if any(node in absent for node in realized):
            raise ValueError("EPA AQS recovery selected an unavailable node")
        missing.append(absent)
        planned.append(request)
        selected.append(realized)
    identity = {
        "deployment": trace.deployment, "year": trace.year, "model": model.sha256,
        "calibration": calibration.sha256, "selector": selector, "indices": indices,
        "missing": missing, "planned": planned, "selected": selected,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return AQSRecoveryAction(
        trace.deployment, trace.year, model.sha256, calibration.sha256, selector,
        indices, tuple(missing), tuple(planned), tuple(selected), len(indices) * 2,
        sum(map(len, selected)), int(trace.observed[list(indices)].sum()),
        selector in CAUSAL_CURRENT_CANDIDATES, selector == RECEIVER_STATE_CANDIDATE,
        selector == CURRENT_GLOBAL_CEILING,
        selector in (RECEIVER_STATE_CANDIDATE, CURRENT_GLOBAL_CEILING, FUTURE_CEILING),
        selector == FUTURE_CEILING, False, digest,
    )


@dataclass(frozen=True)
class AQSRecoveryReplay:
    action: AQSRecoveryAction
    target_indices: np.ndarray
    predictions: np.ndarray
    squared_error: np.ndarray
    absolute_error: np.ndarray
    current_missing_mask: np.ndarray

    def __post_init__(self) -> None:
        shape = self.predictions.shape
        if (
            self.target_indices.shape != (len(self.action.event_indices),)
            or shape != self.squared_error.shape or shape != self.absolute_error.shape
            or shape != self.current_missing_mask.shape
            or shape[0] != len(self.target_indices) or shape[1] < 3
            or not np.isfinite(self.predictions).all()
            or not np.isfinite(self.squared_error).all()
            or not np.isfinite(self.absolute_error).all()
            or self.current_missing_mask.dtype != np.bool_
            or any(row.flags.writeable for row in (
                self.target_indices, self.predictions, self.squared_error,
                self.absolute_error, self.current_missing_mask,
            ))
        ):
            raise ValueError("invalid EPA AQS recovery replay")


def replay_recovery_action(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, action: AQSRecoveryAction,
) -> AQSRecoveryReplay:
    if (
        trace.deployment != action.deployment or trace.year != action.year
        or trace.node_ids != model.node_ids or action.model_sha256 != model.sha256
        or action.event_indices != native_recovery_event_indices(trace)
    ):
        raise ValueError("EPA AQS recovery replay identity changed")
    normalized = (trace.values - model.mean) / model.scale
    predictions = []
    for index, selected in zip(action.event_indices, action.selected):
        predicted, _ = _prediction(normalized, index, model, selected)
        predictions.append(predicted * model.scale + model.mean)
    targets = np.asarray(action.event_indices, dtype=np.int64) + 1
    predicted = np.asarray(predictions)
    truth = trace.values[targets]
    missing = ~trace.observed[np.asarray(action.event_indices, dtype=np.int64)]
    return AQSRecoveryReplay(
        action, _readonly(targets), _readonly(predicted),
        _readonly((predicted - truth) ** 2), _readonly(np.abs(predicted - truth)),
        _readonly(missing),
    )


__all__ = [
    "AQSRecoveryAction", "AQSRecoveryCalibration", "AQSRecoveryReplay",
    "CAUSAL_CURRENT_CANDIDATES", "CURRENT_GLOBAL_CEILING", "FUTURE_CEILING",
    "LOCAL_ONLY_CANDIDATE", "RECEIVER_STATE_CANDIDATE",
    "SELECTORS", "UNDERFILL_CONTROLS", "VALUE_BLIND_FALLBACKS",
    "build_recovery_action", "fit_recovery_calibration",
    "native_recovery_event_indices", "replay_recovery_action",
]
