"""Budgeted measured-column replay for ChirpBox active link monitoring."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Literal

import numpy as np

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT


DecoderName = Literal["hold", "ar1"]
SelectorName = Literal["fit_static", "cyclic", "oldest", "uncertainty", "innovation_age", "oracle"]
SELECTORS: tuple[SelectorName, ...] = (
    "fit_static", "cyclic", "oldest", "uncertainty", "innovation_age", "oracle"
)
DECODERS: tuple[DecoderName, ...] = ("hold", "ar1")


@dataclass(frozen=True)
class LinkDynamics:
    alpha: np.ndarray
    bias: np.ndarray
    process_variance: np.ndarray
    static_columns: tuple[int, ...]
    fit_steps: int

    def __post_init__(self) -> None:
        shape = (NODE_COUNT, NODE_COUNT)
        if self.alpha.shape != shape or self.bias.shape != shape or self.process_variance.shape != shape:
            raise ValueError("link-dynamics shape mismatch")
        if len(self.static_columns) == 0 or len(set(self.static_columns)) != len(self.static_columns):
            raise ValueError("static column roster must be nonempty and unique")


@dataclass(frozen=True)
class MonitoringRun:
    selector: SelectorName
    decoder: DecoderName
    selected_columns: tuple[tuple[int, ...], ...]
    mse_by_step: np.ndarray
    connectivity_f1_by_step: np.ndarray
    route_regret_by_step: np.ndarray
    action_sha256: str
    summary: dict[str, object]
    admission_eligible: bool

    def __post_init__(self) -> None:
        steps = len(self.selected_columns)
        if any(values.shape != (steps,) for values in (
            self.mse_by_step, self.connectivity_f1_by_step, self.route_regret_by_step
        )):
            raise ValueError("monitoring metric shape mismatch")


def _off_diagonal() -> np.ndarray:
    return ~np.eye(NODE_COUNT, dtype=bool)


def _fit_ar(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    previous, current = values[:-1], values[1:]
    mean_x = previous.mean(axis=0)
    mean_y = current.mean(axis=0)
    centered_x = previous - mean_x
    centered_y = current - mean_y
    denominator = np.sum(centered_x * centered_x, axis=0) + 1.0e-6
    alpha = np.sum(centered_x * centered_y, axis=0) / denominator
    alpha = np.clip(alpha, -0.98, 0.98)
    bias = mean_y - alpha * mean_x
    residual = current - (alpha * previous + bias)
    variance = np.maximum(np.mean(residual * residual, axis=0), 1.0e-8)
    np.fill_diagonal(alpha, 0.0)
    np.fill_diagonal(bias, 1.0)
    np.fill_diagonal(variance, 0.0)
    return alpha, bias, variance


def _predict(state: np.ndarray, decoder: DecoderName, alpha: np.ndarray, bias: np.ndarray) -> np.ndarray:
    if decoder == "hold":
        return state.copy()
    if decoder == "ar1":
        return np.clip(alpha * state + bias, 0.0, 1.0)
    raise ValueError(f"unknown decoder: {decoder}")


def _static_columns(
    fit: np.ndarray, decoder: DecoderName, alpha: np.ndarray, bias: np.ndarray, budget: int
) -> tuple[int, ...]:
    state = fit[0].copy()
    error = np.zeros(NODE_COUNT, dtype=np.float64)
    mask = _off_diagonal()
    for truth in fit[1:]:
        state = _predict(state, decoder, alpha, bias)
        squared = (truth - state) ** 2
        for transmitter in range(NODE_COUNT):
            error[transmitter] += float(np.sum(squared[:, transmitter][mask[:, transmitter]]))
    order = sorted(range(NODE_COUNT), key=lambda node: (-error[node], node))
    return tuple(sorted(order[:budget]))


def fit_link_dynamics(fit: ChirpBoxTrace, *, decoder: DecoderName, budget: int = 4) -> LinkDynamics:
    if fit.steps < 3 or set(fit.phases) != {"fit"}:
        raise ValueError("link dynamics require a fit-only trace")
    if not 0 < budget < NODE_COUNT:
        raise ValueError("invalid transmitter-column budget")
    values = fit.prr_receiver_by_transmitter
    if not np.all(np.isfinite(values)):
        raise ValueError("initial ChirpBox task requires complete PRR matrices")
    alpha, bias, variance = _fit_ar(values)
    if decoder == "hold":
        delta = np.diff(values, axis=0)
        variance = np.maximum(np.mean(delta * delta, axis=0), 1.0e-8)
        np.fill_diagonal(variance, 0.0)
    static = _static_columns(values, decoder, alpha, bias, budget)
    return LinkDynamics(alpha, bias, variance, static, fit.steps)


def _choose(
    selector: SelectorName,
    *,
    ordinal: int,
    budget: int,
    static: tuple[int, ...],
    age: np.ndarray,
    uncertainty: np.ndarray,
    innovation: np.ndarray,
    prediction: np.ndarray,
    truth: np.ndarray,
) -> tuple[int, ...]:
    if selector == "fit_static":
        return static
    if selector == "cyclic":
        start = (ordinal * budget) % NODE_COUNT
        return tuple(sorted((start + offset) % NODE_COUNT for offset in range(budget)))
    if selector == "oldest":
        key = lambda node: (-age[node], node)
    elif selector == "uncertainty":
        column_risk = np.sum(uncertainty, axis=0)
        key = lambda node: (-column_risk[node], -age[node], node)
    elif selector == "innovation_age":
        score = innovation * np.maximum(age, 1)
        key = lambda node: (-score[node], -age[node], node)
    elif selector == "oracle":
        squared = (truth - prediction) ** 2
        column_error = np.sum(squared * _off_diagonal(), axis=0)
        key = lambda node: (-column_error[node], node)
    else:
        raise ValueError(f"unknown selector: {selector}")
    return tuple(sorted(sorted(range(NODE_COUNT), key=key)[:budget]))


def _f1(truth: np.ndarray, prediction: np.ndarray, threshold: float) -> float:
    mask = _off_diagonal()
    actual = truth[mask] >= threshold
    estimated = prediction[mask] >= threshold
    true_positive = int(np.count_nonzero(actual & estimated))
    false_positive = int(np.count_nonzero(~actual & estimated))
    false_negative = int(np.count_nonzero(actual & ~estimated))
    denominator = 2 * true_positive + false_positive + false_negative
    return 1.0 if denominator == 0 else 2.0 * true_positive / denominator


def _best_two_hop(matrix: np.ndarray, source: int, destination: int) -> tuple[float, int]:
    direct = float(matrix[destination, source])
    best, relay = direct, -1
    for candidate in range(NODE_COUNT):
        if candidate in (source, destination):
            continue
        value = float(matrix[candidate, source] * matrix[destination, candidate])
        if value > best:
            best, relay = value, candidate
    return best, relay


def _route_regret(truth: np.ndarray, prediction: np.ndarray) -> float:
    regret = 0.0
    pairs = 0
    for source in range(NODE_COUNT):
        for destination in range(NODE_COUNT):
            if source == destination:
                continue
            oracle, _ = _best_two_hop(truth, source, destination)
            _, relay = _best_two_hop(prediction, source, destination)
            realized = (
                float(truth[destination, source])
                if relay < 0
                else float(truth[relay, source] * truth[destination, relay])
            )
            regret += max(oracle - realized, 0.0)
            pairs += 1
    return regret / pairs


def _action_hash(selected: tuple[tuple[int, ...], ...]) -> str:
    raw = json.dumps(selected, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_monitoring(
    trace: ChirpBoxTrace,
    model: LinkDynamics,
    *,
    selector: SelectorName,
    decoder: DecoderName,
    initial_matrix: np.ndarray,
    budget: int = 4,
    connectivity_threshold: float = 0.5,
    block_steps: int = 24,
) -> MonitoringRun:
    if trace.steps == 0 or set(trace.phases) != {"mechanism_select"}:
        raise ValueError("monitoring run requires a mechanism-select-only trace")
    if initial_matrix.shape != (NODE_COUNT, NODE_COUNT) or not np.all(np.isfinite(initial_matrix)):
        raise ValueError("initial matrix must be one complete public calibration")
    if model.fit_steps < 3 or len(model.static_columns) != budget:
        raise ValueError("monitoring model and budget disagree")
    state = initial_matrix.copy()
    variance = np.zeros_like(state)
    age = np.zeros(NODE_COUNT, dtype=np.int64)
    innovation = np.sum(model.process_variance, axis=0)
    selections: list[tuple[int, ...]] = []
    mse: list[float] = []
    f1: list[float] = []
    regret: list[float] = []
    mask = _off_diagonal()
    for ordinal, truth in enumerate(trace.prr_receiver_by_transmitter):
        prediction = _predict(state, decoder, model.alpha, model.bias)
        if decoder == "hold":
            variance = variance + model.process_variance
        else:
            variance = model.alpha * model.alpha * variance + model.process_variance
        age += 1
        selected = _choose(
            selector,
            ordinal=ordinal,
            budget=budget,
            static=model.static_columns,
            age=age,
            uncertainty=variance,
            innovation=innovation,
            prediction=prediction,
            truth=truth,
        )
        if len(selected) != budget or len(set(selected)) != budget:
            raise AssertionError("selector violated the exact column budget")
        posterior = prediction.copy()
        for transmitter in selected:
            delta = truth[:, transmitter] - prediction[:, transmitter]
            innovation[transmitter] = 0.8 * innovation[transmitter] + 0.2 * float(
                np.sum(delta[mask[:, transmitter]] ** 2)
            )
            posterior[:, transmitter] = truth[:, transmitter]
            variance[:, transmitter] = 0.0
            age[transmitter] = 0
        state = posterior
        selections.append(selected)
        mse.append(float(np.mean((truth[mask] - posterior[mask]) ** 2)))
        f1.append(_f1(truth, posterior, connectivity_threshold))
        regret.append(_route_regret(truth, posterior))
    mse_array = np.asarray(mse)
    f1_array = np.asarray(f1)
    regret_array = np.asarray(regret)
    blocks = tuple(
        {
            "start": start,
            "stop": min(start + block_steps, trace.steps),
            "mse": float(np.mean(mse_array[start : start + block_steps])),
            "connectivity_f1": float(np.mean(f1_array[start : start + block_steps])),
            "route_regret": float(np.mean(regret_array[start : start + block_steps])),
        }
        for start in range(0, trace.steps, block_steps)
    )
    selected_counts = np.bincount([node for row in selections for node in row], minlength=NODE_COUNT)
    return MonitoringRun(
        selector=selector,
        decoder=decoder,
        selected_columns=tuple(selections),
        mse_by_step=mse_array,
        connectivity_f1_by_step=f1_array,
        route_regret_by_step=regret_array,
        action_sha256=_action_hash(tuple(selections)),
        summary={
            "steps": trace.steps,
            "full_directed_prr_mse": float(np.mean(mse_array)),
            "connectivity_f1": float(np.mean(f1_array)),
            "route_reliability_regret": float(np.mean(regret_array)),
            "selected_probe_columns": int(trace.steps * budget),
            "probe_packet_transmissions": int(trace.steps * budget * 20),
            "receiver_windows": int(trace.steps * budget * 20 * 20),
            "initial_full_calibration_probe_packets": NODE_COUNT * 20,
            "selection_counts": selected_counts.tolist(),
            "selection_changes": sum(a != b for a, b in zip(selections, selections[1:])),
            "blocks": blocks,
        },
        admission_eligible=selector != "oracle",
    )


__all__ = [
    "DECODERS",
    "SELECTORS",
    "LinkDynamics",
    "MonitoringRun",
    "fit_link_dynamics",
    "run_monitoring",
]
