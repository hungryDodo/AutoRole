"""Train-fitted forecasting, scheduling, and partial-observation updates for Beijing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace


@dataclass(frozen=True)
class ForecastModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    diagonal_weights: np.ndarray
    diagonal_bias: np.ndarray
    leverage: np.ndarray
    process_covariance: np.ndarray
    measurement_variance: np.ndarray
    local_residual_variance: np.ndarray
    fit_pairs: int

    def predict(self, state: np.ndarray) -> np.ndarray:
        return state @ self.weights + self.bias


def fit_model(
    trace: BeijingPM25Trace, stop: datetime, config: Mapping[str, object]
) -> ForecastModel:
    indices = [index for index, stamp in enumerate(trace.timestamps) if stamp < stop]
    values, mask = trace.values[indices], trace.observed[indices]
    mean = np.array([values[mask[:, i], i].mean() for i in range(values.shape[1])])
    scale = np.array([values[mask[:, i], i].std() for i in range(values.shape[1])])
    x_rows, y_rows = [], []
    for left, right in zip(indices, indices[1:]):
        if (
            (trace.timestamps[right] - trace.timestamps[left]).total_seconds() == 3600
            and bool(trace.observed[[left, right]].all())
        ):
            x_rows.append((trace.values[left] - mean) / scale)
            y_rows.append((trace.values[right] - mean) / scale)
    x, y = np.stack(x_rows), np.stack(y_rows)
    ridge = float(config["model"]["ridge"])
    design = np.column_stack((x, np.ones(len(x))))
    penalty = np.eye(design.shape[1]) * ridge
    penalty[-1, -1] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    diagonal_weights, diagonal_bias = np.empty(12), np.empty(12)
    for node in range(12):
        node_design = np.column_stack((x[:, node], np.ones(len(x))))
        node_coef = np.linalg.solve(
            node_design.T @ node_design + np.diag((ridge, 0.0)),
            node_design.T @ y[:, node],
        )
        diagonal_weights[node], diagonal_bias[node] = node_coef
    weights, bias = coefficients[:-1], coefficients[-1]
    residual = y - (x @ weights + bias)
    minimum = float(config["model"]["minimum_variance"])
    process = np.cov(residual, rowvar=False, bias=True) + np.eye(12) * minimum
    fraction = float(config["model"]["measurement_variance_fraction_of_process_diagonal"])
    measurement = np.maximum(np.diag(process) * fraction, minimum)
    local_residual = y - (x * diagonal_weights + diagonal_bias)
    local_variance = np.maximum(np.mean(local_residual**2, axis=0), minimum)
    return ForecastModel(
        mean, scale, weights, bias, diagonal_weights, diagonal_bias,
        np.sum(weights**2, axis=1), process, measurement, local_variance, len(x),
    )


def normalized(
    trace: BeijingPM25Trace, model: ForecastModel, quantum: float
) -> BeijingPM25Trace:
    values = (np.rint(trace.values / quantum) * quantum - model.mean) / model.scale
    values.setflags(write=False)
    return BeijingPM25Trace(trace.timestamps, trace.station_ids, values, trace.observed, trace.audit)


def complete_blocks(
    trace: BeijingPM25Trace, start: datetime, stop: datetime, hours: int = 24
) -> list[tuple[datetime, np.ndarray]]:
    result: list[tuple[datetime, np.ndarray]] = []
    current: list[int] = []
    previous: datetime | None = None

    def flush() -> None:
        while len(current) >= hours:
            indices = current[:hours]
            result.append((trace.timestamps[indices[0]], trace.values[indices].copy()))
            del current[:hours]

    for index, stamp in enumerate(trace.timestamps):
        if not start <= stamp < stop:
            continue
        consecutive = previous is None or (stamp - previous).total_seconds() == 3600
        if bool(trace.observed[index].all()) and consecutive:
            current.append(index)
        else:
            flush()
            current = [index] if bool(trace.observed[index].all()) else []
        previous = stamp
    flush()
    return result


def update(
    mean: np.ndarray, covariance: np.ndarray, current: np.ndarray,
    nodes: Sequence[int], model: ForecastModel,
) -> tuple[np.ndarray, np.ndarray]:
    if not nodes:
        return mean, covariance
    selected = np.asarray(nodes, dtype=np.int64)
    innovation = covariance[np.ix_(selected, selected)] + np.diag(
        model.measurement_variance[selected]
    )
    gain = covariance[:, selected] @ np.linalg.inv(innovation)
    posterior = covariance - gain @ covariance[selected, :]
    return mean + gain @ (current[selected] - mean[selected]), (posterior + posterior.T) / 2


def _variance_scores(covariance: np.ndarray, model: ForecastModel) -> np.ndarray:
    return np.array([
        np.linalg.norm(model.weights.T @ covariance[:, node]) ** 2
        / (covariance[node, node] + model.measurement_variance[node])
        for node in range(12)
    ])


def _greedy_covariance(
    covariance: np.ndarray, model: ForecastModel, count: int
) -> tuple[int, ...]:
    remaining, selected, current = list(range(12)), [], covariance.copy()
    for _ in range(count):
        choices = []
        for node in remaining:
            denominator = current[node, node] + model.measurement_variance[node]
            posterior = current - np.outer(current[:, node], current[node, :]) / denominator
            choices.append((float(np.trace(model.weights.T @ posterior @ model.weights)), node, posterior))
        _, node, current = min(choices, key=lambda row: (row[0], row[1]))
        selected.append(node)
        remaining.remove(node)
    return tuple(sorted(selected))


def _oracle_subset(
    mean: np.ndarray, covariance: np.ndarray, current: np.ndarray, target: np.ndarray,
    model: ForecastModel, *, current_global: bool,
) -> tuple[int, ...]:
    reference = target
    if current_global:
        full, _ = update(mean, covariance, current, tuple(range(12)), model)
        reference = model.predict(full)
    best: tuple[float, tuple[int, ...]] | None = None
    for nodes in combinations(range(12), 3):
        posterior, _ = update(mean, covariance, current, nodes, model)
        key = (float(np.mean((model.predict(posterior) - reference) ** 2)), nodes)
        if best is None or key < best:
            best = key
    if best is None:
        raise AssertionError("Beijing oracle has no actions")
    return best[1]


def schedule(
    block: np.ndarray, selector: str, model: ForecastModel,
    static_sets: Mapping[str, tuple[int, ...]], hybrid_weight: float,
) -> list[tuple[int, ...]]:
    state, covariance = block[0].copy(), np.diag(model.measurement_variance)
    cache, previous = block[0].copy(), block[0].copy()
    age, used = np.zeros(12, dtype=np.int64), np.zeros(12, dtype=np.int64)
    actions: list[tuple[int, ...]] = []
    for step in range(1, 23):
        current, target = block[step], block[step + 1]
        prior = model.predict(state)
        prior_covariance = model.weights.T @ covariance @ model.weights + model.process_covariance
        if selector == "periodic_k3":
            nodes = tuple(node for node in range(12) if (step + node) % 4 == 0)
        elif selector in static_sets:
            nodes = static_sets[selector]
        elif selector == "legacy_local_quota":
            score = model.leverage * (current - cache) ** 2
            nodes = tuple(np.flatnonzero(((score >= 0.1) | (age >= 8)) & (used < 5)).tolist())
        elif selector.startswith("causal_local_"):
            if selector == "causal_local_cache_bid_topk":
                score = model.leverage * (current - cache) ** 2
            else:
                surprise = (
                    model.leverage
                    * (current - (previous * model.diagonal_weights + model.diagonal_bias)) ** 2
                    / model.local_residual_variance
                )
                score = surprise
                if selector == "causal_local_surprise_covariance_bid_topk":
                    local = surprise / max(float(surprise.mean()), 1.0e-12)
                    variance = _variance_scores(prior_covariance, model)
                    variance /= max(float(variance.mean()), 1.0e-12)
                    score = (1.0 - hybrid_weight) * local + hybrid_weight * variance
            nodes = tuple(sorted(np.argsort(-score, kind="stable")[:3].tolist()))
        elif selector == "causal_global_covariance_greedy_k3":
            nodes = _greedy_covariance(prior_covariance, model, 3)
        elif selector in ("privileged_current_global_k3", "noncausal_future_oracle_k3"):
            nodes = _oracle_subset(
                prior, prior_covariance, current, target, model,
                current_global=selector == "privileged_current_global_k3",
            )
        else:
            raise ValueError(f"unsupported Beijing selector: {selector}")
        if len(set(nodes)) != len(nodes) or any(not 0 <= node < 12 for node in nodes):
            raise AssertionError("Beijing selector emitted an invalid action")
        cache[list(nodes)] = current[list(nodes)]
        age += 1
        age[list(nodes)] = 0
        used[list(nodes)] += 1
        state, covariance = update(prior, prior_covariance, current, nodes, model)
        previous = current
        actions.append(nodes)
    return actions


def predictions(
    block: np.ndarray, actions: Sequence[Sequence[int]], model: ForecastModel, decoder: str
) -> np.ndarray:
    rows = []
    if decoder == "cache_linear":
        cache = block[0].copy()
        for step, nodes in enumerate(actions, start=1):
            cache[list(nodes)] = block[step, list(nodes)]
            rows.append(model.predict(cache))
    elif decoder == "state_space_kalman":
        state, covariance = block[0].copy(), np.diag(model.measurement_variance)
        for step, nodes in enumerate(actions, start=1):
            prior = model.predict(state)
            prior_covariance = model.weights.T @ covariance @ model.weights + model.process_covariance
            state, covariance = update(prior, prior_covariance, block[step], nodes, model)
            rows.append(model.predict(state))
    else:
        raise ValueError(f"unsupported Beijing decoder: {decoder}")
    return np.stack(rows)


__all__ = [
    "ForecastModel", "complete_blocks", "fit_model", "normalized", "predictions", "schedule",
    "update",
]
