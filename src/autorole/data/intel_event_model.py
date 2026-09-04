"""Train-only shared dynamics and spatial belief for Intel wall-clock data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


TRANSFORMS = {"identity", "log1p"}


def _transform(values: np.ndarray, observed: np.ndarray, kind: str) -> np.ndarray:
    if kind not in TRANSFORMS or values.shape != observed.shape:
        raise ValueError("Intel transform input is invalid")
    output = np.zeros_like(values, dtype=np.float64)
    if kind == "identity":
        output[observed] = values[observed]
    else:
        if np.any(values[observed] < 0):
            raise ValueError("log1p transform requires non-negative observations")
        output[observed] = np.log1p(values[observed])
    return output


def _inverse(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "identity":
        return values
    if kind == "log1p":
        return np.expm1(np.clip(values, -40.0, 40.0))
    raise ValueError("Intel inverse transform is invalid")


def _pairwise_covariance(
    values: np.ndarray,
    observed: np.ndarray,
    *,
    shrinkage: float,
    minimum_variance: float,
    minimum_pairs: int,
) -> tuple[np.ndarray, np.ndarray]:
    if values.ndim != 2 or observed.shape != values.shape:
        raise ValueError("pairwise covariance input is invalid")
    nodes = values.shape[1]
    covariance = np.zeros((nodes, nodes), dtype=np.float64)
    counts = np.zeros((nodes, nodes), dtype=np.int64)
    for left in range(nodes):
        for right in range(left, nodes):
            shared = observed[:, left] & observed[:, right]
            count = int(shared.sum())
            counts[left, right] = counts[right, left] = count
            if count < minimum_pairs:
                continue
            x = values[shared, left]
            y = values[shared, right]
            value = float(np.mean((x - x.mean()) * (y - y.mean())))
            covariance[left, right] = covariance[right, left] = value
    diagonal = np.diag(covariance).copy()
    positive = diagonal[diagonal > minimum_variance]
    fallback = float(np.median(positive)) if len(positive) else 1.0
    diagonal = np.maximum(diagonal, max(fallback * 1.0e-3, minimum_variance))
    np.fill_diagonal(covariance, diagonal)
    covariance = (1.0 - shrinkage) * covariance + shrinkage * np.diag(diagonal)
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) * 0.5)
    eigenvalues = np.maximum(eigenvalues, minimum_variance)
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
    return (covariance + covariance.T) * 0.5, counts


@dataclass(frozen=True)
class IntelEventModel:
    transform: str
    transform_mean: float
    transform_scale: float
    alpha: float
    bias: float
    initial_covariance: np.ndarray
    process_covariance: np.ndarray
    measurement_variance: np.ndarray
    local_residual_variance: float
    fit_pairs: int
    pair_counts_min_median: tuple[int, int]

    def __post_init__(self) -> None:
        nodes = len(self.measurement_variance)
        arrays = (
            self.initial_covariance,
            self.process_covariance,
            self.measurement_variance,
        )
        if (
            self.transform not in TRANSFORMS
            or self.transform_scale <= 0
            or not -0.999 <= self.alpha <= 0.999
            or self.initial_covariance.shape != (nodes, nodes)
            or self.process_covariance.shape != (nodes, nodes)
            or any(not np.all(np.isfinite(array)) for array in arrays)
            or np.any(self.measurement_variance <= 0)
            or self.local_residual_variance <= 0
            or self.fit_pairs <= 0
        ):
            raise ValueError("Intel event model is invalid")

    @property
    def node_count(self) -> int:
        return len(self.measurement_variance)

    def normalize(self, values: np.ndarray, observed: np.ndarray) -> np.ndarray:
        transformed = _transform(values, observed, self.transform)
        output = np.zeros_like(transformed)
        output[observed] = (
            transformed[observed] - self.transform_mean
        ) / self.transform_scale
        return output

    def native(self, normalized: np.ndarray) -> np.ndarray:
        return _inverse(
            normalized * self.transform_scale + self.transform_mean,
            self.transform,
        )

    def predict(self, state: np.ndarray) -> np.ndarray:
        return self.alpha * state + self.bias

    def predict_covariance(self, covariance: np.ndarray) -> np.ndarray:
        return self.alpha**2 * covariance + self.process_covariance

    def local_center(self, last_value: np.ndarray, age: np.ndarray) -> np.ndarray:
        powers = np.power(self.alpha, age, dtype=np.float64)
        if abs(1.0 - self.alpha) < 1.0e-12:
            offset = self.bias * age
        else:
            offset = self.bias * (1.0 - powers) / (1.0 - self.alpha)
        return powers * last_value + offset


def fit_intel_event_model(
    values: np.ndarray,
    observed: np.ndarray,
    train_indices: Iterable[int],
    *,
    transform: str,
    covariance_shrinkage: float = 0.15,
    measurement_fraction: float = 0.05,
    minimum_variance: float = 1.0e-6,
    minimum_pairs: int = 32,
) -> IntelEventModel:
    """Fit one homogeneous AR(1) and a full residual covariance on train only."""

    raw = np.asarray(values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    indices = np.sort(np.asarray(tuple(train_indices), dtype=np.int64))
    if (
        raw.ndim != 2
        or mask.shape != raw.shape
        or len(indices) < 3
        or np.any(indices < 0)
        or np.any(indices >= len(raw))
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Intel model fit arrays or indices are invalid")
    transformed = _transform(raw, mask, transform)
    train_observed = mask[indices]
    train_values = transformed[indices][train_observed]
    if len(train_values) < 100 or not np.all(np.isfinite(train_values)):
        raise ValueError("Intel model fit has insufficient finite observations")
    mean = float(train_values.mean())
    scale = float(train_values.std())
    if not np.isfinite(scale) or scale <= 1.0e-9:
        raise ValueError("Intel model fit has degenerate scale")
    normalized = np.zeros_like(transformed)
    normalized[mask] = (transformed[mask] - mean) / scale
    previous, current = indices[:-1], indices[1:]
    consecutive = current == previous + 1
    pair_mask = mask[previous] & mask[current] & consecutive[:, None]
    x, y = normalized[previous][pair_mask], normalized[current][pair_mask]
    if len(x) < 100:
        raise ValueError("Intel model fit has insufficient consecutive pairs")
    design = np.column_stack((x, np.ones(len(x))))
    coefficient = np.linalg.solve(
        design.T @ design + np.diag((1.0e-6, 0.0)), design.T @ y
    )
    alpha = float(np.clip(coefficient[0], -0.999, 0.999))
    bias = float(coefficient[1])
    residual = np.zeros_like(normalized)
    residual_mask = np.zeros_like(mask)
    residual[current] = normalized[current] - (alpha * normalized[previous] + bias)
    residual_mask[current] = pair_mask
    process, pair_counts = _pairwise_covariance(
        residual[indices],
        residual_mask[indices],
        shrinkage=covariance_shrinkage,
        minimum_variance=minimum_variance,
        minimum_pairs=minimum_pairs,
    )
    initial, _ = _pairwise_covariance(
        normalized[indices],
        mask[indices],
        shrinkage=covariance_shrinkage,
        minimum_variance=minimum_variance,
        minimum_pairs=minimum_pairs,
    )
    measurement = np.maximum(np.diag(process) * measurement_fraction, minimum_variance)
    diagonal_counts = np.diag(pair_counts)
    return IntelEventModel(
        transform=transform,
        transform_mean=mean,
        transform_scale=scale,
        alpha=alpha,
        bias=bias,
        initial_covariance=initial,
        process_covariance=process,
        measurement_variance=measurement,
        local_residual_variance=max(float(np.mean(np.diag(process))), minimum_variance),
        fit_pairs=len(x),
        pair_counts_min_median=(
            int(diagonal_counts.min()), int(np.median(pair_counts[pair_counts > 0])),
        ),
    )


def kalman_update(
    mean: np.ndarray,
    covariance: np.ndarray,
    nodes: np.ndarray,
    observations: np.ndarray,
    noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(nodes, dtype=np.int64)
    if len(selected) == 0:
        return mean.copy(), covariance.copy()
    if (
        len(np.unique(selected)) != len(selected)
        or observations.shape != selected.shape
        or noise.shape != selected.shape
        or np.any(noise <= 0)
    ):
        raise ValueError("Intel Kalman observation is invalid")
    innovation = covariance[np.ix_(selected, selected)] + np.diag(noise)
    gain = np.linalg.solve(innovation, covariance[selected, :]).T
    posterior_mean = mean + gain @ (observations - mean[selected])
    posterior = covariance - gain @ covariance[selected, :]
    posterior = (posterior + posterior.T) * 0.5
    return posterior_mean, posterior


def greedy_covariance_nodes(
    covariance: np.ndarray,
    measurement_variance: np.ndarray,
    eligible: Iterable[int],
    count: int,
) -> tuple[int, ...]:
    candidates = sorted({int(node) for node in eligible})
    if count <= 0 or count > len(candidates):
        raise ValueError("Intel covariance selection budget is invalid")
    work = covariance.copy()
    selected: list[int] = []
    for _ in range(count):
        choices = []
        for node in candidates:
            denominator = work[node, node] + measurement_variance[node]
            posterior = work - np.outer(work[:, node], work[node, :]) / denominator
            choices.append((float(np.trace(posterior)), node, posterior))
        _, node, work = min(choices, key=lambda item: (item[0], item[1]))
        selected.append(node)
        candidates.remove(node)
    return tuple(sorted(selected))


__all__ = [
    "IntelEventModel",
    "fit_intel_event_model",
    "greedy_covariance_nodes",
    "kalman_update",
]
