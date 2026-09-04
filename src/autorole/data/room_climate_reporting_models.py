"""Small deterministic models for source-native Room Climate reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


def _sigmoid(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float64)
    positive = values >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def group_balanced_weights(groups: np.ndarray) -> np.ndarray:
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if groups.ndim != 1 or len(groups) < 2 or len(unique) < 2:
        raise ValueError("group-balanced fitting requires at least two groups")
    result = np.empty(len(groups), dtype=np.float64)
    for group in unique:
        chosen = groups == group
        result[chosen] = len(groups) / (len(unique) * int(np.count_nonzero(chosen)))
    return result


@dataclass(frozen=True)
class FeatureNormalizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean):
            raise ValueError("Room Climate normalizer feature shape changed")
        result = (values - self.mean) / self.scale
        if not np.isfinite(result).all():
            raise ValueError("Room Climate normalization produced nonfinite values")
        return result

    def manifest(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


def fit_normalizer(values: np.ndarray) -> FeatureNormalizer:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("Room Climate normalizer inputs are invalid")
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1.0e-8] = 1.0
    mean.setflags(write=False)
    scale.setflags(write=False)
    return FeatureNormalizer(mean, scale)


@dataclass(frozen=True)
class RidgeLogistic:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    iterations: int
    converged: bool

    def predict(self, features: np.ndarray, clip: tuple[float, float]) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("Room Climate decoder feature shape changed")
        design = np.concatenate(
            ((features - self.mean) / self.scale, np.ones((len(features), 1))), axis=1
        )
        result = np.clip(_sigmoid(design @ self.coefficients), clip[0], clip[1])
        if not np.isfinite(result).all():
            raise ValueError("Room Climate decoder produced nonfinite probabilities")
        return result

    def manifest(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "iterations": self.iterations,
            "converged": self.converged,
        }


def fit_grouped_ridge_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    ridge: float,
    maximum_iterations: int,
    tolerance: float,
) -> RidgeLogistic:
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    groups = np.asarray(groups)
    if (
        features.ndim != 2
        or features.shape[1] < 1
        or labels.shape != (len(features),)
        or groups.shape != (len(features),)
        or not np.isfinite(features).all()
        or not np.all(np.isin(labels, (0, 1)))
        or len(np.unique(labels)) != 2
        or ridge <= 0.0
        or maximum_iterations < 1
        or tolerance <= 0.0
    ):
        raise ValueError("Room Climate grouped-logistic inputs are invalid")
    weights = group_balanced_weights(groups)
    mean = np.average(features, axis=0, weights=weights)
    variance = np.average(np.square(features - mean), axis=0, weights=weights)
    scale = np.sqrt(variance)
    scale[scale < 1.0e-8] = 1.0
    design = np.concatenate(
        ((features - mean) / scale, np.ones((len(features), 1))), axis=1
    )
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    prevalence = float(np.clip(np.average(labels, weights=weights), 1e-6, 1.0 - 1e-6))
    coefficients[-1] = np.log(prevalence / (1.0 - prevalence))
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0

    def objective(candidate: np.ndarray) -> float:
        logits = design @ candidate
        return float(
            np.sum(weights * (np.logaddexp(0.0, logits) - labels * logits))
            + 0.5 * np.sum(penalty * np.square(candidate))
        )

    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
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
        if float(np.max(np.abs(multiplier * step))) <= tolerance:
            converged = True
            break
    if not np.isfinite(coefficients).all():
        raise RuntimeError("Room Climate decoder fit produced nonfinite coefficients")
    for value in (mean, scale, coefficients):
        value.setflags(write=False)
    return RidgeLogistic(mean, scale, coefficients, iteration, converged)


@dataclass(frozen=True)
class RidgeValueModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("Room Climate value-model feature shape changed")
        design = np.concatenate(
            ((features - self.mean) / self.scale, np.ones((len(features), 1))), axis=1
        )
        result = design @ self.coefficients
        if not np.isfinite(result).all():
            raise ValueError("Room Climate value model produced nonfinite scores")
        return result

    def manifest(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
        }


def fit_grouped_ridge_value(
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    *,
    ridge: float,
) -> RidgeValueModel:
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    groups = np.asarray(groups)
    if (
        features.ndim != 2
        or targets.shape != (len(features),)
        or groups.shape != (len(features),)
        or not np.isfinite(features).all()
        or not np.isfinite(targets).all()
        or ridge <= 0.0
    ):
        raise ValueError("Room Climate value-model inputs are invalid")
    weights = group_balanced_weights(groups)
    mean = np.average(features, axis=0, weights=weights)
    scale = np.sqrt(np.average(np.square(features - mean), axis=0, weights=weights))
    scale[scale < 1.0e-8] = 1.0
    design = np.concatenate(
        ((features - mean) / scale, np.ones((len(features), 1))), axis=1
    )
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0
    weighted = design * weights[:, None]
    system = design.T @ weighted
    system[np.diag_indices_from(system)] += penalty
    coefficients = np.linalg.solve(system, design.T @ (weights * targets))
    if not np.isfinite(coefficients).all():
        raise RuntimeError("Room Climate value-model fit produced nonfinite coefficients")
    for value in (mean, scale, coefficients):
        value.setflags(write=False)
    return RidgeValueModel(mean, scale, coefficients)


def evenly_spaced_indices(length: int, maximum: int) -> np.ndarray:
    if length < 1 or maximum < 1:
        raise ValueError("Room Climate fit-row limits are invalid")
    if length <= maximum:
        return np.arange(length, dtype=np.int64)
    result = np.unique(np.rint(np.linspace(0, length - 1, maximum)).astype(np.int64))
    if len(result) != maximum:
        raise RuntimeError("Room Climate deterministic subsampling changed")
    return result


def concatenate_sampled(
    values: Iterable[np.ndarray], maximum_per_group: int
) -> tuple[np.ndarray, np.ndarray]:
    arrays = tuple(np.asarray(value) for value in values)
    rows = []
    groups = []
    for group, value in enumerate(arrays):
        chosen = evenly_spaced_indices(len(value), maximum_per_group)
        rows.append(value[chosen])
        groups.append(np.full(len(chosen), group, dtype=np.int64))
    return np.concatenate(rows), np.concatenate(groups)


__all__ = [
    "FeatureNormalizer",
    "RidgeLogistic",
    "RidgeValueModel",
    "concatenate_sampled",
    "evenly_spaced_indices",
    "fit_grouped_ridge_logistic",
    "fit_grouped_ridge_value",
    "fit_normalizer",
    "group_balanced_weights",
]
