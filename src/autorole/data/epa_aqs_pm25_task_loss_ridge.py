"""Weighted ridge primitives shared by the bounded EPA factorial implementation."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable, Mapping

import numpy as np


@dataclass
class RidgeStats:
    weight: float
    x_sum: np.ndarray
    xx_sum: np.ndarray
    y_sum: float
    xy_sum: np.ndarray
    x_min: np.ndarray
    x_max: np.ndarray


def _empty_stats(features: int) -> RidgeStats:
    return RidgeStats(
        0.0,
        np.zeros(features, dtype=np.float64),
        np.zeros((features, features), dtype=np.float64),
        0.0,
        np.zeros(features, dtype=np.float64),
        np.full(features, np.inf),
        np.full(features, -np.inf),
    )


def _update_stats(
    stats: RidgeStats, x: np.ndarray, y: np.ndarray, weights: np.ndarray,
) -> None:
    stats.weight += float(weights.sum())
    stats.x_sum += x.T @ weights
    stats.xx_sum += x.T @ (weights[:, None] * x)
    stats.y_sum += float(weights @ y)
    stats.xy_sum += x.T @ (weights * y)
    positive = x[weights > 0]
    if len(positive):
        stats.x_min = np.minimum(stats.x_min, positive.min(axis=0))
        stats.x_max = np.maximum(stats.x_max, positive.max(axis=0))


def _combine_stats(rows: Iterable[RidgeStats]) -> RidgeStats:
    rows = tuple(rows)
    if not rows:
        raise ValueError("decoder fit received no fold statistics")
    result = _empty_stats(len(rows[0].x_sum))
    for row in rows:
        result.weight += row.weight
        result.x_sum += row.x_sum
        result.xx_sum += row.xx_sum
        result.y_sum += row.y_sum
        result.xy_sum += row.xy_sum
        result.x_min = np.minimum(result.x_min, row.x_min)
        result.x_max = np.maximum(result.x_max, row.x_max)
    if result.weight <= 0:
        raise ValueError("decoder fit has zero total weight")
    return result


def _fit_stats(stats: RidgeStats, alpha: float) -> dict[str, np.ndarray]:
    if alpha <= 0 or stats.weight <= 0:
        raise ValueError("invalid decoder ridge fit")
    mean = stats.x_sum / stats.weight
    variance = np.diag(stats.xx_sum) / stats.weight - mean * mean
    scale = np.sqrt(np.maximum(variance, 0.0))
    constant = stats.x_min == stats.x_max
    scale[constant | (scale == 0)] = 1.0
    centered_xx = stats.xx_sum - stats.weight * np.outer(mean, mean)
    centered_xx[constant, :] = 0
    centered_xx[:, constant] = 0
    ztz = centered_xx / np.outer(scale, scale)
    zty = (stats.xy_sum - mean * stats.y_sum) / scale
    zty[constant] = 0
    weights = np.linalg.solve(ztz + alpha * np.eye(len(mean)), zty)
    return {
        "mean": mean,
        "scale": scale,
        "weights": weights,
        "intercept": np.asarray(stats.y_sum / stats.weight),
    }


def weighted_ridge(
    x: np.ndarray, y: np.ndarray, row_weights: np.ndarray, alpha: float,
) -> dict[str, np.ndarray]:
    """Weighted standardized ridge for selector fitting and small reference checks."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    row_weights = np.asarray(row_weights, dtype=np.float64)
    if (
        x.ndim != 2
        or y.ndim not in (1, 2)
        or len(x) != len(y)
        or row_weights.shape != (len(x),)
        or np.any(row_weights < 0)
        or not len(x)
        or row_weights.sum() <= 0
        or alpha <= 0
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or not np.all(np.isfinite(row_weights))
    ):
        raise ValueError("invalid weighted ridge rows")
    mean = np.average(x[:, 1:], axis=0, weights=row_weights)
    scale = np.sqrt(
        np.average((x[:, 1:] - mean) ** 2, axis=0, weights=row_weights)
    )
    positive = x[row_weights > 0, 1:]
    constant = positive.min(axis=0) == positive.max(axis=0)
    scale[constant | (scale == 0)] = 1.0
    z = (x[:, 1:] - mean) / scale
    z[:, constant] = 0
    intercept = np.average(y, axis=0, weights=row_weights)
    centered = y - intercept
    weighted = (
        row_weights * centered
        if centered.ndim == 1
        else row_weights[:, None] * centered
    )
    coefficients = np.linalg.solve(
        z.T @ (row_weights[:, None] * z) + alpha * np.eye(z.shape[1]),
        z.T @ weighted,
    )
    return {
        "mean": mean,
        "scale": scale,
        "weights": coefficients,
        "intercept": np.asarray(intercept),
    }


def predict(
    model: Mapping[str, np.ndarray], x: np.ndarray, *, clip: bool = True,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    value = (
        (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
        @ np.asarray(model["weights"])
        + np.asarray(model["intercept"])
    )
    if not np.all(np.isfinite(value)):
        raise ValueError("nonfinite masked-decoder prediction")
    return np.clip(value, 0.0, 1.0) if clip else value


def model_fingerprint(model: Mapping[str, np.ndarray], *extra: object) -> str:
    digest = sha256()
    for key in ("mean", "scale", "weights", "intercept"):
        value = np.asarray(model[key])
        digest.update(key.encode())
        digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    for value in extra:
        digest.update(repr(value).encode())
    return digest.hexdigest()
