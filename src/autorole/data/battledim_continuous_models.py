"""Causal pressure features and selected-reporter statistics for BattLeDIM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from autorole.data.battledim_matched_detection import (
    causal_rolling_tail_scores,
    round_robin_mask,
)
from autorole.data.battledim_ordered_graph import exact_top_k_mask
from autorole.data.battledim_reporting_opportunity import causal_seasonal_innovations


@dataclass(frozen=True)
class ContinuousFeatureModels:
    """Train-fitted arrays needed by each statistic family."""

    local_tail_scores: np.ndarray
    signed_seasonal_drop_z: np.ndarray
    seasonal_correlation: np.ndarray
    pairwise_intercept: np.ndarray
    pairwise_slope: np.ndarray
    pairwise_scale: np.ndarray


def _validate_pressure(pressure: np.ndarray) -> np.ndarray:
    values = np.asarray(pressure, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("BattLeDIM pressure matrix is invalid")
    return values


def _robust_scale(values: np.ndarray, axis: int, minimum: float) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=axis)
    expanded = np.expand_dims(center, axis=axis)
    scale = np.maximum(
        np.median(np.abs(values - expanded), axis=axis) * 1.4826,
        float(minimum),
    )
    return center, scale


def _signed_seasonal_drop(
    values: np.ndarray,
    *,
    season_steps: int,
    alpha: float,
) -> np.ndarray:
    result = np.zeros_like(values)
    bias = np.zeros(values.shape[1], dtype=np.float64)
    for step in range(season_steps, len(values)):
        seasonal = values[step - season_steps]
        result[step] = seasonal + bias - values[step]
        bias = (1.0 - alpha) * bias + alpha * (values[step] - seasonal)
    return result


def _fit_pairwise_regression(
    clean: np.ndarray, minimum_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(clean, axis=0)
    centered = clean - mean
    covariance_sum = centered.T @ centered
    denominator = np.diag(covariance_sum)
    if np.any(denominator <= 0.0):
        raise ValueError("BattLeDIM clean pressure has a constant sensor")
    slope = covariance_sum / denominator[None, :]
    intercept = mean[:, None] - slope * mean[None, :]
    residual = clean[:, :, None] - (
        intercept[None, :, :] + slope[None, :, :] * clean[:, None, :]
    )
    _, scale = _robust_scale(residual, axis=0, minimum=minimum_scale)
    diagonal = np.arange(clean.shape[1])
    intercept[diagonal, diagonal] = 0.0
    slope[diagonal, diagonal] = 1.0
    scale[diagonal, diagonal] = 1.0
    return intercept, slope, scale


def fit_continuous_feature_models(
    pressure: np.ndarray,
    *,
    season_steps: int,
    clean_stop_step: int,
    fit_stop_step: int,
    local_tail_history_steps: int,
    alpha: float,
    minimum_scale: float,
    covariance_shrinkage: float,
) -> ContinuousFeatureModels:
    """Fit only declared prefixes and produce causal features for the whole 2018 stream."""

    values = _validate_pressure(pressure)
    if (
        not season_steps < clean_stop_step <= fit_stop_step < len(values)
        or local_tail_history_steps < 1
        or not 0.0 < alpha < 1.0
        or minimum_scale <= 0.0
        or not 0.0 <= covariance_shrinkage < 1.0
    ):
        raise ValueError("BattLeDIM feature-fit boundary is invalid")
    positive_drop = causal_seasonal_innovations(
        values,
        season_steps=season_steps,
        fit_stop=fit_stop_step,
        alpha=alpha,
        minimum_scale=minimum_scale,
    )
    local_tail = causal_rolling_tail_scores(
        positive_drop,
        steps=np.arange(season_steps + 1, len(values), dtype=np.int64),
        history_steps=local_tail_history_steps,
        earliest_history_step=season_steps,
    )
    signed_drop = _signed_seasonal_drop(values, season_steps=season_steps, alpha=alpha)
    clean_drop = signed_drop[season_steps:clean_stop_step]
    center, scale = _robust_scale(clean_drop, axis=0, minimum=minimum_scale)
    signed_z = (signed_drop - center[None, :]) / scale[None, :]
    clean_z = signed_z[season_steps:clean_stop_step]
    correlation = np.cov(clean_z, rowvar=False, ddof=1)
    correlation = (1.0 - covariance_shrinkage) * correlation + (
        covariance_shrinkage * np.eye(values.shape[1])
    )
    if not np.all(np.isfinite(correlation)) or np.min(np.linalg.eigvalsh(correlation)) <= 0.0:
        raise ValueError("BattLeDIM shrinkage covariance is not positive definite")
    intercept, slope, pair_scale = _fit_pairwise_regression(
        values[:clean_stop_step], minimum_scale
    )
    return ContinuousFeatureModels(
        local_tail_scores=local_tail,
        signed_seasonal_drop_z=signed_z,
        seasonal_correlation=correlation,
        pairwise_intercept=intercept,
        pairwise_slope=slope,
        pairwise_scale=pair_scale,
    )


def _indices_from_mask(mask: np.ndarray, k: int) -> np.ndarray:
    selected = np.asarray(mask, dtype=bool)
    if selected.ndim != 2 or k < 1 or np.any(np.sum(selected, axis=1) != k):
        raise ValueError("BattLeDIM selector mask is not exact K")
    rows = np.empty((len(selected), k), dtype=np.int16)
    for step in range(len(selected)):
        rows[step] = np.flatnonzero(selected[step])
    return rows


def selector_indices(
    local_tail_scores: np.ndarray,
    *,
    kind: str,
    reports_per_step: int,
    static_subset: Iterable[int],
) -> np.ndarray:
    scores = np.asarray(local_tail_scores, dtype=np.float64)
    if scores.ndim != 2 or not 0 < reports_per_step < scores.shape[1]:
        raise ValueError("BattLeDIM selector inputs are invalid")
    if kind == "fit_detection_static_k4":
        subset = tuple(int(value) for value in static_subset)
        if len(subset) != reports_per_step or len(set(subset)) != len(subset):
            raise ValueError("BattLeDIM static selector roster is invalid")
        mask = np.zeros_like(scores, dtype=bool)
        mask[:, subset] = True
    elif kind == "deterministic_round_robin_k4":
        mask = round_robin_mask(scores.shape, reports_per_step)
    elif kind == "causal_current_local_tail_top4":
        mask = exact_top_k_mask(scores, reports_per_step)
    else:
        raise ValueError(f"unsupported BattLeDIM selector: {kind}")
    return _indices_from_mask(mask, reports_per_step)


def score_local_tail(
    local_tail_scores: np.ndarray, selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(local_tail_scores, dtype=np.float64)
    chosen = np.asarray(selected, dtype=np.int64)
    if chosen.ndim != 2 or len(chosen) != len(scores):
        raise ValueError("BattLeDIM local-tail selection is invalid")
    rows = np.arange(len(scores))[:, None]
    values = scores[rows, chosen]
    winner = np.argmax(values, axis=1)
    return np.max(values, axis=1), chosen[np.arange(len(chosen)), winner]


def score_pairwise_mre(
    pressure: np.ndarray,
    selected: np.ndarray,
    models: ContinuousFeatureModels,
    *,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the LILA pairwise-MRE location rule to only the selected reporters."""

    values = _validate_pressure(pressure)
    chosen = np.asarray(selected, dtype=np.int64)
    if (
        chosen.ndim != 2
        or len(chosen) != len(values)
        or chosen.shape[1] < 2
        or np.any(chosen < 0)
        or np.any(chosen >= values.shape[1])
        or chunk_size < 1
    ):
        raise ValueError("BattLeDIM pairwise-MRE selection is invalid")
    statistic = np.empty(len(values), dtype=np.float64)
    location = np.empty(len(values), dtype=np.int16)
    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        index = chosen[start:stop]
        observed = values[np.arange(start, stop)[:, None], index]
        intercept = models.pairwise_intercept[index[:, :, None], index[:, None, :]]
        slope = models.pairwise_slope[index[:, :, None], index[:, None, :]]
        scale = models.pairwise_scale[index[:, :, None], index[:, None, :]]
        residual = (observed[:, :, None] - (intercept + slope * observed[:, None, :])) / scale
        diagonal = np.arange(index.shape[1])
        residual[:, diagonal, diagonal] = 0.0
        votes = np.sum(np.sign(residual), axis=1)
        winner = np.argmax(votes, axis=1)
        column = np.take_along_axis(residual, winner[:, None, None], axis=2)[:, :, 0]
        statistic[start:stop] = np.linalg.norm(column, axis=1) / np.sqrt(index.shape[1] - 1)
        location[start:stop] = index[np.arange(len(index)), winner]
    return statistic, location


def score_correlated_hotelling(
    models: ContinuousFeatureModels,
    selected: np.ndarray,
    *,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    chosen = np.asarray(selected, dtype=np.int64)
    z = np.asarray(models.signed_seasonal_drop_z, dtype=np.float64)
    if (
        chosen.ndim != 2
        or len(chosen) != len(z)
        or chosen.shape[1] < 1
        or np.any(chosen < 0)
        or np.any(chosen >= z.shape[1])
        or chunk_size < 1
    ):
        raise ValueError("BattLeDIM Hotelling selection is invalid")
    canonical = np.sort(chosen, axis=1)
    unique, inverse = np.unique(canonical, axis=0, return_inverse=True)
    sub_covariance = models.seasonal_correlation[
        unique[:, :, None], unique[:, None, :]
    ]
    precision = np.linalg.inv(sub_covariance)
    statistic = np.empty(len(z), dtype=np.float64)
    location = np.empty(len(z), dtype=np.int16)
    for start in range(0, len(z), chunk_size):
        stop = min(start + chunk_size, len(z))
        index = canonical[start:stop]
        observed = z[np.arange(start, stop)[:, None], index]
        precision_times_value = np.einsum(
            "bij,bj->bi", precision[inverse[start:stop]], observed, optimize=True
        )
        squared = np.sum(observed * precision_times_value, axis=1)
        statistic[start:stop] = np.sqrt(np.maximum(0.0, squared) / index.shape[1])
        contribution = np.abs(observed * precision_times_value)
        winner = np.argmax(contribution, axis=1)
        location[start:stop] = index[np.arange(len(index)), winner]
    return statistic, location


def selection_diagnostics(selected: np.ndarray) -> dict[str, float | int]:
    chosen = np.sort(np.asarray(selected, dtype=np.int64), axis=1)
    if chosen.ndim != 2 or len(chosen) < 1:
        raise ValueError("BattLeDIM selection diagnostics are invalid")
    changed = np.concatenate(([True], np.any(chosen[1:] != chosen[:-1], axis=1)))
    starts = np.flatnonzero(changed)
    dwell = np.diff(np.append(starts, len(chosen)))
    return {
        "selection_change_steps": int(max(0, len(starts) - 1)),
        "selection_change_rate": float(max(0, len(starts) - 1) / max(1, len(chosen) - 1)),
        "mean_selection_dwell_steps": float(np.mean(dwell)),
        "minimum_selection_dwell_steps": int(np.min(dwell)),
        "unique_selected_subsets": int(len({tuple(row) for row in chosen.tolist()})),
    }


__all__ = [
    "ContinuousFeatureModels",
    "fit_continuous_feature_models",
    "score_correlated_hotelling",
    "score_local_tail",
    "score_pairwise_mre",
    "selection_diagnostics",
    "selector_indices",
]
