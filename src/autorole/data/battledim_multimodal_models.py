"""Causal multimodal feature views for BattLeDIM data-sufficiency diagnosis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autorole.data.battledim import BattLeDIMAuxiliaryData
from autorole.data.battledim_multimodal_config import CHANGE_LAGS, VIEW_ROSTER


@dataclass(frozen=True)
class WhitenedFeatureTrace:
    view: str
    lag_steps: int
    feature_count: int
    score: np.ndarray
    pressure_location: np.ndarray
    diagnostics: dict[str, float | int]

    def __post_init__(self) -> None:
        if (
            self.view not in VIEW_ROSTER
            or self.lag_steps not in CHANGE_LAGS
            or self.feature_count < 1
            or self.score.ndim != 1
            or self.pressure_location.shape != self.score.shape
            or not np.all(np.isfinite(self.score))
            or np.any(self.score < 0.0)
            or np.any(self.pressure_location < 0)
        ):
            raise ValueError("BattLeDIM multimodal feature trace is invalid")


def causal_lag_change(values: np.ndarray, lag_steps: int, *, past_minus_current: bool) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or lag_steps < 1
        or lag_steps >= len(source)
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("BattLeDIM causal-change input is invalid")
    changed = np.zeros_like(source)
    delta = source[:-lag_steps] - source[lag_steps:]
    changed[lag_steps:] = delta if past_minus_current else -delta
    return changed


def fit_robust_standardization(
    values: np.ndarray,
    *,
    fit_start: int,
    fit_stop: int,
    minimum_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or not 0 <= fit_start < fit_stop <= len(source)
        or minimum_scale <= 0.0
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("BattLeDIM robust-standardization input is invalid")
    fitted = source[fit_start:fit_stop]
    center = np.median(fitted, axis=0)
    scale = np.maximum(
        np.median(np.abs(fitted - center[None, :]), axis=0) * 1.4826,
        float(minimum_scale),
    )
    standardized = (source - center[None, :]) / scale[None, :]
    if not np.all(np.isfinite(standardized)):
        raise RuntimeError("BattLeDIM robust standardization produced nonfinite values")
    return standardized, center, scale


def _selected_auxiliary(
    auxiliary: BattLeDIMAuxiliaryData,
    view: str,
) -> tuple[np.ndarray, int]:
    pieces: list[np.ndarray] = []
    if "demand" in view:
        pieces.append(np.asarray(auxiliary.demands_lph, dtype=np.float64))
    if "flow" in view:
        pieces.append(np.asarray(auxiliary.flows_m3h, dtype=np.float64))
    if "level" in view:
        pieces.append(np.asarray(auxiliary.levels_m, dtype=np.float64))
    if view == "pressure_only":
        return np.empty((len(auxiliary.timestamps), 0), dtype=np.float64), 0
    if not pieces:
        raise ValueError(f"unsupported BattLeDIM modality view: {view}")
    result = np.concatenate(pieces, axis=1)
    return result, result.shape[1]


def build_whitened_feature_trace(
    pressure: np.ndarray,
    auxiliary: BattLeDIMAuxiliaryData,
    *,
    view: str,
    lag_steps: int,
    clean_fit_stop: int,
    minimum_scale: float,
    covariance_shrinkage: float,
    chunk_size: int = 4096,
) -> WhitenedFeatureTrace:
    values = np.asarray(pressure, dtype=np.float64)
    if (
        view not in VIEW_ROSTER
        or lag_steps not in CHANGE_LAGS
        or values.ndim != 2
        or len(values) != len(auxiliary.timestamps)
        or values.shape[1] < 2
        or not lag_steps < clean_fit_stop <= len(values)
        or not 0.0 <= covariance_shrinkage < 1.0
        or chunk_size < 1
    ):
        raise ValueError("BattLeDIM multimodal trace boundary is invalid")
    pressure_change = causal_lag_change(values, lag_steps, past_minus_current=True)
    pressure_z, _, _ = fit_robust_standardization(
        pressure_change,
        fit_start=lag_steps,
        fit_stop=clean_fit_stop,
        minimum_scale=minimum_scale,
    )
    auxiliary_values, auxiliary_count = _selected_auxiliary(auxiliary, view)
    if auxiliary_count:
        auxiliary_change = causal_lag_change(
            auxiliary_values, lag_steps, past_minus_current=False
        )
        auxiliary_z, _, _ = fit_robust_standardization(
            auxiliary_change,
            fit_start=lag_steps,
            fit_stop=clean_fit_stop,
            minimum_scale=minimum_scale,
        )
        features = np.concatenate((pressure_z, auxiliary_z), axis=1)
    else:
        features = pressure_z
    fitted = features[lag_steps:clean_fit_stop]
    covariance = np.atleast_2d(np.cov(fitted, rowvar=False, ddof=1))
    covariance = (1.0 - covariance_shrinkage) * covariance + covariance_shrinkage * np.eye(
        features.shape[1]
    )
    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.all(np.isfinite(eigenvalues)) or np.min(eigenvalues) <= 0.0:
        raise ValueError("BattLeDIM multimodal covariance is not positive definite")
    precision = np.linalg.inv(covariance)
    score = np.empty(len(features), dtype=np.float64)
    location = np.empty(len(features), dtype=np.int16)
    pressure_count = values.shape[1]
    for start in range(0, len(features), chunk_size):
        stop = min(start + chunk_size, len(features))
        block = features[start:stop]
        projected = block @ precision
        squared = np.sum(block * projected, axis=1)
        score[start:stop] = np.sqrt(np.maximum(0.0, squared) / features.shape[1])
        contribution = np.abs(block[:, :pressure_count] * projected[:, :pressure_count])
        location[start:stop] = np.argmax(contribution, axis=1)
    descending = eigenvalues[::-1]
    total = float(np.sum(descending))
    effective_rank = total * total / float(np.sum(descending * descending))
    return WhitenedFeatureTrace(
        view=view,
        lag_steps=lag_steps,
        feature_count=features.shape[1],
        score=score,
        pressure_location=location,
        diagnostics={
            "pressure_features": pressure_count,
            "auxiliary_features": auxiliary_count,
            "clean_fit_rows": clean_fit_stop - lag_steps,
            "covariance_effective_rank": effective_rank,
            "covariance_pc1_fraction": float(descending[0] / total),
            "covariance_first4_fraction": float(np.sum(descending[:4]) / total),
        },
    )


__all__ = [
    "WhitenedFeatureTrace",
    "build_whitened_feature_trace",
    "causal_lag_change",
    "fit_robust_standardization",
]
