"""Fit-only calibration for UK-AIR London PM2.5 context mechanisms."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.indoor_spatial_patterns_context_transfer import (
    CONTEXT_GROUPS,
    FEATURE_INDICES,
    FEATURE_NAMES,
    ContextModel,
)
from autorole.data.indoor_spatial_patterns_reporting import FieldModel
from autorole.data.intel_event_model import _pairwise_covariance
from autorole.data.uk_air_london_pm25_context import _event_trace


@dataclass(frozen=True)
class UKAirContextCalibration:
    group: str
    cutoff: float
    overall_fit_sensing_ratio: float
    maximum_block_sensing_ratio: float
    minimum_block_sensing_ratio: float
    overall_cap: float
    block_cap: float
    block_steps: int
    candidate_cutoffs: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.group not in CONTEXT_GROUPS
            or not 0 <= self.cutoff <= 1
            or not 0 < self.minimum_block_sensing_ratio
            <= self.maximum_block_sensing_ratio <= self.block_cap < 1
            or not 0 < self.overall_fit_sensing_ratio <= self.overall_cap < 1
            or self.block_steps < 24
            or self.candidate_cutoffs < 10
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid UK-AIR context calibration")


def fit_missing_field_model(
    values: np.ndarray,
    observed: np.ndarray,
    *,
    covariance_shrinkage: float = 0.15,
    measurement_fraction: float = 1.0e-4,
    minimum_variance: float = 1.0e-8,
    minimum_pairs: int = 100,
) -> FieldModel:
    """Fit independent AR coefficients and pairwise residual covariance."""

    source = np.asarray(values, dtype=np.float64)
    mask = np.asarray(observed, dtype=np.bool_)
    if (
        source.ndim != 2
        or source.shape != mask.shape
        or source.shape[0] < minimum_pairs + 1
        or source.shape[1] < 2
        or np.any(mask & ~np.isfinite(source))
        or not 0 <= covariance_shrinkage < 1
        or not 0 < measurement_fraction <= 1
        or minimum_variance <= 0
        or minimum_pairs < 32
        or np.any(mask.sum(axis=0) < minimum_pairs)
    ):
        raise ValueError("invalid UK-AIR field-model fit input")
    mean = np.asarray(
        [source[mask[:, node], node].mean() for node in range(source.shape[1])]
    )
    previous = source[:-1] - mean
    current = source[1:] - mean
    pair_mask = mask[:-1] & mask[1:]
    alpha = np.empty(source.shape[1], dtype=np.float64)
    for node in range(source.shape[1]):
        valid = pair_mask[:, node]
        if int(valid.sum()) < minimum_pairs:
            raise ValueError("UK-AIR node has insufficient consecutive fit pairs")
        denominator = float(np.sum(previous[valid, node] ** 2))
        if denominator <= minimum_variance:
            raise ValueError("UK-AIR node has degenerate fit variance")
        alpha[node] = np.clip(
            np.sum(previous[valid, node] * current[valid, node]) / denominator,
            0.0,
            0.9999,
        )
    residual = np.zeros_like(source)
    residual[1:] = current - alpha * previous
    process, _ = _pairwise_covariance(
        residual[1:],
        pair_mask,
        shrinkage=covariance_shrinkage,
        minimum_variance=minimum_variance,
        minimum_pairs=minimum_pairs,
    )
    deviations = np.zeros_like(source)
    deviations[mask] = (source - mean)[mask]
    initial, _ = _pairwise_covariance(
        deviations,
        mask,
        shrinkage=covariance_shrinkage,
        minimum_variance=minimum_variance,
        minimum_pairs=minimum_pairs,
    )
    measurement = np.maximum(np.diag(process) * measurement_fraction, minimum_variance)
    return FieldModel(mean, alpha, initial, process, measurement)


def calibrate_fixed_threshold(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps: Sequence[datetime],
    field: FieldModel,
    *,
    target_report_rate: float,
) -> tuple[float, float]:
    if not 0 < target_report_rate < 1:
        raise ValueError("invalid UK-AIR report-rate target")
    denominator = int(np.asarray(observed)[1:].sum())
    if denominator < 1:
        raise ValueError("UK-AIR threshold fit has no observed targets")

    def rate(threshold: float) -> float:
        trace, _, _ = _event_trace(
            values, observed, timestamps, field, threshold, "fixed_burst1", None, None
        )
        return int(trace.reports[1:].sum()) / denominator

    high = 1.0
    while rate(high) > target_report_rate:
        high *= 4
        if high > 1.0e12:
            raise RuntimeError("UK-AIR fixed-burst threshold cannot meet target")
    low = 0.0
    for _ in range(48):
        middle = (low + high) / 2
        if rate(middle) > target_report_rate:
            low = middle
        else:
            high = middle
    return high, rate(high)


def _fit_logistic(design: np.ndarray, labels: np.ndarray, ridge: float) -> np.ndarray:
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0
    for _ in range(60):
        logits = np.clip(design @ coefficients, -30, 30)
        probability = 1 / (1 + np.exp(-logits))
        curvature = probability * (1 - probability)
        hessian = design.T @ (design * curvature[:, None]) + penalty
        gradient = design.T @ (probability - labels) + penalty @ coefficients
        update = np.linalg.solve(hessian, gradient)
        coefficients -= update
        if float(np.max(np.abs(update))) < 1.0e-9:
            break
    return coefficients


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(order), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and scores[order[stop]] == scores[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2
        start = stop
    positive = labels == 1
    positives = int(positive.sum())
    negatives = int((~positive).sum())
    if not positives or not negatives:
        raise ValueError("UK-AIR context fit needs both label classes")
    return float(
        (ranks[positive].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def fit_context_model(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps: Sequence[datetime],
    field: FieldModel,
    threshold: float,
    *,
    group: str,
    ridge: float,
) -> ContextModel:
    if group not in CONTEXT_GROUPS or ridge <= 0:
        raise ValueError("invalid UK-AIR context fit request")
    fixed, features, positions = _event_trace(
        values, observed, timestamps, field, threshold, "fixed_burst1", None, None,
        collect_group=group,
    )
    keep = np.asarray([step + 1 < len(values) for step, _ in positions])
    features = features[keep]
    retained = [row for row, include in zip(positions, keep, strict=True) if include]
    labels = np.asarray(
        [fixed.reports[step + 1, node] for step, node in retained], dtype=np.float64
    )
    if len(labels) < 100:
        raise ValueError("UK-AIR context fit has too few event examples")
    means, scales = features.mean(axis=0), features.std(axis=0)
    scales[scales < 1.0e-9] = 1
    design = np.column_stack((np.ones(len(features)), (features - means) / scales))
    coefficients = _fit_logistic(design, labels, ridge)
    probability = 1 / (1 + np.exp(-np.clip(design @ coefficients, -30, 30)))
    public = {
        "schema": "autorole.uk_air_london_pm25.context_model.v1",
        "group": group,
        "features": [FEATURE_NAMES[index] for index in FEATURE_INDICES[group]],
        "coefficients": coefficients.tolist(),
        "feature_mean": means.tolist(),
        "feature_scale": scales.tolist(),
        "fit_examples": len(labels),
        "fit_positive_fraction": float(labels.mean()),
        "fit_auc": _auc(labels, probability),
        "fit_brier": float(np.mean((probability - labels) ** 2)),
    }
    raw = json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ContextModel(
        group,
        tuple(map(float, coefficients)),
        tuple(map(float, means)),
        tuple(map(float, scales)),
        len(labels),
        float(labels.mean()),
        float(public["fit_auc"]),
        float(public["fit_brier"]),
        hashlib.sha256(raw.encode()).hexdigest(),
    )


def calibrate_context_cutoff(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps: Sequence[datetime],
    field: FieldModel,
    threshold: float,
    model: ContextModel,
    *,
    overall_cap: float,
    block_cap: float,
    block_steps: int,
    quantile_count: int,
) -> UKAirContextCalibration:
    if (
        not 0 < overall_cap <= block_cap < 1
        or block_steps < 24
        or quantile_count < 10
    ):
        raise ValueError("invalid UK-AIR context calibration request")
    fixed, features, _ = _event_trace(
        values, observed, timestamps, field, threshold, "fixed_burst1", None, None,
        collect_group=model.group,
    )
    scores = np.asarray([model.score(row) for row in features])
    cutoffs = tuple(sorted({
        *map(float, np.quantile(scores, np.linspace(0.05, 0.99, quantile_count))),
        1.0,
    }))
    candidates = []
    reference = fixed.sensing_requested[1:]
    for cutoff in cutoffs:
        trace, _, _ = _event_trace(
            values, observed, timestamps, field, threshold, model.group, model, cutoff
        )
        candidate = trace.sensing_requested[1:]
        ratios = tuple(
            int(candidate[start : start + block_steps].sum())
            / int(reference[start : start + block_steps].sum())
            for start in range(0, len(candidate), block_steps)
        )
        overall = int(candidate.sum()) / int(reference.sum())
        if overall <= overall_cap and max(ratios) <= block_cap:
            candidates.append((abs(overall - overall_cap), cutoff, overall, ratios, trace))
    if not candidates:
        raise ValueError("no UK-AIR context cutoff meets the sensing caps")
    _, cutoff, overall, ratios, trace = min(candidates, key=lambda row: (row[0], row[1]))
    return UKAirContextCalibration(
        model.group,
        float(cutoff),
        float(overall),
        float(max(ratios)),
        float(min(ratios)),
        overall_cap,
        block_cap,
        block_steps,
        len(cutoffs),
        trace.action_sha256,
    )


__all__ = [
    "UKAirContextCalibration",
    "calibrate_context_cutoff",
    "calibrate_fixed_threshold",
    "fit_context_model",
    "fit_missing_field_model",
]
