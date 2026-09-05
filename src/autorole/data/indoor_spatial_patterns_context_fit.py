"""Fit-only calibration for Indoor station-free persistence triggers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from autorole.data.indoor_spatial_patterns_context_transfer import (
    CONTEXT_GROUPS,
    FEATURE_INDICES,
    FEATURE_NAMES,
    ContextModel,
    _event_trace,
)
from autorole.data.indoor_spatial_patterns_reporting import FieldModel


@dataclass(frozen=True)
class ContextCalibration:
    group: str
    cutoff: float
    sensing_ratio_cap: float
    overall_fit_sensing_ratio: float
    maximum_block_sensing_ratio: float
    minimum_block_sensing_ratio: float
    block_steps: int
    candidate_cutoffs: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.group not in CONTEXT_GROUPS
            or not 0 <= self.cutoff <= 1
            or not 0 < self.sensing_ratio_cap < 1
            or not 0 < self.minimum_block_sensing_ratio
            <= self.maximum_block_sensing_ratio <= self.sensing_ratio_cap
            or not 0 < self.overall_fit_sensing_ratio <= self.sensing_ratio_cap
            or self.block_steps < 2
            or self.candidate_cutoffs < 2
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid Indoor context calibration")


def calibrate_event_threshold(
    values: np.ndarray,
    timestamp_us: np.ndarray,
    field: FieldModel,
    *,
    target_report_rate: float,
) -> tuple[float, float]:
    if not 0 < target_report_rate < 1:
        raise ValueError("invalid Indoor event target rate")
    denominator = (len(values) - 1) * field.node_count

    def rate(threshold: float) -> float:
        trace, _, _ = _event_trace(
            values, timestamp_us, field, threshold, "fixed_burst1", None, None
        )
        return int(trace.actions[1:].sum()) / denominator

    high = 1.0
    while rate(high) > target_report_rate:
        high *= 4
        if high > 1.0e12:
            raise RuntimeError("Indoor fixed-burst threshold cannot meet target")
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
    count_positive = int(positive.sum())
    count_negative = int((~positive).sum())
    if not count_positive or not count_negative:
        raise ValueError("Indoor context fit needs both label classes")
    return float(
        (ranks[positive].sum() - count_positive * (count_positive + 1) / 2)
        / (count_positive * count_negative)
    )


def fit_context_model(
    values: np.ndarray,
    timestamp_us: np.ndarray,
    field: FieldModel,
    threshold: float,
    *,
    group: str,
    ridge: float,
) -> ContextModel:
    if group not in CONTEXT_GROUPS or ridge <= 0:
        raise ValueError("invalid Indoor context fit request")
    fixed, features, positions = _event_trace(
        values, timestamp_us, field, threshold, "fixed_burst1", None, None,
        collect_group=group,
    )
    keep = np.asarray([step + 1 < len(values) for step, _ in positions])
    features = features[keep]
    retained = [row for row, include in zip(positions, keep, strict=True) if include]
    labels = np.asarray(
        [fixed.actions[step + 1, node] for step, node in retained],
        dtype=np.float64,
    )
    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales[scales < 1.0e-9] = 1
    design = np.column_stack((np.ones(len(features)), (features - means) / scales))
    coefficients = _fit_logistic(design, labels, ridge)
    probabilities = 1 / (1 + np.exp(-np.clip(design @ coefficients, -30, 30)))
    public = {
        "schema": "autorole.indoor_spatial.context_model.v1",
        "group": group,
        "features": [FEATURE_NAMES[index] for index in FEATURE_INDICES[group]],
        "coefficients": coefficients.tolist(),
        "feature_mean": means.tolist(),
        "feature_scale": scales.tolist(),
        "fit_examples": len(labels),
        "fit_positive_fraction": float(labels.mean()),
        "fit_auc": _auc(labels, probabilities),
        "fit_brier": float(np.mean((probabilities - labels) ** 2)),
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
    timestamp_us: np.ndarray,
    field: FieldModel,
    threshold: float,
    model: ContextModel,
    *,
    sensing_ratio_cap: float,
    block_steps: int,
    quantile_count: int,
) -> ContextCalibration:
    if not 0 < sensing_ratio_cap < 1 or block_steps < 2 or quantile_count < 10:
        raise ValueError("invalid Indoor context calibration request")
    fixed, features, _ = _event_trace(
        values, timestamp_us, field, threshold, "fixed_burst1", None, None,
        collect_group=model.group,
    )
    scores = np.asarray([model.score(row) for row in features])
    cutoffs = tuple(sorted({
        *map(float, np.quantile(scores, np.linspace(0.05, 0.99, quantile_count))),
        1.0,
    }))
    candidates = []
    reference = fixed.active[1:]
    for cutoff in cutoffs:
        trace, _, _ = _event_trace(
            values, timestamp_us, field, threshold, model.group, model, cutoff
        )
        candidate = trace.active[1:]
        ratios = tuple(
            int(candidate[start : start + block_steps].sum())
            / int(reference[start : start + block_steps].sum())
            for start in range(0, len(candidate), block_steps)
        )
        overall = int(candidate.sum()) / int(reference.sum())
        if max(ratios) <= sensing_ratio_cap:
            candidates.append(
                (abs(overall - sensing_ratio_cap), cutoff, overall, ratios, trace)
            )
    if not candidates:
        raise ValueError("no Indoor context cutoff meets the fit sensing cap")
    _, cutoff, overall, ratios, trace = min(candidates, key=lambda row: (row[0], row[1]))
    return ContextCalibration(
        model.group,
        float(cutoff),
        sensing_ratio_cap,
        float(overall),
        float(max(ratios)),
        float(min(ratios)),
        block_steps,
        len(cutoffs),
        trace.action_sha256,
    )


__all__ = [
    "ContextCalibration",
    "calibrate_context_cutoff",
    "calibrate_event_threshold",
    "fit_context_model",
]
