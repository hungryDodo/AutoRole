"""Fit-only continuous material-error age metrics for Intel predictions.

The discrete AoII literature resets age when source and estimate agree exactly.
Continuous temperatures almost never agree exactly, so this module uses a
fit-only native-unit tolerance and reports the resulting construction plainly as
``material_error_age`` rather than claiming an unmodified discrete AoII metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from autorole.data.intel_event_attribution import DecodedTrace
from autorole.data.intel_event_model import IntelEventModel


@dataclass(frozen=True)
class MaterialTolerance:
    """One tolerance fitted from consecutive native values in the fit interval."""

    quantile: float
    value_c: float
    fit_pairs: int

    def __post_init__(self) -> None:
        if (
            not 0.0 < self.quantile < 1.0
            or not np.isfinite(self.value_c)
            or self.value_c <= 0.0
            or self.fit_pairs < 32
        ):
            raise ValueError("Intel material-error tolerance is invalid")

    @property
    def id(self) -> str:
        return f"fit_q{int(round(self.quantile * 100)):02d}"


def _ordered_indices(indices: Iterable[int], length: int) -> np.ndarray:
    ordered = np.asarray(tuple(indices), dtype=np.int64)
    if (
        len(ordered) < 3
        or ordered[0] < 0
        or ordered[-1] >= length
        or np.any(ordered[1:] != ordered[:-1] + 1)
    ):
        raise ValueError("Intel material-error fit interval must be contiguous")
    return ordered


def fit_material_tolerances(
    raw_values: np.ndarray,
    observed: np.ndarray,
    fit_indices: Iterable[int],
    quantiles: Sequence[float],
) -> tuple[MaterialTolerance, ...]:
    """Fit tolerances from absolute one-step native changes, never scored rows."""

    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    requested = tuple(map(float, quantiles))
    if (
        values.ndim != 2
        or mask.shape != values.shape
        or not requested
        or tuple(sorted(set(requested))) != requested
        or any(not 0.0 < value < 1.0 for value in requested)
    ):
        raise ValueError("Intel material-error tolerance input is invalid")
    indices = _ordered_indices(fit_indices, len(values))
    left, right = indices[:-1], indices[1:]
    paired = mask[left] & mask[right]
    changes = np.abs(values[right] - values[left])[paired]
    changes = changes[np.isfinite(changes)]
    if len(changes) < 32:
        raise ValueError("Intel material-error tolerance has too few fit pairs")
    fitted = tuple(
        MaterialTolerance(float(q), float(np.quantile(changes, q)), len(changes))
        for q in requested
    )
    if len({row.id for row in fitted}) != len(fitted):
        raise ValueError("Intel material-error tolerance IDs collide")
    return fitted


def _threshold_metrics(
    errors: np.ndarray,
    target_mask: np.ndarray,
    tolerance: MaterialTolerance,
    *,
    block_steps: int,
) -> dict[str, object]:
    steps, nodes = errors.shape
    ages = np.zeros(nodes, dtype=np.int64)
    age_rows = np.zeros_like(errors, dtype=np.int64)
    episode_count = 0
    per_node = [
        {"observed": 0, "material": 0, "age_sum": 0, "weighted_excess_sum": 0.0}
        for _ in range(nodes)
    ]
    for step in range(steps):
        visible = target_mask[step]
        material = visible & (errors[step] > tolerance.value_c)
        episode_count += int(np.sum(material & (ages == 0)))
        ages[~visible | ~material] = 0
        ages[material] += 1
        age_rows[step] = ages
        excess = np.maximum(errors[step] - tolerance.value_c, 0.0)
        for node in range(nodes):
            if not visible[node]:
                continue
            row = per_node[node]
            row["observed"] += 1
            if material[node]:
                row["material"] += 1
                row["age_sum"] += int(ages[node])
                row["weighted_excess_sum"] += float(excess[node] * ages[node])
    observed_n = int(target_mask.sum())
    material_mask = target_mask & (errors > tolerance.value_c)
    material_n = int(material_mask.sum())
    if observed_n <= 0 or material_n <= 0:
        raise ValueError("Intel material-error denominator is empty")
    excess = np.maximum(errors - tolerance.value_c, 0.0)
    weighted = excess * age_rows
    blocks = []
    for start in range(0, steps, block_steps):
        stop = min(start + block_steps, steps)
        subset = target_mask[start:stop]
        count = int(subset.sum())
        if count:
            blocks.append({
                "start_offset": start,
                "stop_offset": stop,
                "observed": count,
                "material": int(material_mask[start:stop].sum()),
                "age_sum": int(age_rows[start:stop][subset].sum()),
                "weighted_excess_sum_c_steps": float(weighted[start:stop][subset].sum()),
            })
    material_ages = age_rows[material_mask]
    return {
        "id": tolerance.id,
        "fit_quantile": tolerance.quantile,
        "tolerance_c": tolerance.value_c,
        "fit_pairs": tolerance.fit_pairs,
        "observed_cells": observed_n,
        "material_cells": material_n,
        "material_fraction": material_n / observed_n,
        "episode_count": episode_count,
        "mean_material_age_all_observed_steps": float(age_rows[target_mask].mean()),
        "mean_material_age_when_incorrect_steps": float(material_ages.mean()),
        "p95_material_age_when_incorrect_steps": float(np.quantile(material_ages, 0.95)),
        "maximum_material_age_steps": int(material_ages.max()),
        "mean_excess_absolute_error_c": float(excess[target_mask].mean()),
        "mean_age_weighted_excess_c_steps": float(weighted[target_mask].mean()),
        "blocks": blocks,
        "per_node": [
            {
                "node": node,
                **row,
                "material_fraction": row["material"] / row["observed"] if row["observed"] else None,
                "mean_age_all_observed_steps": row["age_sum"] / row["observed"] if row["observed"] else None,
                "mean_age_weighted_excess_c_steps": row["weighted_excess_sum"] / row["observed"] if row["observed"] else None,
            }
            for node, row in enumerate(per_node)
        ],
    }


def material_error_age_metrics(
    decoded: DecodedTrace,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    tolerances: Sequence[MaterialTolerance],
    *,
    block_steps: int,
) -> dict[str, object]:
    """Score a frozen prediction trace on full observed target cells."""

    raw = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    fitted = tuple(tolerances)
    targets = np.asarray(decoded.target_steps, dtype=np.int64)
    if (
        not isinstance(decoded, DecodedTrace)
        or raw.ndim != 2
        or mask.shape != raw.shape
        or raw.shape[1] != model.node_count
        or decoded.predictions.shape != (len(targets), model.node_count)
        or len(targets) < 2
        or targets[0] <= 0
        or targets[-1] >= len(raw)
        or np.any(targets[1:] != targets[:-1] + 1)
        or not fitted
        or len({row.id for row in fitted}) != len(fitted)
        or block_steps <= 0
    ):
        raise ValueError("Intel material-error metric input is invalid")
    native_prediction = model.native(decoded.predictions)
    target_mask = mask[targets]
    errors = np.abs(native_prediction - raw[targets])
    if np.any(~np.isfinite(errors[target_mask])):
        raise ValueError("Intel material-error values are non-finite")
    rows = tuple(
        _threshold_metrics(errors, target_mask, tolerance, block_steps=block_steps)
        for tolerance in fitted
    )
    return {
        "selector": decoded.selector,
        "decoder": decoded.decoder,
        "target_steps": int(len(targets)),
        "target_start": int(targets[0]),
        "target_stop_exclusive": int(targets[-1] + 1),
        "gap_rule": "missing_target_resets_consecutive_material_error_age",
        "first_incorrect_age_steps": 1,
        "thresholds": {row["id"]: row for row in rows},
    }


def metric_row(metrics: Mapping[str, object], tolerance_id: str) -> Mapping[str, object]:
    thresholds = metrics.get("thresholds")
    if not isinstance(thresholds, Mapping) or tolerance_id not in thresholds:
        raise ValueError("Intel material-error tolerance row is missing")
    row = thresholds[tolerance_id]
    if not isinstance(row, Mapping):
        raise ValueError("Intel material-error tolerance row is invalid")
    return row


__all__ = [
    "MaterialTolerance",
    "fit_material_tolerances",
    "material_error_age_metrics",
    "metric_row",
]
