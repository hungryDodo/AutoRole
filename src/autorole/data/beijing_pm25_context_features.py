"""Fit-only feature-group ablations for Beijing contextual wake decisions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import numpy as np

from autorole.data.beijing_pm25_persistence_hazard import _auc
from autorole.data.beijing_pm25_task_value_trigger import (
    FEATURE_NAMES, WakeValueModel, _fit_logistic, _records, _task_marginals,
    fit_wake_value_model,
)


FEATURE_GROUPS = (
    "portable_local_state", "portable_plus_calendar",
    "portable_plus_station", "full_context",
)
FEATURE_GROUP_INDICES: Mapping[str, tuple[int, ...]] = {
    "portable_local_state": tuple(range(6)),
    "portable_plus_calendar": tuple(range(10)),
    "portable_plus_station": (*range(6), *range(10, 21)),
    "full_context": tuple(range(21)),
}


@dataclass(frozen=True)
class ContextFeatureFit:
    group: str
    included_features: tuple[str, ...]
    model: WakeValueModel

    def __post_init__(self) -> None:
        expected = tuple(FEATURE_NAMES[index] for index in FEATURE_GROUP_INDICES.get(self.group, ()))
        if self.group not in FEATURE_GROUPS or self.included_features != expected:
            raise ValueError("invalid Beijing context feature fit")
        if self.model.mode != "contextual_report":
            raise ValueError("context feature fit must be an unweighted contextual model")


def _fit_group(
    features: np.ndarray, labels: np.ndarray, values: np.ndarray,
    *, group: str, ridge: float,
) -> ContextFeatureFit:
    indices = FEATURE_GROUP_INDICES[group]
    selected = features[:, indices]
    selected_mean, selected_scale = selected.mean(axis=0), selected.std(axis=0)
    selected_scale[selected_scale < 1.0e-9] = 1.0
    design = np.column_stack((np.ones(len(features)), (selected - selected_mean) / selected_scale))
    compact = _fit_logistic(design, labels, np.ones(len(labels)), ridge)
    coefficients = np.zeros(len(FEATURE_NAMES) + 1)
    means, scales = np.zeros(len(FEATURE_NAMES)), np.ones(len(FEATURE_NAMES))
    coefficients[0], coefficients[np.asarray(indices) + 1] = compact[0], compact[1:]
    means[list(indices)], scales[list(indices)] = selected_mean, selected_scale
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(design @ compact, -30.0, 30.0)))
    positive_values = values[(labels == 1) & (values > 0)]
    if not len(positive_values):
        raise ValueError("Beijing context feature fit has no positive task marginals")
    median = float(np.median(positive_values))
    public = {
        "schema": "autorole.beijing_pm25.context_feature_model.v1",
        "group": group,
        "included_features": [FEATURE_NAMES[index] for index in indices],
        "coefficients": coefficients.tolist(),
        "feature_mean": means.tolist(), "feature_scale": scales.tolist(),
        "ridge": ridge, "fit_examples": len(labels),
        "fit_positive_fraction": float(labels.mean()),
        "fit_auc": _auc(labels, probabilities),
        "fit_brier": float(np.mean((probabilities - labels) ** 2)),
        "positive_value_median": median,
        "fit_task_value_positive_fraction": float(np.mean(values > 0)),
        "positive_label_nonpositive_value_fraction": float(np.mean(values[labels == 1] <= 0)),
    }
    raw = json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    model = WakeValueModel(
        "contextual_report", tuple(map(float, coefficients)), tuple(map(float, means)),
        tuple(map(float, scales)), float(ridge), len(labels), float(labels.mean()),
        public["fit_auc"], public["fit_brier"], median, 1.0,
        public["fit_task_value_positive_fraction"],
        public["positive_label_nonpositive_value_fraction"], hashlib.sha256(raw).hexdigest(),
    )
    return ContextFeatureFit(group, tuple(public["included_features"]), model)


def fit_context_feature_models(
    trace, trigger, forecast, source_actions, *, ridge: float = 0.05,
) -> dict[str, ContextFeatureFit]:
    """Fit all predeclared feature groups once on the source action interval."""

    if ridge <= 0:
        raise ValueError("invalid Beijing context feature-group ridge")
    marginals = _task_marginals(trace, forecast, source_actions)
    features, labels, values = _records(trace, trigger, source_actions, marginals)
    result = {
        group: _fit_group(features, labels, values, group=group, ridge=ridge)
        for group in FEATURE_GROUPS[:-1]
    }
    full = fit_wake_value_model(
        trace, trigger, forecast, source_actions, mode="contextual_report", ridge=ridge,
    )
    result["full_context"] = ContextFeatureFit(
        "full_context", tuple(FEATURE_NAMES), full,
    )
    return result


__all__ = [
    "FEATURE_GROUPS", "FEATURE_GROUP_INDICES", "ContextFeatureFit",
    "fit_context_feature_models",
]
