from __future__ import annotations

import numpy as np

from autorole.metrics import binary_metrics


def local_event_score(x: np.ndarray, channel: int = -1) -> np.ndarray:
    """Return a monotonic score using only each node's current local value."""

    vals = np.asarray(x)[..., channel]
    return 1.0 / (1.0 + np.exp(-np.clip(vals, -40.0, 40.0)))


def centralized_spatial_event_score(x: np.ndarray, channel: int = -1) -> np.ndarray:
    """Normalize across all nodes at a timestep as an explicit centralized baseline."""

    vals = np.asarray(x)[..., channel]
    mu = vals.mean(axis=-1, keepdims=True)
    sig = vals.std(axis=-1, keepdims=True) + 1e-6
    return 1.0 / (1.0 + np.exp(-(vals - mu) / sig))


def event_detection_metrics(score, labels) -> dict[str, float]:
    return binary_metrics(score, labels)
