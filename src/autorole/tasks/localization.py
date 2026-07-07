from __future__ import annotations

import numpy as np

from autorole.metrics import localization_rmse, weighted_centroid


def weighted_centroid_series(prob: np.ndarray, coords: np.ndarray) -> np.ndarray:
    return np.asarray([weighted_centroid(p, coords) for p in np.asarray(prob)], dtype=np.float32)


def derived_localization_metrics(prob: np.ndarray, coords: np.ndarray, centers: np.ndarray) -> dict[str, float]:
    pred = weighted_centroid_series(prob, coords)
    return {"weighted_centroid_rmse": localization_rmse(pred, centers)}
