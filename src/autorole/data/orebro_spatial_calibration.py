"""Train-baseline per-node calibration for native Örebro block features."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import OrebroExperiment
from autorole.data.orebro_event_features import OrebroSignalBlock


@dataclass(frozen=True)
class OrebroFeatureCalibration:
    kind: str
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    baseline_pools: tuple[tuple[float, ...], ...]
    robust_z_clip: float
    model_sha256: str

    @property
    def node_count(self) -> int:
        return len(self.centers)


def fit_orebro_feature_calibration(
    experiments: Iterable[OrebroExperiment],
    blocks_by_id: Mapping[int, tuple[OrebroSignalBlock, ...]],
    values_by_id: Mapping[int, np.ndarray],
    *,
    kind: str,
    baseline_end_s: float,
    minimum_scale: float,
    robust_z_clip: float,
) -> OrebroFeatureCalibration:
    sources = tuple(experiments)
    if kind not in ("raw", "robust_z", "baseline_tail") or not sources:
        raise ValueError("Örebro calibration kind or experiment roster is invalid")
    if minimum_scale <= 0.0 or robust_z_clip <= 0.0:
        raise ValueError("Örebro calibration bounds must be positive")
    node_count = next(iter(values_by_id.values())).shape[1]
    pools: list[np.ndarray] = []
    for node in range(node_count):
        rows = []
        for experiment in sources:
            identifier = experiment.condition.experiment_id
            indices = [
                index for index, block in enumerate(blocks_by_id[identifier])
                if block.end_s <= baseline_end_s
            ]
            if not indices:
                raise ValueError("Örebro calibration experiment lacks baseline blocks")
            rows.extend(values_by_id[identifier][indices, node].tolist())
        pool = np.sort(np.asarray(rows, dtype=np.float64))
        if pool.size < 2 or not np.all(np.isfinite(pool)):
            raise ValueError("Örebro calibration pool is invalid")
        pools.append(pool)
    centers = np.asarray([np.median(pool) for pool in pools])
    scales = np.asarray([
        max(float(1.4826 * np.median(np.abs(pool - center))), minimum_scale)
        for pool, center in zip(pools, centers)
    ])
    document = {
        "kind": kind,
        "centers": centers.tolist(),
        "scales": scales.tolist(),
        "baseline_pools": [pool.tolist() for pool in pools],
        "robust_z_clip": float(robust_z_clip),
    }
    digest = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return OrebroFeatureCalibration(
        kind=kind,
        centers=tuple(document["centers"]),
        scales=tuple(document["scales"]),
        baseline_pools=tuple(tuple(row) for row in document["baseline_pools"]),
        robust_z_clip=float(robust_z_clip),
        model_sha256=digest,
    )


def apply_orebro_feature_calibration(
    values: np.ndarray, model: OrebroFeatureCalibration,
) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or source.shape[1] != model.node_count
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("Örebro calibration input is invalid")
    if model.kind == "raw":
        return source.copy()
    if model.kind == "robust_z":
        result = (source - np.asarray(model.centers)) / np.asarray(model.scales)
        return np.clip(result, 0.0, model.robust_z_clip)
    result = np.empty_like(source)
    for node, pool_values in enumerate(model.baseline_pools):
        pool = np.asarray(pool_values)
        insertion = np.searchsorted(pool, source[:, node], side="left")
        greater_equal = len(pool) - insertion
        result[:, node] = -np.log((1.0 + greater_equal) / (len(pool) + 1.0))
    if not np.all(np.isfinite(result)):
        raise ValueError("Örebro calibrated evidence is nonfinite")
    return result


__all__ = [
    "OrebroFeatureCalibration", "apply_orebro_feature_calibration",
    "fit_orebro_feature_calibration",
]
