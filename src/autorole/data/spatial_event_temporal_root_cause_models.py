"""Train-only temporal models that preserve native time dependence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from autorole.data.spatial_event_task import PreparedSpatialSource


MODEL_NAMES = (
    "iid_resampled_ewma_a3_4",
    "contiguous_ewma_a3_4",
    "contiguous_fir_mean_w4",
    "contiguous_shewhart_ewma_a3_4",
    "contiguous_ar1_residual_cusum_d0_5",
)


def _sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ContiguousTemporalBlocks:
    calibration_background: np.ndarray
    calibration_availability: np.ndarray
    calibration_steps: np.ndarray
    tune_background: np.ndarray
    tune_availability: np.ndarray
    tune_steps: np.ndarray
    diagnostics: dict[str, object]


@dataclass(frozen=True)
class TemporalRootCauseModel:
    name: str
    statistic: str
    fit_background: str
    calibration_center: tuple[float, ...]
    calibration_scale: tuple[float, ...]
    auxiliary_center: tuple[float, ...]
    auxiliary_scale: tuple[float, ...]
    ar1_phi: tuple[float, ...]
    model_sha256: str

    @property
    def node_count(self) -> int:
        return len(self.calibration_center)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "statistic": self.statistic,
            "fit_background": self.fit_background,
            "calibration_center_median": float(np.median(self.calibration_center)),
            "calibration_scale_median": float(np.median(self.calibration_scale)),
            "ar1_phi_mean": None if not self.ar1_phi else float(np.mean(self.ar1_phi)),
            "model_sha256": self.model_sha256,
        }


def _lag_one_by_node(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    correlations = []
    for node in range(values.shape[1]):
        pair = available[1:, node] & available[:-1, node]
        left, right = values[1:, node][pair], values[:-1, node][pair]
        if len(left) < 3 or np.std(left) == 0.0 or np.std(right) == 0.0:
            correlations.append(0.0)
        else:
            correlations.append(float(np.corrcoef(left, right)[0, 1]))
    return np.asarray(correlations, dtype=np.float64)


def materialize_contiguous_temporal_blocks(
    source: PreparedSpatialSource, *, calibration_numerator: int = 4,
    calibration_denominator: int = 5, clip_abs: float = 4.0,
    minimum_observed_per_node: int = 32,
) -> ContiguousTemporalBlocks:
    raw = source.train_raw_innovations
    available = source.train_pair_available
    steps = source.train_innovation_steps
    if raw is None or available is None or steps is None:
        raise ValueError("prepared source lacks contiguous train innovations")
    raw = np.asarray(raw, dtype=np.float64)
    available = np.asarray(available, dtype=bool)
    steps = np.asarray(steps, dtype=np.int64)
    if (
        raw.ndim != 2 or raw.shape != available.shape or len(steps) != len(raw)
        or raw.shape[1] != len(source.node_ids) or np.any(np.diff(steps) != 1)
        or not 0 < calibration_numerator < calibration_denominator
        or not np.isfinite(clip_abs) or clip_abs <= 0.0
        or isinstance(minimum_observed_per_node, bool)
        or not isinstance(minimum_observed_per_node, int)
        or minimum_observed_per_node < 32
    ):
        raise ValueError("contiguous temporal train arrays or split changed")
    if not np.all(np.isfinite(raw[available])):
        raise ValueError("observed contiguous temporal innovations must be finite")
    cut = len(raw) * calibration_numerator // calibration_denominator
    if cut < 64 or len(raw) - cut < 64:
        raise ValueError("contiguous temporal split has fewer than 64 rows per block")
    calibration_counts = np.sum(available[:cut], axis=0)
    tune_counts = np.sum(available[cut:], axis=0)
    if (
        np.any(calibration_counts < minimum_observed_per_node)
        or np.any(tune_counts < minimum_observed_per_node)
    ):
        raise ValueError("contiguous temporal split undercovers a selected node")
    normalized = np.zeros_like(raw)
    centers, scales = [], []
    for node in range(raw.shape[1]):
        observed = raw[:cut, node][available[:cut, node]]
        if len(observed) < 32 or not np.all(np.isfinite(observed)):
            raise ValueError("contiguous calibration has too few finite node innovations")
        center = float(np.median(observed))
        scale = max(float(1.4826 * np.median(np.abs(observed - center))), 1.0e-6)
        local = available[:, node]
        normalized[local, node] = np.clip((raw[local, node] - center) / scale, -clip_abs, clip_abs)
        centers.append(center)
        scales.append(scale)
    calibration = normalized[:cut]
    tune = normalized[cut:]
    calibration_mask, tune_mask = available[:cut], available[cut:]
    calibration_lag = _lag_one_by_node(calibration, calibration_mask)
    tune_lag = _lag_one_by_node(tune, tune_mask)
    diagnostics = {
        "outer_split": "train_only",
        "normalization_fit_rows": cut,
        "tune_rows": len(tune),
        "test_rows_used": 0,
        "validation_rows_used": 0,
        "calibration_available_fraction": float(np.mean(calibration_mask)),
        "tune_available_fraction": float(np.mean(tune_mask)),
        "minimum_calibration_observed_per_node": int(np.min(calibration_counts)),
        "minimum_tune_observed_per_node": int(np.min(tune_counts)),
        "calibration_lag_one_mean": float(np.mean(calibration_lag)),
        "calibration_lag_one_median": float(np.median(calibration_lag)),
        "tune_lag_one_mean": float(np.mean(tune_lag)),
        "tune_lag_one_median": float(np.median(tune_lag)),
        "raw_innovation_center_median": float(np.median(centers)),
        "raw_innovation_scale_median": float(np.median(scales)),
    }
    return ContiguousTemporalBlocks(
        calibration, calibration_mask.copy(), steps[:cut].copy(),
        tune, tune_mask.copy(), steps[cut:].copy(), diagnostics,
    )


def _ewma(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    output = np.zeros_like(values)
    state = np.zeros(values.shape[1], dtype=np.float64)
    initialized = np.zeros(values.shape[1], dtype=bool)
    for step, row in enumerate(values):
        first = available[step] & ~initialized
        state[first] = row[first]
        initialized |= available[step]
        update = available[step] & ~first
        state[update] = 0.75 * state[update] + 0.25 * row[update]
        state[~available[step]] *= 0.75
        output[step] = np.abs(state)
    return output


def _fir4(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    output = np.zeros_like(values)
    running = np.zeros(values.shape[1], dtype=np.float64)
    counts = np.zeros(values.shape[1], dtype=np.int64)
    for step, row in enumerate(values):
        running += np.where(available[step], row, 0.0)
        counts += available[step]
        if step >= 4:
            running -= np.where(available[step - 4], values[step - 4], 0.0)
            counts -= available[step - 4]
        output[step] = np.abs(np.divide(
            running, counts, out=np.zeros_like(running), where=counts > 0,
        ))
    return output


def _fit_phi(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    phi = np.zeros(values.shape[1], dtype=np.float64)
    for node in range(values.shape[1]):
        pair = available[1:, node] & available[:-1, node]
        previous, current = values[:-1, node][pair], values[1:, node][pair]
        denominator = float(np.dot(previous, previous))
        phi[node] = np.clip(
            float(np.dot(previous, current)) / denominator if denominator > 1.0e-12 else 0.0,
            -0.95, 0.95,
        )
    return phi


def _ar1_cusum(
    values: np.ndarray, available: np.ndarray, phi: np.ndarray,
) -> np.ndarray:
    output = np.zeros_like(values)
    previous = np.zeros(values.shape[1], dtype=np.float64)
    initialized = np.zeros(values.shape[1], dtype=bool)
    positive = np.zeros(values.shape[1], dtype=np.float64)
    negative = np.zeros(values.shape[1], dtype=np.float64)
    for step, row in enumerate(values):
        observed = available[step]
        residual = np.zeros(values.shape[1], dtype=np.float64)
        residual[observed] = row[observed] - np.where(
            initialized[observed], phi[observed] * previous[observed], 0.0,
        )
        previous[observed] = row[observed]
        initialized |= observed
        positive = np.maximum(0.0, positive + residual - 0.5)
        negative = np.maximum(0.0, negative - residual - 0.5)
        output[step] = np.maximum(positive, negative)
    return output


def _calibration(statistic: np.ndarray, available: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    centers, scales = [], []
    for node in range(statistic.shape[1]):
        local = statistic[:, node][available[:, node]]
        if len(local) < 32 or not np.all(np.isfinite(local)):
            raise ValueError("temporal statistic has too few calibration values")
        center = float(np.median(local))
        upper = float(np.quantile(local, 0.95, method="linear"))
        centers.append(center)
        scales.append(max((upper - center) / 2.0, 0.1))
    return tuple(centers), tuple(scales)


def _iid_background(
    values: np.ndarray, available: np.ndarray, seed: int, node_keys: tuple[int, ...],
) -> np.ndarray:
    output = np.zeros_like(values)
    for node, node_key in enumerate(node_keys):
        pool = values[:, node][available[:, node]]
        rng = np.random.default_rng(np.random.SeedSequence([seed, node_key]))
        output[available[:, node], node] = rng.choice(
            pool, size=int(np.count_nonzero(available[:, node])), replace=True,
        )
    return output


def _model(
    *, name: str, statistic: str, fit_background: str,
    center: tuple[float, ...], scale: tuple[float, ...],
    auxiliary_center: tuple[float, ...] = (), auxiliary_scale: tuple[float, ...] = (),
    ar1_phi: tuple[float, ...] = (),
) -> TemporalRootCauseModel:
    fields = {
        "name": name, "statistic": statistic, "fit_background": fit_background,
        "calibration_center": center, "calibration_scale": scale,
        "auxiliary_center": auxiliary_center, "auxiliary_scale": auxiliary_scale,
        "ar1_phi": ar1_phi,
    }
    return TemporalRootCauseModel(**fields, model_sha256=_sha(fields))


def fit_temporal_root_cause_models(
    background: np.ndarray, available: np.ndarray, *, iid_seed: int,
    node_keys: tuple[int, ...] | None = None,
) -> tuple[TemporalRootCauseModel, ...]:
    values = np.asarray(background, dtype=np.float64)
    mask = np.asarray(available, dtype=bool)
    if values.ndim != 2 or values.shape != mask.shape or not np.all(np.isfinite(values)):
        raise ValueError("temporal root-cause calibration arrays changed")
    keys = tuple(range(values.shape[1])) if node_keys is None else tuple(node_keys)
    if (
        len(keys) != values.shape[1] or len(set(keys)) != len(keys)
        or any(isinstance(key, bool) or not isinstance(key, (int, np.integer)) or key < 0 for key in keys)
    ):
        raise ValueError("temporal root-cause node keys changed")
    keys = tuple(int(key) for key in keys)
    iid = _iid_background(values, mask, iid_seed, keys)
    iid_center, iid_scale = _calibration(_ewma(iid, mask), mask)
    ewma_center, ewma_scale = _calibration(_ewma(values, mask), mask)
    fir_center, fir_scale = _calibration(_fir4(values, mask), mask)
    raw_center, raw_scale = _calibration(np.abs(values), mask)
    phi = _fit_phi(values, mask)
    cusum_center, cusum_scale = _calibration(_ar1_cusum(values, mask, phi), mask)
    return (
        _model(name=MODEL_NAMES[0], statistic="ewma_a3_4", fit_background="iid_resampled",
               center=iid_center, scale=iid_scale),
        _model(name=MODEL_NAMES[1], statistic="ewma_a3_4", fit_background="contiguous",
               center=ewma_center, scale=ewma_scale),
        _model(name=MODEL_NAMES[2], statistic="fir_mean_w4", fit_background="contiguous",
               center=fir_center, scale=fir_scale),
        _model(name=MODEL_NAMES[3], statistic="shewhart_ewma_a3_4", fit_background="contiguous",
               center=ewma_center, scale=ewma_scale,
               auxiliary_center=raw_center, auxiliary_scale=raw_scale),
        _model(name=MODEL_NAMES[4], statistic="ar1_residual_cusum_d0_5",
               fit_background="contiguous", center=cusum_center, scale=cusum_scale,
               ar1_phi=tuple(float(value) for value in phi)),
    )


def _scores(statistic: np.ndarray, center: tuple[float, ...], scale: tuple[float, ...]) -> np.ndarray:
    return np.clip(
        (statistic - np.asarray(center)[None, :]) / np.asarray(scale)[None, :], 0.0, 10.0,
    )


def temporal_root_cause_codes(
    observations: np.ndarray, available: np.ndarray, model: TemporalRootCauseModel,
) -> np.ndarray:
    values = np.asarray(observations, dtype=np.float64)
    mask = np.asarray(available, dtype=bool)
    if (
        values.ndim != 2 or values.shape != mask.shape
        or values.shape[1] != model.node_count
        or not np.all(np.isfinite(values[mask]))
    ):
        raise ValueError("temporal root-cause inference arrays changed")
    if model.statistic == "ewma_a3_4":
        score = _scores(_ewma(values, mask), model.calibration_center, model.calibration_scale)
    elif model.statistic == "fir_mean_w4":
        score = _scores(_fir4(values, mask), model.calibration_center, model.calibration_scale)
    elif model.statistic == "shewhart_ewma_a3_4":
        score = np.maximum(
            _scores(_ewma(values, mask), model.calibration_center, model.calibration_scale),
            _scores(np.abs(values), model.auxiliary_center, model.auxiliary_scale),
        )
    elif model.statistic == "ar1_residual_cusum_d0_5":
        score = _scores(
            _ar1_cusum(values, mask, np.asarray(model.ar1_phi)),
            model.calibration_center, model.calibration_scale,
        )
    else:
        raise ValueError("unknown temporal root-cause mechanism")
    codes = np.rint(score * 25.4).astype(np.uint8)
    return np.where(mask, codes, np.uint8(255))


__all__ = [
    "ContiguousTemporalBlocks", "MODEL_NAMES", "TemporalRootCauseModel",
    "fit_temporal_root_cause_models", "materialize_contiguous_temporal_blocks",
    "temporal_root_cause_codes",
]
