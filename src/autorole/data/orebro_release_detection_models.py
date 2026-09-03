"""Causal local statistics for the Orebro release-detection matrix."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

import numpy as np

from autorole.data.orebro_3dsen import NODE_IDS, OrebroExperiment
from autorole.data.orebro_event_features import build_signal_blocks, feature_values


@dataclass(frozen=True)
class DetectorSpec:
    feature: str
    bout_threshold_ppm_per_s: float
    detector: str
    parameter: float

    @property
    def identity(self) -> str:
        return (
            f"{self.feature}:b{self.bout_threshold_ppm_per_s:g}:"
            f"{self.detector}:p{self.parameter:g}"
        )

    @property
    def compute_factor(self) -> int:
        feature = {"mean_concentration": 1, "population_variance": 3, "bout_frequency": 9}[
            self.feature
        ]
        detector = {
            "ewma_level": 2,
            "one_sided_cusum": 2,
            "online_gaussian_glr": 8 + int(self.parameter),
            "causal_exponential_trend": 5,
            "bernoulli_posterior_kl": 10,
        }[self.detector]
        return feature + detector


@dataclass(frozen=True)
class StandardizedFeatureTrace:
    experiment_id: int
    values: np.ndarray
    baseline_mean: np.ndarray
    baseline_scale: np.ndarray
    trace_sha256: str


def detector_roster(config: Mapping[str, Any]) -> tuple[DetectorSpec, ...]:
    result = tuple(
        DetectorSpec(
            feature=str(feature["name"]),
            bout_threshold_ppm_per_s=float(feature["bout_threshold_ppm_per_s"]),
            detector=str(detector["name"]),
            parameter=float(detector["parameter"]),
        )
        for feature in config["features"]["recipes"]
        for detector in config["detectors"]["mechanisms"]
    )
    if len(result) != config["detectors"]["expected_parallel_spec_count"] or len(
        {item.identity for item in result}
    ) != len(result):
        raise ValueError("Orebro detector roster is not complete and unique")
    return result


def standardized_feature_trace(
    experiment: OrebroExperiment,
    spec: DetectorSpec,
    config: Mapping[str, Any],
) -> StandardizedFeatureTrace:
    episodes = config["episodes"]
    blocks = build_signal_blocks(
        experiment,
        window_seconds=int(episodes["block_seconds"]),
        minimum_sample_coverage=0.98,
        raw_half_life_s=2.5,
        derivative_half_life_s=0.3,
    )
    raw = np.asarray([
        feature_values(
            block,
            spec.feature,
            bout_threshold=spec.bout_threshold_ppm_per_s,
            variance_weight=0.5,
        )
        for block in blocks
    ], dtype=np.float64)
    calibration_indices = np.asarray(episodes["calibration_blocks"], dtype=np.int64)
    baseline = raw[calibration_indices]
    mean = np.mean(baseline, axis=0)
    scale = np.std(baseline, axis=0, ddof=1)
    scale = np.where(scale > 1e-12, scale, float(config["features"]["zero_scale_fallback"]))
    values = (raw - mean[None, :]) / scale[None, :]
    if values.shape[1] != len(NODE_IDS) or not np.all(np.isfinite(values)):
        raise ValueError("Orebro standardized feature trace is invalid")
    payload = {
        "experiment_id": experiment.condition.experiment_id,
        "spec": spec.identity,
        "shape": list(values.shape),
        "values": values.tolist(),
        "baseline_mean": mean.tolist(),
        "baseline_scale": scale.tolist(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    for array in (values, mean, scale):
        array.setflags(write=False)
    return StandardizedFeatureTrace(
        experiment_id=experiment.condition.experiment_id,
        values=values,
        baseline_mean=mean,
        baseline_scale=scale,
        trace_sha256=digest,
    )


def _bernoulli_kl(probability: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-9, 1.0 - 1e-9)
    q = np.clip(baseline, 1e-9, 1.0 - 1e-9)
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def causal_detector_scores(
    trace: StandardizedFeatureTrace,
    spec: DetectorSpec,
    config: Mapping[str, Any],
    *,
    monitoring_start_block: int,
) -> np.ndarray:
    """Return local per-node scores after a fresh monitoring-state reset."""

    end = int(config["episodes"]["evaluation_end_block"])
    if monitoring_start_block < 0 or end > len(trace.values) or monitoring_start_block >= end:
        raise ValueError("Orebro monitoring interval is invalid")
    source = trace.values[monitoring_start_block:end]
    scores = np.zeros_like(source)
    if spec.detector == "ewma_level":
        retention = spec.parameter
        state = np.zeros(source.shape[1], dtype=np.float64)
        for step, row in enumerate(source):
            state = retention * state + (1.0 - retention) * row
            scores[step] = np.maximum(state, 0.0)
    elif spec.detector == "one_sided_cusum":
        state = np.zeros(source.shape[1], dtype=np.float64)
        for step, row in enumerate(source):
            state = np.maximum(0.0, state + row - spec.parameter)
            scores[step] = state
    elif spec.detector == "online_gaussian_glr":
        lookback = int(spec.parameter)
        if float(lookback) != spec.parameter or lookback <= 0:
            raise ValueError("Orebro GLR lookback must be a positive integer")
        history: list[np.ndarray] = []
        for step, row in enumerate(source):
            history.append(row)
            window = np.asarray(history[-lookback:])
            suffix_sums = np.cumsum(window[::-1], axis=0)
            lengths = np.arange(1, len(window) + 1, dtype=np.float64)[:, None]
            scores[step] = np.max(np.maximum(suffix_sums, 0.0) ** 2 / (2.0 * lengths), axis=0)
    elif spec.detector == "causal_exponential_trend":
        fast_retention = spec.parameter
        slow_retention = float(config["detectors"]["fixed_slow_ewma_retention"])
        fast = np.zeros(source.shape[1], dtype=np.float64)
        slow = np.zeros(source.shape[1], dtype=np.float64)
        for step, row in enumerate(source):
            fast = fast_retention * fast + (1.0 - fast_retention) * row
            slow = slow_retention * slow + (1.0 - slow_retention) * row
            scores[step] = np.maximum(fast - slow, 0.0)
    elif spec.detector == "bernoulli_posterior_kl":
        retention = spec.parameter
        cutoff = float(config["detectors"]["fixed_bernoulli_exceedance_z"])
        baseline_rows = trace.values[np.asarray(config["episodes"]["calibration_blocks"])]
        counts = np.count_nonzero(baseline_rows > cutoff, axis=0)
        baseline = (counts + 1.0) / (len(baseline_rows) + 2.0)
        state = baseline.copy()
        for step, row in enumerate(source):
            event = (row > cutoff).astype(np.float64)
            state = retention * state + (1.0 - retention) * event
            scores[step] = _bernoulli_kl(state, baseline)
    else:
        raise ValueError(f"unsupported Orebro detector: {spec.detector}")
    if np.any(scores < 0.0) or not np.all(np.isfinite(scores)):
        raise ValueError("Orebro detector produced invalid scores")
    scores.setflags(write=False)
    return scores


__all__ = [
    "DetectorSpec",
    "StandardizedFeatureTrace",
    "causal_detector_scores",
    "detector_roster",
    "standardized_feature_trace",
]
