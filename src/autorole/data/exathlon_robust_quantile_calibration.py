"""Causal calibration mechanisms for the Exathlon paired matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from autorole.data.exathlon import ExathlonCase


@dataclass(frozen=True)
class CalibrationTrace:
    mechanism: str
    node_scores: np.ndarray
    thresholds: np.ndarray
    normalized_scores: np.ndarray
    calibration_updates: int
    rejected_updates: int
    privileged: bool

    def __post_init__(self) -> None:
        if (
            self.node_scores.ndim != 2
            or self.thresholds.shape != self.node_scores.shape
            or self.normalized_scores.shape != self.node_scores.shape
            or not np.all(np.isfinite(self.node_scores))
        ):
            raise ValueError("Exathlon calibration trace shape or values are invalid")
        finite = np.isfinite(self.thresholds)
        if np.any(self.thresholds[finite] <= 0.0) or not np.all(
            np.isfinite(self.normalized_scores)
        ):
            raise ValueError("Exathlon thresholds or normalized scores are invalid")
        for value in (self.node_scores, self.thresholds, self.normalized_scores):
            value.setflags(write=False)


def _higher_quantile(values: np.ndarray, quantile: float, *, axis: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not array.size or not np.all(np.isfinite(array)):
        raise ValueError("Exathlon quantile input is empty or non-finite")
    result = np.asarray(np.quantile(array, quantile, axis=axis, method="higher"), dtype=np.float64)
    return np.maximum(result, 1e-12)


def commissioning_node_scores(case: ExathlonCase) -> tuple[np.ndarray, dict[str, list[float]]]:
    commissioning = case.cpu_idle_percent[case.commissioning_mask]
    centers = np.median(commissioning, axis=0)
    mad = np.median(np.abs(commissioning - centers), axis=0)
    scales = np.maximum(1.4826 * mad, 1.0)
    scores = np.abs(case.cpu_idle_percent - centers) / scales
    if not np.all(np.isfinite(scores)):
        raise ValueError("Exathlon node score is non-finite")
    return scores, {
        "commissioning_median_cpu_idle_percent": centers.tolist(),
        "commissioning_mad_cpu_idle_percent": mad.tolist(),
        "commissioning_scale_cpu_idle_percent": scales.tolist(),
    }


def _trace(
    mechanism: str,
    node_scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    quantile: float,
    window: int,
    eta: float | None = None,
    excluded_updates: np.ndarray | None = None,
    privileged: bool = False,
) -> CalibrationTrace:
    scores = np.asarray(node_scores, dtype=np.float64)
    commission = np.asarray(commissioning_mask, dtype=bool)
    if (
        scores.ndim != 2
        or commission.shape != (len(scores),)
        or not np.all(np.isfinite(scores))
        or not 0.0 < quantile < 1.0
        or window < 1
    ):
        raise ValueError("Exathlon calibration inputs are invalid")
    excluded = None if excluded_updates is None else np.asarray(excluded_updates, dtype=bool)
    if excluded is not None and excluded.shape != (len(scores),):
        raise ValueError("Exathlon privileged update mask is misaligned")
    if mechanism == "label_excluded_rolling_per_node_512_q99" and excluded is None:
        raise ValueError("Exathlon privileged calibration requires labels")
    if mechanism != "label_excluded_rolling_per_node_512_q99" and excluded is not None:
        raise ValueError("Exathlon legal calibration cannot accept labels")
    first = int(np.flatnonzero(~commission)[0])
    if not np.all(commission[:first]) or np.any(commission[first:]):
        raise ValueError("Exathlon commissioning mask must be one contiguous prefix")
    steps, nodes = scores.shape
    thresholds = np.full_like(scores, np.nan)
    normalized = np.zeros_like(scores)
    initial_per_node = _higher_quantile(scores[commission], quantile, axis=0)
    initial_pooled = float(_higher_quantile(scores[commission].reshape(-1), quantile))
    updates = rejected = 0
    histories = [list(map(float, scores[commission, node])) for node in range(nodes)]
    if mechanism == "battledim_frozen_stochastic_per_node_q99_eta020_p1":
        logs: float | np.ndarray = np.full(nodes, np.log(initial_pooled), dtype=np.float64)
    elif mechanism == "battledim_frozen_stochastic_global_q99_eta005_p1":
        logs = float(np.log(initial_pooled))
    else:
        logs = np.zeros(nodes, dtype=np.float64)
    for step in range(first, steps):
        current = scores[step]
        if mechanism == "frozen_commissioning_per_node_q99":
            threshold = initial_per_node
        elif mechanism in {
            "rolling_per_node_512_q99",
            "hard_reject_per_node_512_q99",
            "winsor_per_node_512_q99_cap2",
            "label_excluded_rolling_per_node_512_q99",
        }:
            threshold = np.asarray(
                [_higher_quantile(np.asarray(history[-window:]), quantile) for history in histories]
            )
        elif mechanism == "battledim_frozen_stochastic_per_node_q99_eta020_p1":
            threshold = np.exp(np.asarray(logs, dtype=np.float64))
        elif mechanism == "battledim_frozen_stochastic_global_q99_eta005_p1":
            threshold = np.full(nodes, np.exp(float(logs)), dtype=np.float64)
        else:
            raise ValueError(f"unsupported Exathlon calibration mechanism: {mechanism}")
        if not np.all(np.isfinite(threshold)) or np.any(threshold <= 0.0):
            raise ValueError("Exathlon calibration threshold became invalid")
        thresholds[step] = threshold
        normalized[step] = current / threshold
        if mechanism == "rolling_per_node_512_q99":
            for node in range(nodes):
                histories[node].append(float(current[node]))
                updates += 1
        elif mechanism == "hard_reject_per_node_512_q99":
            for node in range(nodes):
                if current[node] <= threshold[node]:
                    histories[node].append(float(current[node]))
                    updates += 1
                else:
                    rejected += 1
        elif mechanism == "winsor_per_node_512_q99_cap2":
            for node in range(nodes):
                histories[node].append(float(min(current[node], 2.0 * threshold[node])))
                updates += 1
        elif mechanism == "label_excluded_rolling_per_node_512_q99":
            if bool(excluded[step]):
                rejected += nodes
            else:
                for node in range(nodes):
                    histories[node].append(float(current[node]))
                    updates += 1
        elif mechanism == "battledim_frozen_stochastic_per_node_q99_eta020_p1":
            if eta is None:
                raise ValueError("Exathlon stochastic calibration lacks eta")
            logs = np.asarray(logs) + eta * (quantile - (current <= threshold).astype(float))
            updates += nodes
        elif mechanism == "battledim_frozen_stochastic_global_q99_eta005_p1":
            if eta is None:
                raise ValueError("Exathlon stochastic calibration lacks eta")
            logs = float(logs) + eta * (
                quantile - float(np.mean(current <= threshold))
            )
            updates += nodes
    return CalibrationTrace(
        mechanism,
        scores.copy(),
        thresholds,
        normalized,
        updates,
        rejected,
        privileged,
    )


def legal_calibration_trace(
    node_scores: np.ndarray,
    commissioning_mask: np.ndarray,
    mechanism: str,
    config: Mapping[str, Any],
) -> CalibrationTrace:
    """Evaluate a legal mechanism; labels and hidden clean values are not accepted."""

    calibration = config["calibration"]
    eta = None
    if mechanism == "battledim_frozen_stochastic_per_node_q99_eta020_p1":
        eta = float(calibration["stochastic_per_node_eta"])
    elif mechanism == "battledim_frozen_stochastic_global_q99_eta005_p1":
        eta = float(calibration["stochastic_global_eta"])
    return _trace(
        mechanism,
        node_scores,
        commissioning_mask,
        quantile=float(calibration["target_quantile"]),
        window=int(calibration["rolling_window_observations"]),
        eta=eta,
    )


def privileged_label_excluded_trace(
    node_scores: np.ndarray,
    commissioning_mask: np.ndarray,
    excluded_updates: np.ndarray,
    config: Mapping[str, Any],
) -> CalibrationTrace:
    calibration = config["calibration"]
    return _trace(
        "label_excluded_rolling_per_node_512_q99",
        node_scores,
        commissioning_mask,
        quantile=float(calibration["target_quantile"]),
        window=int(calibration["rolling_window_observations"]),
        excluded_updates=excluded_updates,
        privileged=True,
    )


def privileged_full_clean_trace(case: ExathlonCase, config: Mapping[str, Any]) -> CalibrationTrace:
    clean = ~(case.target_mask | case.unknown_mask)
    centers = np.median(case.cpu_idle_percent[clean], axis=0)
    mad = np.median(np.abs(case.cpu_idle_percent[clean] - centers), axis=0)
    scales = np.maximum(1.4826 * mad, 1.0)
    scores = np.abs(case.cpu_idle_percent - centers) / scales
    per_node = _higher_quantile(scores[clean], float(config["calibration"]["target_quantile"]), axis=0)
    thresholds = np.broadcast_to(per_node, scores.shape).copy()
    normalized = scores / thresholds
    return CalibrationTrace(
        "full_trace_non_anomalous_robust_scale",
        scores,
        thresholds,
        normalized,
        int(np.sum(clean) * scores.shape[1]),
        int(np.sum(~clean) * scores.shape[1]),
        True,
    )


__all__ = [
    "CalibrationTrace",
    "commissioning_node_scores",
    "legal_calibration_trace",
    "privileged_full_clean_trace",
    "privileged_label_excluded_trace",
]
