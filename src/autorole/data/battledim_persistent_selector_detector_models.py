"""Persistent selectors and temporal detectors for the BattLeDIM matrix."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from autorole.data.battledim_continuous_models import selector_indices


STATIC = "fit_detection_static_k4"
ROUND_ROBIN = "deterministic_round_robin_k4"
CURRENT = "causal_current_local_tail_top4"
LAGGED = "causal_one_step_lagged_top4"
PERSISTENT = (
    "causal_minimum_dwell_6_top4",
    "causal_minimum_dwell_12_top4",
    "causal_minimum_dwell_72_top4",
)
SELECTOR_ROSTER = (STATIC, ROUND_ROBIN, CURRENT, LAGGED, *PERSISTENT)
DETECTOR_ROSTER = (
    "fixed_point_hysteresis",
    "causal_windowed_positive_evidence_w12",
    "causal_window_limited_cusum_w72_drift0_5",
)


@dataclass(frozen=True)
class DetectorFit:
    name: str
    center: float
    scale: float

    def __post_init__(self) -> None:
        if self.name not in DETECTOR_ROSTER or not np.isfinite(self.center) or self.scale <= 0.0:
            raise ValueError("BattLeDIM temporal detector fit is invalid")


def _persistent_selection(
    proposed_current: np.ndarray,
    *,
    initial_subset: Sequence[int],
    minimum_dwell_steps: int,
) -> np.ndarray:
    proposed = np.asarray(proposed_current, dtype=np.int16)
    initial = np.sort(np.asarray(initial_subset, dtype=np.int16))
    if (
        proposed.ndim != 2
        or len(proposed) < 2
        or initial.shape != (proposed.shape[1],)
        or len(np.unique(initial)) != len(initial)
        or minimum_dwell_steps < 1
    ):
        raise ValueError("BattLeDIM persistent selector inputs are invalid")
    result = np.empty_like(proposed)
    held = initial.copy()
    last_change = 0
    result[0] = held
    for step in range(1, len(proposed)):
        candidate = np.sort(proposed[step - 1])
        if not np.array_equal(candidate, held) and step - last_change >= minimum_dwell_steps:
            held = candidate
            last_change = step
        result[step] = held
    return result


def build_selector_roster(
    local_tail_scores: np.ndarray,
    *,
    reports_per_step: int,
    static_subset: Sequence[int],
) -> dict[str, np.ndarray]:
    scores = np.asarray(local_tail_scores, dtype=np.float64)
    static = tuple(int(value) for value in static_subset)
    base = {
        name: selector_indices(
            scores,
            kind=name,
            reports_per_step=reports_per_step,
            static_subset=static,
        )
        for name in (STATIC, ROUND_ROBIN, CURRENT)
    }
    current = base[CURRENT]
    lagged = np.empty_like(current)
    lagged[0] = np.sort(np.asarray(static, dtype=np.int16))
    lagged[1:] = np.sort(current[:-1], axis=1)
    base[LAGGED] = lagged
    for name, dwell in zip(PERSISTENT, (6, 12, 72)):
        base[name] = _persistent_selection(
            current,
            initial_subset=static,
            minimum_dwell_steps=dwell,
        )
    if tuple(base) != SELECTOR_ROSTER:
        raise RuntimeError("BattLeDIM selector roster order changed")
    return base


def selector_switch_work(selected: np.ndarray) -> dict[str, float | int]:
    chosen = np.sort(np.asarray(selected, dtype=np.int16), axis=1)
    if chosen.ndim != 2 or len(chosen) < 2:
        raise ValueError("BattLeDIM selector switch-work input is invalid")
    replacements = np.asarray(
        [
            chosen.shape[1]
            - len(np.intersect1d(chosen[step - 1], chosen[step], assume_unique=True))
            for step in range(1, len(chosen))
        ],
        dtype=np.int16,
    )
    changed = replacements > 0
    starts = np.flatnonzero(np.concatenate(([True], changed)))
    dwell = np.diff(np.append(starts, len(chosen)))
    return {
        "selection_change_steps": int(np.sum(changed)),
        "selection_change_rate": float(np.mean(changed)),
        "replaced_reporters": int(np.sum(replacements)),
        "mean_replaced_reporters_per_transition": float(np.mean(replacements)),
        "mean_dwell_steps": float(np.mean(dwell)),
        "minimum_dwell_steps": int(np.min(dwell)),
    }


def fit_detector(
    name: str,
    raw_scores: np.ndarray,
    fit_background_mask: np.ndarray,
) -> DetectorFit:
    scores = np.asarray(raw_scores, dtype=np.float64)
    mask = np.asarray(fit_background_mask, dtype=bool)
    if name not in DETECTOR_ROSTER or scores.ndim != 1 or mask.shape != scores.shape or not np.any(mask):
        raise ValueError("BattLeDIM detector-fit inputs are invalid")
    values = scores[mask]
    center = float(np.median(values))
    scale = max(float(np.quantile(values, 0.95) - center), 1.0e-9)
    return DetectorFit(name=name, center=center, scale=scale)


def _window_mean(values: np.ndarray, window: int) -> np.ndarray:
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    index = np.arange(len(values))
    left = np.maximum(0, index + 1 - window)
    total = cumulative[index + 1] - cumulative[left]
    return total / (index + 1 - left)


def _window_limited_cusum(values: np.ndarray, window: int, drift: float) -> np.ndarray:
    increments = np.asarray(values, dtype=np.float64) - drift
    cumulative = np.concatenate(([0.0], np.cumsum(increments)))
    result = np.zeros(len(values), dtype=np.float64)
    candidates: deque[int] = deque([0])
    for endpoint in range(1, len(cumulative)):
        minimum_allowed = max(0, endpoint - window)
        while candidates and candidates[0] < minimum_allowed:
            candidates.popleft()
        result[endpoint - 1] = max(0.0, cumulative[endpoint] - cumulative[candidates[0]])
        while candidates and cumulative[candidates[-1]] >= cumulative[endpoint]:
            candidates.pop()
        candidates.append(endpoint)
    return result


def transform_detector_partition(
    raw_scores: np.ndarray,
    fit: DetectorFit,
    *,
    start_step: int,
    stop_step: int,
) -> np.ndarray:
    scores = np.asarray(raw_scores, dtype=np.float64)
    if scores.ndim != 1 or not 0 <= start_step < stop_step <= len(scores):
        raise ValueError("BattLeDIM detector partition is invalid")
    source = scores[start_step:stop_step]
    if fit.name == DETECTOR_ROSTER[0]:
        return source.copy()
    normalized = np.maximum(0.0, (source - fit.center) / fit.scale)
    if fit.name == DETECTOR_ROSTER[1]:
        return _window_mean(normalized, 12)
    if fit.name == DETECTOR_ROSTER[2]:
        return _window_limited_cusum(normalized, 72, 0.5)
    raise ValueError("unsupported BattLeDIM detector")


def transform_detector_stream(
    raw_scores: np.ndarray,
    fit: DetectorFit,
    *,
    partitions: Sequence[tuple[int, int]],
) -> np.ndarray:
    scores = np.asarray(raw_scores, dtype=np.float64)
    output = np.zeros_like(scores)
    previous_stop = -1
    for start, stop in partitions:
        if start < previous_stop:
            raise ValueError("BattLeDIM detector partitions overlap")
        output[start:stop] = transform_detector_partition(
            scores, fit, start_step=start, stop_step=stop
        )
        previous_stop = stop
    if not np.all(np.isfinite(output)) or np.any(output < 0.0):
        raise RuntimeError("BattLeDIM temporal detector produced invalid scores")
    return output


__all__ = [
    "CURRENT",
    "DETECTOR_ROSTER",
    "LAGGED",
    "PERSISTENT",
    "ROUND_ROBIN",
    "SELECTOR_ROSTER",
    "STATIC",
    "DetectorFit",
    "build_selector_roster",
    "fit_detector",
    "selector_switch_work",
    "transform_detector_partition",
    "transform_detector_stream",
]
