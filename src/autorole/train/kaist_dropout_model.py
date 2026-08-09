"""Linear components for the KAIST persistent target-dropout gate."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from autorole.models.quant import round_half_away_from_zero


def reporter_pairs(target: int, node_count: int = 4) -> tuple[tuple[int, int], ...]:
    candidates = [node for node in range(node_count) if node != target]
    return tuple(combinations(candidates, 2))


def fit_ridge(design: np.ndarray, target: np.ndarray, ridge: float) -> np.ndarray:
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or y.ndim not in {1, 2} or len(x) != len(y) or not len(x):
        raise ValueError("ridge design and target shapes are invalid")
    augmented = np.concatenate((np.ones((len(x), 1)), x), axis=1)
    penalty = np.eye(augmented.shape[1], dtype=np.float64) * float(ridge)
    penalty[0, 0] = 0.0
    return np.linalg.solve(augmented.T @ augmented + penalty, augmented.T @ y)


def predict_ridge(design: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x = np.asarray(design, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    augmented = np.concatenate((np.ones((len(x), 1)), x), axis=1)
    return augmented @ np.asarray(weights, dtype=np.float64)


def fixed_target_history(
    x: np.ndarray, group: np.ndarray, start: int, target: int, history_steps: int
) -> np.ndarray:
    if start < history_steps:
        raise ValueError("dropout start has insufficient target history")
    return np.asarray(x[group[start - history_steps : start], target], dtype=np.float64)


def _target_one_hot(target: int, node_count: int) -> np.ndarray:
    result = np.zeros(node_count, dtype=np.float64)
    result[int(target)] = 1.0
    return result


def decoder_feature(
    x: np.ndarray,
    group: np.ndarray,
    fixed_history: np.ndarray,
    source_offset: int,
    target: int,
    pair: tuple[int, int],
    outage_age: int,
    burst_steps: int,
) -> np.ndarray:
    node_count = x.shape[1]
    channel_count = x.shape[2]
    payload = np.zeros((node_count - 1, channel_count), dtype=np.float64)
    active = np.zeros(node_count - 1, dtype=np.float64)
    candidates = [node for node in range(node_count) if node != target]
    selected = set(pair)
    for slot, node in enumerate(candidates):
        if node in selected:
            payload[slot] = x[group[source_offset], node]
            active[slot] = 1.0
    return np.concatenate(
        (
            fixed_history.reshape(-1),
            payload.reshape(-1),
            active,
            _target_one_hot(target, node_count),
            np.asarray([(outage_age + 1) / burst_steps], dtype=np.float64),
        )
    )


def local_feature(
    fixed_history: np.ndarray, target: int, node_count: int, outage_age: int, burst_steps: int
) -> np.ndarray:
    return np.concatenate(
        (
            fixed_history.reshape(-1),
            _target_one_hot(target, node_count),
            np.asarray([(outage_age + 1) / burst_steps], dtype=np.float64),
        )
    )


def bidder_feature(
    x: np.ndarray,
    group: np.ndarray,
    source_offset: int,
    reporter: int,
    target: int,
    history_steps: int,
    outage_age: int,
    burst_steps: int,
    *,
    circular_shift: int = 0,
) -> np.ndarray:
    current = int(source_offset)
    if circular_shift:
        available = len(group) - history_steps + 1
        current = history_steps - 1 + (
            (current - (history_steps - 1) + int(circular_shift)) % available
        )
    start = current - history_steps + 1
    if start < 0:
        raise ValueError("bidder history crosses a source-file boundary")
    history = np.asarray(x[group[start : current + 1], reporter], dtype=np.float64)
    return np.concatenate(
        (
            history.reshape(-1),
            _target_one_hot(target, x.shape[1]),
            np.asarray([(outage_age + 1) / burst_steps], dtype=np.float64),
        )
    )


def fit_q7_bid_calibration(prediction: np.ndarray) -> dict[str, float]:
    values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    lower, upper = np.percentile(values, [0.1, 99.9])
    center = float((lower + upper) / 2.0)
    denominator = max(float((upper - lower) / (2.0 * 0.95)), 1e-12)
    return {
        "lower_percentile": float(lower),
        "upper_percentile": float(upper),
        "center": center,
        "denominator": denominator,
    }


def quantize_bid_q7(value: np.ndarray, calibration: dict[str, float]) -> np.ndarray:
    normalized = (
        np.asarray(value, dtype=np.float64) - float(calibration["center"])
    ) / float(calibration["denominator"])
    return np.clip(round_half_away_from_zero(normalized * 128.0), -128, 127).astype(
        np.int8
    )


def macro_rmse(target: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    truth = np.asarray(target, dtype=np.float64)
    estimate = np.asarray(prediction, dtype=np.float64)
    if truth.shape != estimate.shape or truth.ndim != 2 or not len(truth):
        raise ValueError("macro RMSE arrays are invalid")
    channel_rmse = np.sqrt(np.mean(np.square(estimate - truth), axis=0))
    return {
        "macro_rmse": float(np.mean(channel_rmse)),
        "channel_rmse": channel_rmse.astype(float).tolist(),
        "steps": int(len(truth)),
    }


__all__ = [
    "bidder_feature",
    "decoder_feature",
    "fit_q7_bid_calibration",
    "fit_ridge",
    "fixed_target_history",
    "local_feature",
    "macro_rmse",
    "predict_ridge",
    "quantize_bid_q7",
    "reporter_pairs",
]
