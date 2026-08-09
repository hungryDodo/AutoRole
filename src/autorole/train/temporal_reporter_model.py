"""Shared masked linear model used by the temporal reporter upper-bound gate."""

from __future__ import annotations

import numpy as np

from autorole.data.types import SensorGraphData


def lag_values(data: SensorGraphData, indices: np.ndarray, lag: int) -> np.ndarray:
    source = indices - lag
    valid = np.asarray(data.mask[source, 0] > 0)
    values = np.asarray(data.x[source, 0], dtype=np.float64)
    return np.where(valid, values, 0.0)


def layout(channels: int, reporters: int) -> tuple[slice, list[slice], list[int], int]:
    local = slice(1, 1 + channels)
    blocks = []
    cursor = local.stop
    for _ in range(reporters):
        blocks.append(slice(cursor, cursor + channels))
        cursor += channels
    active = list(range(cursor, cursor + reporters))
    return local, blocks, active, cursor + reporters


def fit_shared_masked_ridge(
    data: SensorGraphData,
    indices: np.ndarray,
    *,
    local_lag: int,
    reporter_lags: tuple[int, ...],
    reporter_count: int,
    ridge: float,
) -> np.ndarray:
    """Fit one model under an exact uniform distribution over K-subsets."""

    channels = data.x.shape[2]
    count = len(reporter_lags)
    local_slice, reporter_slices, active_indices, width = layout(channels, count)
    local = lag_values(data, indices, local_lag)
    reporters = [lag_values(data, indices, lag) for lag in reporter_lags]
    target = np.asarray(data.x[indices, 0], dtype=np.float64)
    target_valid = np.asarray(data.mask[indices, 0] > 0)
    p = reporter_count / count
    q = reporter_count * (reporter_count - 1) / (count * (count - 1))
    weights = np.zeros((width, channels), dtype=np.float64)
    for output in range(channels):
        valid = target_valid[:, output]
        y = target[valid, output]
        local_v = local[valid]
        reporters_v = [row[valid] for row in reporters]
        gram = np.zeros((width, width), dtype=np.float64)
        rhs = np.zeros((width,), dtype=np.float64)

        def symmetric(
            left: slice | int, right: slice | int, value: np.ndarray | float
        ) -> None:
            gram[left, right] = value
            gram[right, left] = np.asarray(value).T

        gram[0, 0] = len(y)
        rhs[0] = y.sum()
        symmetric(0, local_slice, local_v.sum(axis=0))
        gram[local_slice, local_slice] = local_v.T @ local_v
        rhs[local_slice] = local_v.T @ y
        for left, reporter in enumerate(reporters_v):
            reporter_slice = reporter_slices[left]
            symmetric(0, reporter_slice, p * reporter.sum(axis=0))
            symmetric(0, active_indices[left], p * len(y))
            symmetric(local_slice, reporter_slice, p * (local_v.T @ reporter))
            symmetric(local_slice, active_indices[left], p * local_v.sum(axis=0))
            rhs[reporter_slice] = p * (reporter.T @ y)
            rhs[active_indices[left]] = p * y.sum()
            for right, other in enumerate(reporters_v):
                probability = p if left == right else q
                gram[reporter_slice, reporter_slices[right]] = probability * (
                    reporter.T @ other
                )
                gram[reporter_slice, active_indices[right]] = (
                    probability * reporter.sum(axis=0)
                )
                gram[active_indices[right], reporter_slice] = (
                    probability * reporter.sum(axis=0)
                )
                gram[active_indices[left], active_indices[right]] = (
                    probability * len(y)
                )
        penalty = np.eye(width, dtype=np.float64) * ridge
        penalty[0, 0] = 0.0
        weights[:, output] = np.linalg.solve(gram + penalty, rhs)
    return weights


def fit_local_ridge(
    data: SensorGraphData,
    indices: np.ndarray,
    *,
    local_lag: int,
    ridge: float,
) -> np.ndarray:
    local = lag_values(data, indices, local_lag)
    target = np.asarray(data.x[indices, 0], dtype=np.float64)
    valid = np.asarray(data.mask[indices, 0] > 0)
    design = np.concatenate((np.ones((len(indices), 1)), local), axis=1)
    weights = np.zeros((design.shape[1], target.shape[1]), dtype=np.float64)
    for channel in range(target.shape[1]):
        selected = valid[:, channel]
        penalty = np.diag([0.0, *([ridge] * local.shape[1])])
        gram = design[selected].T @ design[selected] + penalty
        weights[:, channel] = np.linalg.solve(
            gram, design[selected].T @ target[selected, channel]
        )
    return weights


def model_components(
    data: SensorGraphData,
    indices: np.ndarray,
    *,
    local_lag: int,
    reporter_lags: tuple[int, ...],
    weights: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    channels = data.x.shape[2]
    local_slice, reporter_slices, active_indices, _ = layout(
        channels, len(reporter_lags)
    )
    base = weights[0] + lag_values(data, indices, local_lag) @ weights[local_slice]
    reporters = [
        lag_values(data, indices, lag) @ weights[reporter_slices[index]]
        + weights[active_indices[index]]
        for index, lag in enumerate(reporter_lags)
    ]
    return base, reporters


def selected_prediction(
    base: np.ndarray, components: list[np.ndarray], selected: tuple[int, ...]
) -> np.ndarray:
    output = base.copy()
    for reporter in selected:
        output += components[reporter]
    return output


def macro_rmse(target: np.ndarray, valid: np.ndarray, prediction: np.ndarray) -> dict:
    channel_rmse = []
    sse = 0.0
    elements = 0
    for channel in range(target.shape[1]):
        selected = valid[:, channel]
        residual = prediction[selected, channel] - target[selected, channel]
        if not residual.size:
            raise ValueError(f"validation channel {channel} has no observed targets")
        channel_sse = float(np.square(residual, dtype=np.float64).sum())
        sse += channel_sse
        elements += int(residual.size)
        channel_rmse.append(float(np.sqrt(channel_sse / residual.size)))
    return {
        "rmse": float(np.mean(channel_rmse)),
        "element_rmse": float(np.sqrt(sse / elements)),
        "target_elements": elements,
        "channel_rmse": channel_rmse,
    }


__all__ = [
    "fit_local_ridge",
    "fit_shared_masked_ridge",
    "lag_values",
    "macro_rmse",
    "model_components",
    "selected_prediction",
]
