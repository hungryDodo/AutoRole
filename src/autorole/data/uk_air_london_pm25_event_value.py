"""Matched-sensing schedules and event-regime metrics for UK-AIR PM2.5."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from autorole.data.indoor_spatial_patterns_reporting import FieldModel
from autorole.data.uk_air_london_pm25_context import (
    FRONTIER_SCHEDULES,
    UKAirActionTrace,
    UKAirDecode,
    _covariance_update,
    _trace_sha,
)


@dataclass(frozen=True)
class FitSensingBudget:
    requested_node_steps: int
    source_steps: int
    node_count: int
    source_action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.source_steps < 24
            or self.node_count < 2
            or not 0 < self.requested_node_steps <= self.source_steps * self.node_count
            or len(self.source_action_sha256) != 64
        ):
            raise ValueError("invalid UK-AIR fit sensing budget")

    @property
    def requested_per_step(self) -> float:
        return self.requested_node_steps / self.source_steps


def fit_sensing_budget(trace: UKAirActionTrace) -> FitSensingBudget:
    return FitSensingBudget(
        int(trace.sensing_requested[1:].sum()),
        len(trace.sensing_requested) - 1,
        trace.sensing_requested.shape[1],
        trace.action_sha256,
    )


def build_report_all_sensed(
    trace: UKAirActionTrace, observed: np.ndarray
) -> UKAirActionTrace:
    mask = np.asarray(observed, dtype=np.bool_)
    if trace.policy != "portable_local_state" or mask.shape != trace.reports.shape:
        raise ValueError("invalid UK-AIR report-all-sensed source trace")
    reports = trace.sensing_requested & mask
    sensing = trace.sensing_requested.copy()
    return UKAirActionTrace(
        "portable_report_all_sensed",
        reports.copy(),
        sensing,
        trace.threshold,
        trace.context_model_sha256,
        trace.context_cutoff,
        _trace_sha(
            "portable_report_all_sensed",
            reports,
            sensing,
            trace.threshold,
            trace.context_model_sha256,
            trace.context_cutoff,
        ),
    )


def _requested_count(step: int, budget: FitSensingBudget) -> int:
    current = step * budget.requested_node_steps // budget.source_steps
    previous = (step - 1) * budget.requested_node_steps // budget.source_steps
    return current - previous


def build_fit_sensing_schedule(
    observed: np.ndarray,
    field: FieldModel,
    budget: FitSensingBudget,
    *,
    policy: str,
) -> UKAirActionTrace:
    mask = np.asarray(observed, dtype=np.bool_)
    if (
        mask.ndim != 2
        or mask.shape[1] != field.node_count
        or mask.shape[1] != budget.node_count
        or len(mask) - 1 != budget.source_steps
        or policy not in FRONTIER_SCHEDULES
    ):
        raise ValueError("invalid UK-AIR fit-sensing schedule input")
    sensing = np.zeros(mask.shape, dtype=np.bool_)
    reports = np.zeros(mask.shape, dtype=np.bool_)
    sensing[0], reports[0] = True, mask[0]
    covariance = field.initial_covariance.copy()
    for node in np.flatnonzero(reports[0]):
        covariance = _covariance_update(covariance, int(node), field)
    rotating_slot = 0
    for step in range(1, len(mask)):
        covariance = field.predict_covariance(covariance, diagonal=False)
        count = _requested_count(step, budget)
        if not 0 <= count <= field.node_count:
            raise ValueError("UK-AIR fit sensing rate exceeds the node roster")
        if policy == "scheduled_fit_sensing_periodic":
            selected = tuple(
                (rotating_slot + offset) % field.node_count for offset in range(count)
            )
            rotating_slot += count
        else:
            planning = covariance.copy()
            remaining = list(range(field.node_count))
            chosen: list[int] = []
            for _ in range(count):
                node = min(
                    remaining,
                    key=lambda item: (
                        float(np.trace(_covariance_update(planning, item, field))), item
                    ),
                )
                chosen.append(node)
                remaining.remove(node)
                planning = _covariance_update(planning, node, field)
            selected = tuple(chosen)
        sensing[step, list(selected)] = True
        delivered = np.asarray(
            [node for node in selected if mask[step, node]], dtype=np.int64
        )
        reports[step, delivered] = True
        for node in delivered:
            covariance = _covariance_update(covariance, int(node), field)
    if int(sensing[1:].sum()) != budget.requested_node_steps:
        raise RuntimeError("UK-AIR fit-sensing schedule failed its exact budget")
    return UKAirActionTrace(
        policy,
        reports,
        sensing,
        None,
        None,
        None,
        _trace_sha(policy, reports, sensing, None, None, None),
    )


def _loss_array(result: UKAirDecode, metric: str, loss: str) -> np.ndarray:
    if metric not in ("pre", "post") or loss not in ("mse", "mae"):
        raise ValueError("invalid UK-AIR event-value metric")
    squared = result.pre_squared_error if metric == "pre" else result.post_squared_error
    return squared if loss == "mse" else np.sqrt(squared)


def _blocks(loss: np.ndarray, block_steps: int) -> tuple[np.ndarray, np.ndarray]:
    if loss.ndim != 2 or block_steps < 1:
        raise ValueError("invalid UK-AIR event-value block input")
    numerators, denominators = [], []
    for start in range(0, len(loss), block_steps):
        row = loss[start : start + block_steps]
        numerators.append(float(np.nansum(row)))
        denominators.append(int(np.isfinite(row).sum()))
    return np.asarray(numerators), np.asarray(denominators)


def _daily_regimes(
    truth: np.ndarray,
    observed: np.ndarray,
    *,
    threshold_ug_m3: float,
) -> np.ndarray:
    source, mask = np.asarray(truth), np.asarray(observed)
    if source.shape != mask.shape or len(source) < 25 or threshold_ug_m3 <= 0:
        raise ValueError("invalid UK-AIR daily regime input")
    high = []
    for start in range(1, len(source), 24):
        stop = min(start + 24, len(source))
        values = source[start:stop][mask[start:stop]]
        if not len(values):
            raise ValueError("UK-AIR daily regime has no observed value")
        high.append(float(values.mean()) >= threshold_ug_m3)
    return np.asarray(high, dtype=np.bool_)


def compare_event_value(
    candidate: UKAirDecode,
    reference: UKAirDecode,
    truth: np.ndarray,
    observed: np.ndarray,
    *,
    metric: str,
    loss: str,
    block_steps: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    health_threshold_ug_m3: float = 15.0,
    trim_fraction: float = 0.20,
) -> dict[str, object]:
    left = _loss_array(candidate, metric, loss)
    right = _loss_array(reference, metric, loss)
    if (
        left.shape != right.shape
        or left.shape != np.asarray(truth)[1:].shape
        or not 0 < trim_fraction < 0.5
        or bootstrap_samples < 100
    ):
        raise ValueError("invalid UK-AIR event-value comparison")
    left_blocks, left_n = _blocks(left, block_steps)
    right_blocks, right_n = _blocks(right, block_steps)
    if not np.array_equal(left_n, right_n) or np.any(right_blocks <= 0):
        raise ValueError("UK-AIR event-value denominators differ")
    rng = np.random.default_rng(bootstrap_seed)
    picks = rng.integers(0, len(left_blocks), size=(bootstrap_samples, len(left_blocks)))
    gains = 1 - left_blocks[picks].sum(axis=1) / right_blocks[picks].sum(axis=1)
    finite = np.isfinite(left) & np.isfinite(right)
    node_left = np.nansum(left, axis=0)
    node_right = np.nansum(right, axis=0)
    high_days = _daily_regimes(
        truth, observed, threshold_ug_m3=health_threshold_ug_m3
    )
    if block_steps != 24 or len(high_days) != len(left_blocks):
        raise ValueError("UK-AIR health regimes require exact daily blocks")
    trim = int(math.floor(trim_fraction * len(right_blocks)))
    retained = np.argsort(right_blocks, kind="stable")[: len(right_blocks) - trim]

    def group(selector: np.ndarray) -> dict[str, object]:
        return {
            "blocks": int(selector.sum()),
            "relative_loss_gain": (
                1 - float(left_blocks[selector].sum()) / float(right_blocks[selector].sum())
            ),
        }

    return {
        "metric": metric,
        "loss": loss,
        "relative_loss_gain": 1 - float(np.nansum(left)) / float(np.nansum(right)),
        "absolute_loss_improvement": (
            float(np.nanmean(right[finite])) - float(np.nanmean(left[finite]))
        ),
        "paired_block_bootstrap_95": [
            float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))
        ],
        "positive_blocks": int(np.sum(left_blocks < right_blocks)),
        "blocks": len(left_blocks),
        "positive_block_fraction": float(np.mean(left_blocks < right_blocks)),
        "positive_nodes": int(np.sum(node_left < node_right)),
        "nodes": len(node_left),
        "health_threshold_ug_m3": health_threshold_ug_m3,
        "at_or_above_threshold": group(high_days),
        "below_threshold": group(~high_days),
        "trim_fraction_by_reference_block_loss": trim_fraction,
        "trimmed_relative_loss_gain": (
            1 - float(left_blocks[retained].sum()) / float(right_blocks[retained].sum())
        ),
    }


def daily_station_metrics(
    result: UKAirDecode,
    truth: np.ndarray,
    observed: np.ndarray,
    *,
    metric: str,
    health_threshold_ug_m3: float = 15.0,
    minimum_observed_hours: int = 18,
) -> dict[str, object]:
    source, mask = np.asarray(truth), np.asarray(observed, dtype=np.bool_)
    predictions = (
        result.pre_predictions if metric == "pre" else result.post_predictions
    )
    if (
        metric not in ("pre", "post")
        or source.shape != mask.shape
        or predictions.shape != source[1:].shape
        or not 1 <= minimum_observed_hours <= 23
        or health_threshold_ug_m3 <= 0
    ):
        raise ValueError("invalid UK-AIR daily-station metric input")
    true_daily: list[float] = []
    predicted_daily: list[float] = []
    for start in range(0, len(predictions), 24):
        stop = min(start + 24, len(predictions))
        for node in range(source.shape[1]):
            available = mask[1 + start : 1 + stop, node]
            if int(available.sum()) < minimum_observed_hours:
                continue
            true_daily.append(float(source[1 + start : 1 + stop, node][available].mean()))
            predicted_daily.append(float(predictions[start:stop, node][available].mean()))
    actual = np.asarray(true_daily)
    predicted = np.asarray(predicted_daily)
    if len(actual) < 100 or not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("UK-AIR has too few valid daily-station targets")
    errors = predicted - actual
    truth_high = actual >= health_threshold_ug_m3
    predicted_high = predicted >= health_threshold_ug_m3
    true_positive = int(np.sum(truth_high & predicted_high))
    false_negative = int(np.sum(truth_high & ~predicted_high))
    false_positive = int(np.sum(~truth_high & predicted_high))
    true_negative = int(np.sum(~truth_high & ~predicted_high))
    return {
        "metric": metric,
        "targets": len(actual),
        "minimum_observed_hours": minimum_observed_hours,
        "health_threshold_ug_m3": health_threshold_ug_m3,
        "mse": float(np.mean(errors**2)),
        "mae": float(np.mean(np.abs(errors))),
        "bias": float(np.mean(errors)),
        "true_high_targets": int(truth_high.sum()),
        "predicted_high_targets": int(predicted_high.sum()),
        "true_positive": true_positive,
        "false_negative": false_negative,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "recall": true_positive / max(true_positive + false_negative, 1),
        "precision": true_positive / max(true_positive + false_positive, 1),
        "specificity": true_negative / max(true_negative + false_positive, 1),
    }


__all__ = [
    "FitSensingBudget",
    "build_fit_sensing_schedule",
    "build_report_all_sensed",
    "compare_event_value",
    "daily_station_metrics",
    "fit_sensing_budget",
]
