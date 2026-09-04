"""Paired causal acquisition mechanisms for corrected Intel Lab traces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping

import numpy as np

from autorole.data.intel_event_model import (
    IntelEventModel,
    greedy_covariance_nodes,
    kalman_update,
)


RATES = (0.10, 0.16, 0.20)
REFERENCE_ARMS = (
    "periodic_k4",
    "static_information_k4",
    "covariance_available_k4",
)
EVENT_ARMS = tuple(
    f"event_r{int(rate * 100):02d}_{variant}"
    for rate in RATES
    for variant in ("silence", "received")
)
DIAGNOSTIC_ARMS = tuple(
    f"event_r{int(rate * 100):02d}_{variant}_diagonal"
    for rate in RATES
    for variant in ("silence", "received")
)
ALL_ARMS = REFERENCE_ARMS + EVENT_ARMS + DIAGNOSTIC_ARMS


@dataclass(frozen=True)
class TriggerCalibration:
    thresholds: Mapping[float, float]
    achieved_rates: Mapping[float, float]
    fit_available_samples: int

    def __post_init__(self) -> None:
        if (
            set(self.thresholds) != set(RATES)
            or set(self.achieved_rates) != set(RATES)
            or any(value <= 0 or not np.isfinite(value) for value in self.thresholds.values())
            or self.fit_available_samples <= 0
        ):
            raise ValueError("Intel trigger calibration is invalid")


def _event_identity(arm: str) -> tuple[float, str]:
    if not arm.startswith("event_r"):
        raise ValueError("Intel event arm identity is invalid")
    rate = int(arm.split("_")[1][1:]) / 100.0
    variant = arm.split("_", maxsplit=2)[2]
    if rate not in RATES or variant not in {
        "silence", "received", "silence_diagonal", "received_diagonal",
    }:
        raise ValueError("Intel event arm identity is invalid")
    return rate, variant


def _cache_scores(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model: IntelEventModel,
    threshold: float,
) -> tuple[int, int]:
    cache = np.full(model.node_count, np.nan)
    last_report = np.full(model.node_count, -1, dtype=np.int64)
    reports = available = 0
    for ordinal, step in enumerate(indices.tolist()):
        current_mask = observed[step]
        available += int(current_mask.sum())
        age = ordinal - last_report
        known = current_mask & np.isfinite(cache)
        center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
        score = np.full(model.node_count, np.inf)
        score[known] = (
            (normalized[step, known] - center[known]) ** 2
            / model.local_residual_variance
        )
        selected = current_mask & ((~known) | (score >= threshold))
        nodes = np.flatnonzero(selected)
        reports += len(nodes)
        cache[nodes] = normalized[step, nodes]
        last_report[nodes] = ordinal
    return reports, available


def fit_trigger_calibration(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
) -> TriggerCalibration:
    ordered = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    if len(ordered) < 3 or np.any(ordered[1:] != ordered[:-1] + 1):
        raise ValueError("Intel trigger fit must be one contiguous interval")
    thresholds: dict[float, float] = {}
    achieved: dict[float, float] = {}
    fit_available = int(observed[ordered].sum())
    for rate in RATES:
        low, high = 1.0e-9, 1.0
        while _cache_scores(normalized, observed, ordered, model, high)[0] > rate * fit_available:
            high *= 4.0
            if high > 1.0e12:
                raise RuntimeError("Intel trigger threshold could not be bracketed")
        for _ in range(48):
            midpoint = (low + high) * 0.5
            reports, _ = _cache_scores(
                normalized, observed, ordered, model, midpoint
            )
            if reports > rate * fit_available:
                low = midpoint
            else:
                high = midpoint
        threshold = high
        reports, available = _cache_scores(
            normalized, observed, ordered, model, threshold
        )
        thresholds[rate] = threshold
        achieved[rate] = reports / available
    return TriggerCalibration(thresholds, achieved, fit_available)


def fit_change_threshold(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    *,
    quantile: float,
) -> float:
    ordered = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    scores = []
    for left, right in zip(ordered[:-1], ordered[1:]):
        if right != left + 1:
            continue
        shared = observed[left] & observed[right]
        if shared.any():
            scores.append(float(np.mean(np.abs(normalized[right, shared] - normalized[left, shared]))))
    if not scores or not 0 < quantile < 1:
        raise ValueError("Intel change threshold fit is invalid")
    return float(np.quantile(scores, quantile))


def _regions(coords: np.ndarray) -> dict[str, np.ndarray]:
    midpoint = np.median(coords[:, :2], axis=0)
    x_low, y_low = coords[:, 0] <= midpoint[0], coords[:, 1] <= midpoint[1]
    return {
        "x_low": x_low,
        "x_high": ~x_low,
        "y_low": y_low,
        "y_high": ~y_low,
    }


def _update_metrics(
    accumulators: dict[str, list[float]],
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
    selected: np.ndarray,
    *,
    native_prediction: np.ndarray,
    native_target: np.ndarray,
    high_change: bool,
    regions: Mapping[str, np.ndarray],
) -> None:
    squared = (prediction - target) ** 2
    native_squared = (native_prediction - native_target) ** 2
    for name, subset in {
        "full": target_mask,
        "unreported": target_mask & ~selected,
        "reported": target_mask & selected,
        "high_change": target_mask if high_change else np.zeros_like(target_mask),
        "stable": target_mask if not high_change else np.zeros_like(target_mask),
        **{key: target_mask & value for key, value in regions.items()},
    }.items():
        accumulators.setdefault(f"{name}_sse", [0.0])[0] += float(squared[subset].sum())
        accumulators.setdefault(f"{name}_n", [0.0])[0] += int(subset.sum())
    accumulators.setdefault("native_sse", [0.0])[0] += float(native_squared[target_mask].sum())


def run_arm(
    raw_values: np.ndarray,
    observed: np.ndarray,
    coords: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    static_nodes: tuple[int, ...],
    arm: str,
    *,
    budget_count: int,
    change_threshold: float,
    block_steps: int,
    frame_overhead_bytes: int,
) -> dict:
    if arm not in ALL_ARMS or len(static_nodes) != budget_count:
        raise ValueError("Intel event arm or static roster is invalid")
    ordered = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    if len(ordered) < 3 or np.any(ordered[1:] != ordered[:-1] + 1):
        raise ValueError("Intel event evaluation must be one contiguous interval")
    normalized = model.normalize(raw_values, observed)
    state = np.zeros(model.node_count, dtype=np.float64)
    covariance = model.initial_covariance.copy()
    cache = np.full(model.node_count, np.nan)
    last_report = np.full(model.node_count, -1, dtype=np.int64)
    action_digest = hashlib.sha256()
    metrics: dict[str, list[float]] = {}
    reports = statuses = probes = 0
    sensing_ops = steady_available = 0
    selections: list[tuple[int, ...]] = []
    report_bursts: list[int] = []
    block_sse = np.zeros((int(np.ceil((len(ordered) - 1) / block_steps)), 2))
    region_masks = _regions(coords)
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        current_mask, target_mask = observed[current_step], observed[target_step]
        sensing_ops += int(current_mask.sum())
        if ordinal:
            state = model.predict(state)
            covariance = model.predict_covariance(covariance)
        if ordinal == 0:
            nodes = tuple(map(int, np.flatnonzero(current_mask)))
            silent: tuple[int, ...] = ()
            statuses += int((~current_mask).sum())
        elif arm == "periodic_k4":
            intended = tuple(node for node in range(model.node_count) if (ordinal + node) % 5 == 0)
            nodes = tuple(node for node in intended if current_mask[node])
            silent = ()
            statuses += len(intended) - len(nodes)
        elif arm == "static_information_k4":
            nodes = tuple(node for node in static_nodes if current_mask[node])
            silent = ()
            statuses += budget_count - len(nodes)
        elif arm == "covariance_available_k4":
            eligible = np.flatnonzero(current_mask)
            count = min(budget_count, len(eligible))
            nodes = (
                greedy_covariance_nodes(
                    covariance, model.measurement_variance, eligible, count
                )
                if count
                else ()
            )
            silent = ()
            probes += model.node_count
        else:
            rate, _ = _event_identity(arm)
            age = ordinal - last_report
            known = current_mask & np.isfinite(cache)
            center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
            score = np.full(model.node_count, np.inf)
            score[known] = (
                (normalized[current_step, known] - center[known]) ** 2
                / model.local_residual_variance
            )
            selected = current_mask & ((~known) | (score >= calibration.thresholds[rate]))
            nodes = tuple(map(int, np.flatnonzero(selected)))
            silent = tuple(map(int, np.flatnonzero(known & ~selected)))
            statuses += int((~current_mask).sum())
        node_array = np.asarray(nodes, dtype=np.int64)
        reports += len(nodes)
        if ordinal:
            steady_available += int(current_mask.sum())
            report_bursts.append(len(nodes))
        use_diagonal = arm.endswith("_diagonal")
        use_silence = "_silence" in arm
        if use_diagonal:
            covariance = np.diag(np.diag(covariance))
        observation_nodes = node_array
        observation_values = normalized[current_step, node_array]
        observation_noise = model.measurement_variance[node_array]
        if use_silence and silent:
            rate, _ = _event_identity(arm)
            silent_nodes = np.asarray(silent, dtype=np.int64)
            ages = ordinal - last_report[silent_nodes]
            centers = model.local_center(cache[silent_nodes], ages)
            bound_variance = calibration.thresholds[rate] * model.local_residual_variance / 3.0
            observation_nodes = np.concatenate((observation_nodes, silent_nodes))
            observation_values = np.concatenate((observation_values, centers))
            observation_noise = np.concatenate((
                observation_noise,
                model.measurement_variance[silent_nodes] + bound_variance,
            ))
        state, covariance = kalman_update(
            state, covariance, observation_nodes, observation_values, observation_noise
        )
        cache[node_array] = normalized[current_step, node_array]
        last_report[node_array] = ordinal
        prediction = model.predict(state)
        native_prediction = model.native(prediction)
        target_native = raw_values[target_step]
        current_target_common = current_mask & target_mask
        change = (
            float(np.mean(np.abs(
                normalized[target_step, current_target_common]
                - normalized[current_step, current_target_common]
            )))
            if current_target_common.any()
            else 0.0
        )
        selected_mask = np.zeros(model.node_count, dtype=bool)
        selected_mask[node_array] = True
        before = metrics.get("full_sse", [0.0])[0]
        _update_metrics(
            metrics,
            prediction,
            normalized[target_step],
            target_mask,
            selected_mask,
            native_prediction=native_prediction,
            native_target=target_native,
            high_change=change >= change_threshold,
            regions=region_masks,
        )
        block = ordinal // block_steps
        block_sse[block, 0] += metrics["full_sse"][0] - before
        block_sse[block, 1] += int(target_mask.sum())
        action_digest.update(json.dumps(nodes, separators=(",", ":")).encode())
        selections.append(nodes)
    changes = sum(left != right for left, right in zip(selections[:-1], selections[1:]))
    switching = sum(
        len(set(left).symmetric_difference(right))
        for left, right in zip(selections[:-1], selections[1:])
    )
    denominators = {name[:-2]: int(value[0]) for name, value in metrics.items() if name.endswith("_n")}
    losses = {
        name[:-4] + "_mse": value[0] / denominators[name[:-4]]
        for name, value in metrics.items()
        if name.endswith("_sse") and name != "native_sse" and denominators[name[:-4]]
    }
    steady_reports = reports - int(observed[ordered[0]].sum())
    frames = reports + statuses + probes
    return {
        **losses,
        "native_rmse": float(np.sqrt(metrics["native_sse"][0] / denominators["full"])),
        "denominators": denominators,
        "reports": reports,
        "sensing_ops": sensing_ops,
        "steady_reports": steady_reports,
        "steady_report_rate": steady_reports / max(steady_available, 1),
        "missing_status_frames": statuses,
        "availability_probe_frames": probes,
        "total_tx_frames": frames,
        "tx_frame_bytes": reports * (2 + frame_overhead_bytes)
        + (statuses + probes) * (1 + frame_overhead_bytes),
        "steady_report_burst_p95": float(np.quantile(report_bursts, 0.95)),
        "steady_report_burst_max": max(report_bursts),
        "selection_change_rate": changes / max(len(selections) - 1, 1),
        "mean_reporter_replacements": switching / (2 * max(len(selections) - 1, 1)),
        "action_sha256": action_digest.hexdigest(),
        "blocks": [
            {"sse": float(sse), "n": int(count)}
            for sse, count in block_sse if count > 0
        ],
    }


__all__ = [
    "ALL_ARMS",
    "DIAGNOSTIC_ARMS",
    "EVENT_ARMS",
    "RATES",
    "REFERENCE_ARMS",
    "TriggerCalibration",
    "fit_change_threshold",
    "fit_trigger_calibration",
    "run_arm",
]
