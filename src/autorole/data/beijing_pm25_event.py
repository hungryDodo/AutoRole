"""Mask-aware event-triggered estimation primitives for Beijing PM2.5."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_state_space import ForecastModel


RATES = (0.10, 0.16, 0.25)
REFERENCE_ARMS = ("periodic_k3", "static_k3", "covariance_k3")
EVENT_VARIANTS = (
    "received",
    "silence",
    "silence_diagonal",
    "silence_age12",
    "silence_token4",
    "silence_cap3",
    "silence_timer32_unique",
    "silence_timer32_collision",
)
ARM_NAMES = REFERENCE_ARMS + tuple(
    f"event_r{int(rate * 100):02d}_{variant}"
    for rate in RATES
    for variant in EVENT_VARIANTS
)


@dataclass(frozen=True)
class TriggerCalibration:
    thresholds: Mapping[float, np.ndarray]
    timer_edges: Mapping[float, np.ndarray]
    report_counts: Mapping[float, tuple[int, ...]]
    eligible_counts: tuple[int, ...]


@dataclass(frozen=True)
class StepSelection:
    delivered: tuple[int, ...]
    silent: tuple[int, ...]
    blocked: tuple[int, ...]
    attempted_frames: int
    collided_frames: int
    listener_slot_node_units: int
    selection_delay_slots: int


def interval_indices(trace: BeijingPM25Trace, start: datetime, stop: datetime) -> np.ndarray:
    if (
        trace.values.shape != (len(trace.timestamps), 12)
        or trace.observed.shape != trace.values.shape
        or trace.station_ids != STATIONS
    ):
        raise ValueError("Beijing event trace shape or station roster changed")
    indices = np.flatnonzero(np.asarray([start <= stamp < stop for stamp in trace.timestamps]))
    hourly = all(
        (trace.timestamps[right] - trace.timestamps[left]).total_seconds() == 3600
        for left, right in zip(indices, indices[1:])
    )
    if len(indices) < 3 or not bool(np.all(np.diff(indices) == 1)) or not hourly:
        raise ValueError("Beijing interval is not one contiguous source slice")
    return indices


def _score(
    current: np.ndarray, cache: np.ndarray, model: ForecastModel,
) -> tuple[np.ndarray, np.ndarray]:
    centers = cache * model.diagonal_weights + model.diagonal_bias
    scores = model.leverage * (current - centers) ** 2 / model.local_residual_variance
    return scores, centers


def _node_report_count(
    trace: BeijingPM25Trace, indices: np.ndarray, model: ForecastModel,
    node: int, threshold: float,
) -> tuple[int, list[float]]:
    cache = math.nan
    count = 0
    triggered: list[float] = []
    for index in indices:
        if not trace.observed[index, node]:
            continue
        current = float(trace.values[index, node])
        if not math.isfinite(cache):
            cache = current
            count += 1
            continue
        center = cache * model.diagonal_weights[node] + model.diagonal_bias[node]
        score = (
            model.leverage[node] * (current - center) ** 2
            / model.local_residual_variance[node]
        )
        if score >= threshold:
            count += 1
            cache = current
            triggered.append(float(score / threshold))
    return count, triggered


def fit_trigger_calibration(
    trace: BeijingPM25Trace, model: ForecastModel, start: datetime, stop: datetime,
    rates: Sequence[float] = RATES, timer_bins: int = 32,
) -> TriggerCalibration:
    """Fit per-node thresholds and timer maps using only the declared prefix."""

    indices = interval_indices(trace, start, stop)
    if timer_bins < 2:
        raise ValueError("Beijing timer fit requires at least two bins")
    eligible = tuple(int(trace.observed[indices, node].sum()) for node in range(12))
    thresholds: dict[float, np.ndarray] = {}
    timer_edges: dict[float, np.ndarray] = {}
    counts: dict[float, tuple[int, ...]] = {}
    for rate in rates:
        if not 0 < rate < 1:
            raise ValueError("Beijing event rate must be inside (0, 1)")
        values = []
        node_counts = []
        urgency: list[float] = []
        for node in range(12):
            target = rate * eligible[node]
            low, high = 1.0e-12, 1_000.0
            for _ in range(60):
                middle = (low + high) / 2.0
                count, _ = _node_report_count(trace, indices, model, node, middle)
                if count > target:
                    low = middle
                else:
                    high = middle
            count, node_urgency = _node_report_count(trace, indices, model, node, high)
            values.append(high)
            node_counts.append(count)
            urgency.extend(node_urgency)
        array = np.asarray(values, dtype=np.float64)
        if not urgency:
            raise ValueError("Beijing trigger fit produced no finite urgency samples")
        edges = np.quantile(np.asarray(urgency), np.linspace(0.0, 1.0, timer_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        array.setflags(write=False)
        edges.setflags(write=False)
        thresholds[float(rate)] = array
        timer_edges[float(rate)] = edges
        counts[float(rate)] = tuple(node_counts)
    return TriggerCalibration(thresholds, timer_edges, counts, eligible)


def _event_identity(arm: str) -> tuple[float, str]:
    if not arm.startswith("event_r"):
        raise ValueError(f"not a Beijing event arm: {arm}")
    rate = int(arm[7:9]) / 100.0
    variant = arm[10:]
    if rate not in RATES or variant not in EVENT_VARIANTS:
        raise ValueError(f"unsupported Beijing event arm: {arm}")
    return rate, variant


def _greedy_covariance(
    covariance: np.ndarray, model: ForecastModel, eligible: Sequence[int], count: int = 3,
) -> tuple[int, ...]:
    remaining, selected, current = list(map(int, eligible)), [], covariance.copy()
    for _ in range(min(count, len(remaining))):
        choices = []
        for node in remaining:
            denominator = current[node, node] + model.measurement_variance[node]
            posterior = current - np.outer(current[:, node], current[node, :]) / denominator
            choices.append((float(np.trace(model.weights.T @ posterior @ model.weights)), node, posterior))
        _, node, current = min(choices, key=lambda row: (row[0], row[1]))
        selected.append(node)
        remaining.remove(node)
    return tuple(sorted(selected))


def _timer_selection(
    triggered: Sequence[int], urgency: np.ndarray, edges: np.ndarray, *, unique: bool,
) -> StepSelection:
    bins = {
        int(node): int(np.searchsorted(edges[1:-1], urgency[node], side="right"))
        for node in triggered
    }
    if unique:
        ordered = sorted(triggered, key=lambda node: (-bins[int(node)], int(node)))
        delivered = tuple(sorted(map(int, ordered[:3])))
        if delivered:
            last = ordered[min(2, len(ordered) - 1)]
            delay = (31 - bins[int(last)]) * 12 + int(last)
        else:
            delay = 0
        return StepSelection(
            delivered,
            tuple(),
            tuple(sorted(set(map(int, triggered)) - set(delivered))),
            len(delivered),
            0,
            len(triggered) * (delay + 1),
            delay,
        )
    delivered: list[int] = []
    attempts = collisions = delay = 0
    for slot in range(31, -1, -1):
        contenders = [int(node) for node in triggered if bins[int(node)] == slot]
        if not contenders:
            continue
        delay = 31 - slot
        attempts += len(contenders)
        if len(contenders) == 1:
            delivered.extend(contenders)
        else:
            collisions += len(contenders)
        if len(delivered) >= 3:
            delivered = delivered[:3]
            break
    kept = tuple(sorted(delivered))
    return StepSelection(
        kept,
        tuple(),
        tuple(sorted(set(map(int, triggered)) - set(kept))),
        attempts,
        collisions,
        len(triggered) * (delay + 1),
        delay,
    )


def _choose(
    arm: str, position: int, observed: np.ndarray, current: np.ndarray,
    cache: np.ndarray, age: np.ndarray, tokens: np.ndarray, covariance: np.ndarray,
    model: ForecastModel, calibration: TriggerCalibration, static_nodes: tuple[int, ...],
) -> StepSelection:
    available = tuple(map(int, np.flatnonzero(observed)))
    if arm == "periodic_k3":
        delivered = tuple(node for node in available if (position + node) % 4 == 0)
        return StepSelection(delivered, tuple(), tuple(), len(delivered), 0, 0, 0)
    if arm == "static_k3":
        delivered = tuple(node for node in static_nodes if observed[node])
        return StepSelection(delivered, tuple(), tuple(), len(delivered), 0, 0, 0)
    if arm == "covariance_k3":
        delivered = _greedy_covariance(covariance, model, available)
        return StepSelection(delivered, tuple(), tuple(), len(delivered), 0, 0, 0)
    rate, variant = _event_identity(arm)
    threshold = calibration.thresholds[rate]
    urgency = np.full(12, -np.inf)
    known = np.asarray([node for node in available if math.isfinite(cache[node])], dtype=int)
    missing = np.asarray([node for node in available if not math.isfinite(cache[node])], dtype=int)
    centers = cache[known] * model.diagonal_weights[known] + model.diagonal_bias[known]
    urgency[known] = (
        model.leverage[known] * (current[known] - centers) ** 2
        / model.local_residual_variance[known] / threshold[known]
    )
    urgency[missing] = np.inf
    triggered = set(map(int, missing)) | set(map(int, known[urgency[known] >= 1.0]))
    if variant == "silence_age12":
        triggered |= {node for node in available if age[node] >= 12}
    eligible = set(available)
    if variant == "silence_token4":
        eligible = {node for node in available if tokens[node] >= 1.0}
    admitted = tuple(sorted(triggered & eligible))
    silent = tuple(sorted(eligible - triggered))
    if variant == "silence_cap3":
        delivered = tuple(sorted(sorted(admitted, key=lambda node: (-urgency[node], node))[:3]))
        return StepSelection(
            delivered, silent, tuple(sorted(triggered - set(delivered))), len(delivered), 0, 0, 0
        )
    if variant == "silence_timer32_unique":
        row = _timer_selection(admitted, urgency, calibration.timer_edges[rate], unique=True)
        return StepSelection(
            row.delivered, silent, tuple(sorted(triggered - set(row.delivered))),
            row.attempted_frames, row.collided_frames,
            row.listener_slot_node_units, row.selection_delay_slots,
        )
    if variant == "silence_timer32_collision":
        row = _timer_selection(admitted, urgency, calibration.timer_edges[rate], unique=False)
        return StepSelection(
            row.delivered, silent, tuple(sorted(triggered - set(row.delivered))),
            row.attempted_frames, row.collided_frames,
            row.listener_slot_node_units, row.selection_delay_slots,
        )
    return StepSelection(admitted, silent, tuple(sorted(triggered - set(admitted))), len(admitted), 0, 0, 0)


def _update_full(
    prior: np.ndarray, covariance: np.ndarray, nodes: np.ndarray,
    values: np.ndarray, noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(nodes) == 0:
        return prior, covariance
    innovation = covariance[np.ix_(nodes, nodes)] + np.diag(noise)
    gain = covariance[:, nodes] @ np.linalg.inv(innovation)
    posterior = covariance - gain @ covariance[nodes, :]
    return prior + gain @ (values - prior[nodes]), (posterior + posterior.T) / 2.0


def _ratio(total: Mapping[str, float | int], prefix: str) -> float | None:
    count = int(total.get(f"{prefix}_n", 0))
    return None if count == 0 else float(total[f"{prefix}_sse"]) / count


def run_arm(
    trace: BeijingPM25Trace, model: ForecastModel, start: datetime, stop: datetime,
    arm: str, calibration: TriggerCalibration, static_nodes: tuple[int, ...],
    *, change_threshold: float, pollution_threshold: float, payload_bytes: int = 2,
) -> tuple[dict, list[float]]:
    """Run one arm on every native timestamp and score every observed next-hour target."""

    if (
        arm not in ARM_NAMES
        or len(static_nodes) != 3
        or len(set(static_nodes)) != 3
        or any(not 0 <= node < 12 for node in static_nodes)
    ):
        raise ValueError("invalid Beijing event arm or static roster")
    indices = interval_indices(trace, start, stop)
    state, covariance = np.zeros(12), np.eye(12)
    diagonal_state, diagonal_variance = np.zeros(12), np.ones(12)
    cache, age, tokens = np.full(12, np.nan), np.zeros(12, dtype=int), np.full(12, 4.0)
    totals: dict[str, float | int] = {}
    monthly: dict[int, dict[str, float | int]] = {}
    station_sse, station_n = np.zeros(12), np.zeros(12, dtype=int)
    node_reports = np.zeros(12, dtype=int)
    bursts: list[int] = []
    delays: list[int] = []
    day_rows: dict[str, list[float]] = {}
    action_digest = hashlib.sha256()
    previous: tuple[int, ...] | None = None
    event_rate = _event_identity(arm)[0] if arm.startswith("event_") else None
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        current, target = trace.values[current_index], trace.values[target_index]
        observed, target_mask = trace.observed[current_index], trace.observed[target_index]
        prior = model.predict(state)
        prior_covariance = model.weights.T @ covariance @ model.weights + model.process_covariance
        tokens = np.minimum(4.0, tokens + (event_rate or 0.0))
        if position == 0:
            delivered = tuple(map(int, np.flatnonzero(observed)))
            selection = StepSelection(delivered, tuple(), tuple(), len(delivered), 0, 0, 0)
        else:
            selection = _choose(
                arm, position, observed, current, cache, age, tokens, prior_covariance,
                model, calibration, static_nodes,
            )
        delivered = np.asarray(selection.delivered, dtype=int)
        silent = np.asarray(selection.silent, dtype=int)
        centers = cache * model.diagonal_weights + model.diagonal_bias
        if event_rate is not None and "silence" in arm:
            threshold = calibration.thresholds[event_rate]
            bounds = np.sqrt(
                threshold * model.local_residual_variance / np.maximum(model.leverage, 1.0e-12)
            )
            nodes = np.concatenate((delivered, silent))
            values = np.concatenate((current[delivered], centers[silent]))
            noise = np.concatenate((
                model.measurement_variance[delivered],
                model.measurement_variance[silent] + bounds[silent] ** 2 / 3.0,
            ))
        else:
            nodes, values, noise = delivered, current[delivered], model.measurement_variance[delivered]
        if arm.endswith("silence_diagonal"):
            diagonal_prior = diagonal_state * model.diagonal_weights + model.diagonal_bias
            diagonal_prior_variance = (
                diagonal_variance * model.diagonal_weights**2 + model.local_residual_variance
            )
            gain = diagonal_prior_variance[nodes] / (diagonal_prior_variance[nodes] + noise)
            diagonal_state, diagonal_variance = diagonal_prior.copy(), diagonal_prior_variance.copy()
            diagonal_state[nodes] += gain * (values - diagonal_prior[nodes])
            diagonal_variance[nodes] *= 1.0 - gain
            prediction = diagonal_state * model.diagonal_weights + model.diagonal_bias
        else:
            state, covariance = _update_full(prior, prior_covariance, nodes, values, noise)
            prediction = model.predict(state)
        cache[delivered] = current[delivered]
        if arm.endswith("silence_token4"):
            tokens[delivered] -= 1.0
        age += 1
        age[delivered] = 0
        node_reports[delivered] += 1
        action_digest.update(json.dumps({
            "delivered": selection.delivered,
            "silent": selection.silent,
            "blocked": selection.blocked,
            "attempted": selection.attempted_frames,
            "collided": selection.collided_frames,
            "delay_slots": selection.selection_delay_slots,
        }, sort_keys=True, separators=(",", ":")).encode())
        errors = (prediction[target_mask] - target[target_mask]) ** 2
        full_sse, full_n = float(errors.sum()), int(target_mask.sum())
        selected_mask = np.zeros(12, dtype=bool)
        selected_mask[delivered] = True
        reported = target_mask & selected_mask
        unreported = target_mask & ~selected_mask
        common = observed & target_mask
        changed = bool(common.any()) and float(np.mean(np.abs(target[common] - current[common]))) >= change_threshold
        raw_target = target[target_mask] * model.scale[target_mask] + model.mean[target_mask]
        polluted = bool(len(raw_target)) and float(np.mean(raw_target)) >= pollution_threshold
        row = {
            "full_sse": full_sse, "full_n": full_n,
            "reported_sse": float(((prediction[reported] - target[reported]) ** 2).sum()),
            "reported_n": int(reported.sum()),
            "unreported_sse": float(((prediction[unreported] - target[unreported]) ** 2).sum()),
            "unreported_n": int(unreported.sum()),
            "change_sse": full_sse if changed else 0.0, "change_n": full_n if changed else 0,
            "pollution_sse": full_sse if polluted else 0.0, "pollution_n": full_n if polluted else 0,
        }
        for key, value in row.items():
            totals[key] = totals.get(key, 0) + value
            month = trace.timestamps[target_index].month
            monthly.setdefault(month, {})[key] = monthly.setdefault(month, {}).get(key, 0) + value
        station_errors = (prediction - target) ** 2
        station_sse[target_mask] += station_errors[target_mask]
        station_n[target_mask] += 1
        day_rows.setdefault(trace.timestamps[target_index].date().isoformat(), [0.0, 0.0])
        day_rows[trace.timestamps[target_index].date().isoformat()][0] += full_sse
        day_rows[trace.timestamps[target_index].date().isoformat()][1] += full_n
        if position:
            bursts.append(len(delivered))
            delays.append(selection.selection_delay_slots)
        totals["reports"] = totals.get("reports", 0) + len(delivered)
        totals["attempted_frames"] = totals.get("attempted_frames", 0) + selection.attempted_frames
        totals["collided_frames"] = totals.get("collided_frames", 0) + selection.collided_frames
        totals["listener_slot_node_units"] = totals.get("listener_slot_node_units", 0) + selection.listener_slot_node_units
        totals["silent"] = totals.get("silent", 0) + len(silent)
        totals["blocked"] = totals.get("blocked", 0) + len(selection.blocked)
        totals["sensing_ops"] = totals.get("sensing_ops", 0) + int(observed.sum())
        if previous is not None:
            totals["set_changes"] = totals.get("set_changes", 0) + (previous != selection.delivered)
            totals["membership_switches"] = totals.get("membership_switches", 0) + len(
                set(previous) ^ set(selection.delivered)
            )
            totals["dwell_starts"] = totals.get("dwell_starts", 0) + sum(
                node not in previous for node in selection.delivered
            )
        else:
            totals["dwell_starts"] = len(selection.delivered)
        previous = selection.delivered
    reports = int(totals["reports"])
    steps = len(indices) - 1
    result = {
        "full_field_mse": _ratio(totals, "full"),
        "unreported_cell_mse": _ratio(totals, "unreported"),
        "reported_cell_mse": _ratio(totals, "reported"),
        "reported_cell_sse_share": float(totals["reported_sse"]) / float(totals["full_sse"]),
        "change_step_mse": _ratio(totals, "change"),
        "pollution_episode_mse": _ratio(totals, "pollution"),
        "denominators": {key: int(totals.get(f"{key}_n", 0)) for key in ("full", "unreported", "reported", "change", "pollution")},
        "reports": reports,
        "report_rate_over_observed_current": reports / int(totals["sensing_ops"]),
        "payload_bytes": reports * payload_bytes,
        "attempted_payload_bytes": int(totals["attempted_frames"]) * payload_bytes,
        "attempted_frames": int(totals["attempted_frames"]),
        "collided_frames": int(totals["collided_frames"]),
        "listener_slot_node_units": int(totals["listener_slot_node_units"]),
        "silent_observed_node_steps": int(totals["silent"]),
        "blocked_trigger_node_steps": int(totals["blocked"]),
        "sensing_ops": int(totals["sensing_ops"]),
        "bootstrap_reports": int(trace.observed[indices[0]].sum()),
        "steady_burst_p95": float(np.quantile(bursts, 0.95)),
        "steady_burst_p99": float(np.quantile(bursts, 0.99)),
        "steady_burst_max": max(bursts),
        "over_capacity3_steps": sum(value > 3 for value in bursts),
        "over_capacity3_rate": sum(value > 3 for value in bursts) / len(bursts),
        "selection_delay_slots_p95": float(np.quantile(delays, 0.95)),
        "selection_delay_slots_max": max(delays),
        "per_node_reports": {station: int(node_reports[node]) for node, station in enumerate(STATIONS)},
        "maximum_node_reports": int(node_reports.max()),
        "node_report_cv": float(node_reports.std() / max(node_reports.mean(), 1.0e-12)),
        "selection_change_rate": float(totals.get("set_changes", 0)) / max(steps - 1, 1),
        "membership_switch_rate": float(totals.get("membership_switches", 0)) / max((steps - 1) * 12, 1),
        "mean_reporter_dwell_steps": reports / max(int(totals.get("dwell_starts", 0)), 1),
        "action_sha256": action_digest.hexdigest(),
        "per_month": {
            str(month): {key: _ratio(row, key) for key in ("full", "unreported", "reported", "change", "pollution")}
            for month, row in sorted(monthly.items())
        },
        "per_station_mse": {
            station: float(station_sse[node] / station_n[node])
            for node, station in enumerate(STATIONS)
        },
    }
    daily = [sse / count for sse, count in day_rows.values() if count]
    return result, daily


__all__ = [
    "ARM_NAMES", "EVENT_VARIANTS", "RATES", "REFERENCE_ARMS", "TriggerCalibration",
    "fit_trigger_calibration", "interval_indices", "run_arm",
]
