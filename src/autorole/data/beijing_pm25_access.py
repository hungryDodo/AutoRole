"""Priced logical access mechanisms for continuous Beijing event estimation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_event import (
    _greedy_covariance,
    _timer_selection,
    _update_full,
    interval_indices,
)
from autorole.data.beijing_pm25_state_space import ForecastModel


REFERENCE_ARMS = (
    "periodic_k3_slots",
    "static_k3_slots",
    "covariance_blind_k3_grant",
    "covariance_available_k3_probe_grant",
)
CANDIDATE_ARMS = tuple(
    f"shared_r{rate:02d}_status_slots" for rate in (10, 16, 25)
)
DIAGNOSTIC_ARMS = (
    "shared_r16_status_received_slots",
    "shared_r16_blind_received_slots",
    "shared_r16_blind_assume_silence_slots",
    "shared_r25_status_received_slots",
    "shared_r25_blind_received_slots",
    "shared_r25_blind_assume_silence_slots",
    "shared_r16_status_rotate3",
    "shared_r25_status_rotate3",
    "shared_r16_status_bid_cap3",
    "shared_r25_status_bid_cap3",
    "shared_r16_status_timer32_unique",
    "shared_r25_status_timer32_unique",
    "shared_r25_status_timer32_collision",
)
ACCESS_ARMS = REFERENCE_ARMS + CANDIDATE_ARMS + DIAGNOSTIC_ARMS


@dataclass(frozen=True)
class SharedTrigger:
    weight: float
    bias: float
    residual_variance: float
    thresholds: dict[float, float]
    timer_edges: dict[float, np.ndarray]
    fit_pairs: int
    fit_eligible: int
    fit_report_counts: dict[float, int]


@dataclass(frozen=True)
class AccessPlan:
    delivered: tuple[int, ...]
    silent: tuple[int, ...]
    status: tuple[int, ...]
    probes: tuple[int, ...] = ()
    bids: tuple[int, ...] = ()
    attempted_measurements: tuple[int, ...] = ()
    grant_receivers: tuple[int, ...] = ()
    sink_listen_slots: int = 0
    sensor_listen_slots: int = 0
    delay_slots: int = 0
    collided_frames: int = 0


def _pooled_ar(
    trace: BeijingPM25Trace, start: datetime, stop: datetime, ridge: float,
) -> tuple[float, float, float, int]:
    indices = interval_indices(trace, start, stop)
    left, right = [], []
    for current, target in zip(indices, indices[1:]):
        common = trace.observed[current] & trace.observed[target]
        left.extend(trace.values[current, common])
        right.extend(trace.values[target, common])
    x, y = np.asarray(left), np.asarray(right)
    design = np.column_stack((x, np.ones(len(x))))
    coefficient = np.linalg.solve(
        design.T @ design + np.diag((ridge, 0.0)), design.T @ y,
    )
    residual = y - design @ coefficient
    return (
        float(coefficient[0]), float(coefficient[1]),
        float(np.mean(residual**2)), len(y),
    )


def _report_count(
    trace: BeijingPM25Trace, indices: np.ndarray, weight: float, bias: float,
    variance: float, threshold: float,
) -> tuple[int, list[float]]:
    cache = np.full(12, np.nan)
    reports, urgency = 0, []
    for index in indices:
        observed = trace.observed[index]
        current = trace.values[index]
        first = observed & ~np.isfinite(cache)
        known = observed & np.isfinite(cache)
        score = np.full(12, -np.inf)
        score[known] = (current[known] - (cache[known] * weight + bias)) ** 2 / variance
        selected = first | (score >= threshold)
        nodes = np.flatnonzero(selected)
        reports += len(nodes)
        cache[nodes] = current[nodes]
        urgency.extend((score[nodes[~first[nodes]]] / threshold).tolist())
    return reports, urgency


def fit_shared_trigger(
    trace: BeijingPM25Trace, model_start: datetime, model_stop: datetime,
    mechanism_start: datetime, mechanism_stop: datetime, *, ridge: float,
    rates: Sequence[float] = (0.10, 0.16, 0.25), timer_bins: int = 32,
) -> SharedTrigger:
    weight, bias, variance, fit_pairs = _pooled_ar(
        trace, model_start, model_stop, ridge,
    )
    indices = interval_indices(trace, mechanism_start, mechanism_stop)
    eligible = int(trace.observed[indices].sum())
    thresholds, timer_edges, counts = {}, {}, {}
    for rate in rates:
        if not 0 < rate < 1:
            raise ValueError("shared trigger rate must be inside (0, 1)")
        low, high = 1.0e-12, 1_000.0
        for _ in range(60):
            middle = (low + high) / 2.0
            count, _ = _report_count(
                trace, indices, weight, bias, variance, middle,
            )
            if count > rate * eligible:
                low = middle
            else:
                high = middle
        count, urgency = _report_count(trace, indices, weight, bias, variance, high)
        if not urgency:
            raise ValueError("shared trigger timer fit has no violations")
        edges = np.quantile(np.asarray(urgency), np.linspace(0.0, 1.0, timer_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        edges.setflags(write=False)
        thresholds[float(rate)] = high
        timer_edges[float(rate)] = edges
        counts[float(rate)] = count
    return SharedTrigger(
        weight, bias, variance, thresholds, timer_edges, fit_pairs, eligible, counts,
    )


def _identity(arm: str) -> tuple[float, str]:
    if not arm.startswith("shared_r"):
        raise ValueError(f"not a shared-trigger arm: {arm}")
    rate = int(arm[8:10]) / 100.0
    return rate, arm[11:]


def _event_plan(
    arm: str, position: int, observed: np.ndarray, urgency: np.ndarray,
    triggered: set[int], trigger: SharedTrigger,
) -> AccessPlan:
    rate, variant = _identity(arm)
    missing = set(map(int, np.flatnonzero(~observed)))
    available = set(map(int, np.flatnonzero(observed)))
    if variant == "status_slots":
        return AccessPlan(
            tuple(sorted(triggered)), tuple(sorted(available - triggered)), tuple(sorted(missing)),
            sink_listen_slots=12,
            delay_slots=max(triggered | missing, default=-1) + 1,
        )
    if variant == "status_received_slots":
        return AccessPlan(
            tuple(sorted(triggered)), (), tuple(sorted(missing)), sink_listen_slots=12,
            delay_slots=max(triggered | missing, default=-1) + 1,
        )
    if variant == "blind_received_slots":
        return AccessPlan(
            tuple(sorted(triggered)), (), (), sink_listen_slots=12,
            delay_slots=max(triggered, default=-1) + 1,
        )
    if variant == "blind_assume_silence_slots":
        return AccessPlan(
            tuple(sorted(triggered)), tuple(sorted(set(range(12)) - triggered)), (),
            sink_listen_slots=12, delay_slots=max(triggered, default=-1) + 1,
        )
    if variant == "status_rotate3":
        active = {node for node in range(12) if (position + node) % 4 == 0}
        delivered = triggered & active
        return AccessPlan(
            tuple(sorted(delivered)), tuple(sorted((available & active) - triggered)),
            tuple(sorted(missing & active)), sink_listen_slots=3,
            delay_slots=max((node // 4 for node in delivered | (missing & active)), default=-1) + 1,
        )
    if variant == "status_bid_cap3":
        bins = {
            node: int(np.searchsorted(trigger.timer_edges[rate][1:-1], urgency[node], side="right"))
            for node in triggered
        }
        delivered = set(sorted(triggered, key=lambda node: (-bins[node], node))[:3])
        return AccessPlan(
            tuple(sorted(delivered)), tuple(sorted(available - triggered)), tuple(sorted(missing)),
            bids=tuple(sorted(triggered)), grant_receivers=tuple(sorted(triggered)),
            sink_listen_slots=12 + len(delivered), sensor_listen_slots=len(triggered),
            delay_slots=12 + len(delivered),
        )
    if variant in ("status_timer32_unique", "status_timer32_collision"):
        unique = variant.endswith("unique")
        timer = _timer_selection(
            tuple(sorted(triggered)), urgency, trigger.timer_edges[rate],
            unique=unique,
        )
        if unique:
            attempted = timer.delivered
        else:
            attempted_rows: list[int] = []
            delivered_rows: list[int] = []
            bins = {
                node: int(np.searchsorted(
                    trigger.timer_edges[rate][1:-1], urgency[node], side="right",
                ))
                for node in triggered
            }
            for slot in range(31, -1, -1):
                contenders = sorted(node for node in triggered if bins[node] == slot)
                if not contenders:
                    continue
                attempted_rows.extend(contenders)
                if len(contenders) == 1:
                    delivered_rows.extend(contenders)
                if len(delivered_rows) >= 3:
                    break
            attempted = tuple(attempted_rows)
        if len(attempted) != timer.attempted_frames:
            raise RuntimeError("timer attempt accounting diverged from access selection")
        return AccessPlan(
            timer.delivered, tuple(sorted(available - triggered)), tuple(sorted(missing)),
            attempted_measurements=attempted,
            sink_listen_slots=12 + timer.selection_delay_slots + 1,
            sensor_listen_slots=timer.listener_slot_node_units,
            delay_slots=12 + timer.selection_delay_slots + 1,
            collided_frames=timer.collided_frames,
        )
    raise ValueError(f"unsupported shared-trigger access variant: {variant}")


def _reference_plan(
    arm: str, position: int, observed: np.ndarray, covariance: np.ndarray,
    model: ForecastModel, static_nodes: tuple[int, ...],
) -> AccessPlan:
    if arm == "periodic_k3_slots":
        intended = {node for node in range(12) if (position + node) % 4 == 0}
    elif arm == "static_k3_slots":
        intended = set(static_nodes)
    elif arm == "covariance_blind_k3_grant":
        intended = set(_greedy_covariance(covariance, model, range(12)))
    elif arm == "covariance_available_k3_probe_grant":
        intended = set(_greedy_covariance(covariance, model, np.flatnonzero(observed)))
    else:
        raise ValueError(f"unsupported access reference: {arm}")
    delivered = intended & set(map(int, np.flatnonzero(observed)))
    status = intended - delivered
    if arm.startswith("covariance_"):
        probe = 12 if "available" in arm else 0
        return AccessPlan(
            tuple(sorted(delivered)), (), tuple(sorted(status)),
            probes=tuple(range(12)) if probe else (), grant_receivers=tuple(range(12)),
            sink_listen_slots=probe + 3, sensor_listen_slots=12,
            delay_slots=probe + 4,
        )
    return AccessPlan(
        tuple(sorted(delivered)), (), tuple(sorted(status)), sink_listen_slots=3,
        delay_slots=3,
    )


def _record_work(
    totals: dict[str, float | int], plan: AccessPlan, node_frames: np.ndarray,
    *, frame_overhead: int, measurement_bytes: int, status_bytes: int,
    bid_bytes: int, grant_bytes: int,
) -> None:
    measurement, status = len(plan.delivered), len(plan.status)
    attempted_nodes = plan.attempted_measurements or plan.delivered
    attempts = len(attempted_nodes)
    probes, bids = len(plan.probes), len(plan.bids)
    grants = int(bool(plan.grant_receivers))
    uplink_payload = (
        attempts * measurement_bytes + (status + probes) * status_bytes + bids * bid_bytes
    )
    uplink_frames = attempts + status + probes + bids
    downlink_payload = grants * grant_bytes
    for key, value in {
        "measurement_frames": measurement,
        "attempted_measurement_frames": attempts,
        "missing_status_frames": status,
        "availability_probe_frames": probes,
        "bid_frames": bids,
        "grant_frames": grants,
        "origin_payload_bytes": uplink_payload + downlink_payload,
        "tx_frame_bytes": uplink_payload + downlink_payload + (uplink_frames + grants) * frame_overhead,
        "rx_frame_bytes": uplink_payload + uplink_frames * frame_overhead
        + len(plan.grant_receivers) * (grant_bytes + frame_overhead),
        "sink_listen_slots": plan.sink_listen_slots,
        "sensor_listen_slots": plan.sensor_listen_slots,
        "collided_frames": plan.collided_frames,
    }.items():
        totals[key] = totals.get(key, 0) + value
    for node in attempted_nodes:
        node_frames[node] += 1
    for node in plan.status:
        node_frames[node] += 1
    for node in plan.probes:
        node_frames[node] += 1
    for node in plan.bids:
        node_frames[node] += 1


def run_access_arm(
    trace: BeijingPM25Trace, model: ForecastModel, trigger: SharedTrigger,
    start: datetime, stop: datetime, arm: str, static_nodes: tuple[int, ...],
    *, frame_overhead: int = 9, measurement_bytes: int = 2,
    status_bytes: int = 1, bid_bytes: int = 1, grant_bytes: int = 2,
) -> tuple[dict, list[float]]:
    if (
        arm not in ACCESS_ARMS
        or len(static_nodes) != 3
        or len(set(static_nodes)) != 3
        or any(not 0 <= node < 12 for node in static_nodes)
    ):
        raise ValueError("invalid Beijing access arm or static roster")
    indices = interval_indices(trace, start, stop)
    state, covariance = np.zeros(12), np.eye(12)
    cache, totals = np.full(12, np.nan), {}
    node_frames = np.zeros(12, dtype=int)
    bursts, delays, daily = [], [], {}
    action_hash = hashlib.sha256()
    full_sse = unreported_sse = 0.0
    full_n = unreported_n = 0
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        current, target = trace.values[current_index], trace.values[target_index]
        observed, target_mask = trace.observed[current_index], trace.observed[target_index]
        totals["sensing_ops"] = totals.get("sensing_ops", 0) + int(observed.sum())
        prior = model.predict(state)
        prior_covariance = model.weights.T @ covariance @ model.weights + model.process_covariance
        if position == 0:
            plan = AccessPlan(
                tuple(map(int, np.flatnonzero(observed))), (),
                tuple(map(int, np.flatnonzero(~observed))), sink_listen_slots=12,
                delay_slots=12,
            )
        elif arm in REFERENCE_ARMS:
            plan = _reference_plan(
                arm, position, observed, prior_covariance, model, static_nodes,
            )
        else:
            rate, _ = _identity(arm)
            known = observed & np.isfinite(cache)
            urgency = np.full(12, -np.inf)
            urgency[known] = (
                current[known] - (cache[known] * trigger.weight + trigger.bias)
            ) ** 2 / trigger.residual_variance / trigger.thresholds[rate]
            triggered = set(map(int, np.flatnonzero(observed & (~np.isfinite(cache) | (urgency >= 1.0)))))
            plan = _event_plan(arm, position, observed, urgency, triggered, trigger)
        delivered = np.asarray(plan.delivered, dtype=int)
        silent = np.asarray([
            node for node in plan.silent if math.isfinite(cache[node])
        ], dtype=int)
        centers = cache * trigger.weight + trigger.bias
        if len(silent):
            rate, _ = _identity(arm)
            bound = math.sqrt(trigger.thresholds[rate] * trigger.residual_variance)
            nodes = np.concatenate((delivered, silent))
            values = np.concatenate((current[delivered], centers[silent]))
            noise = np.concatenate((
                model.measurement_variance[delivered],
                model.measurement_variance[silent] + np.full(len(silent), bound**2 / 3.0),
            ))
        else:
            nodes, values, noise = delivered, current[delivered], model.measurement_variance[delivered]
        state, covariance = _update_full(prior, prior_covariance, nodes, values, noise)
        prediction = model.predict(state)
        cache[delivered] = current[delivered]
        _record_work(
            totals, plan, node_frames, frame_overhead=frame_overhead,
            measurement_bytes=measurement_bytes, status_bytes=status_bytes,
            bid_bytes=bid_bytes, grant_bytes=grant_bytes,
        )
        action_hash.update(json.dumps(plan.__dict__, sort_keys=True, separators=(",", ":")).encode())
        errors = (prediction[target_mask] - target[target_mask]) ** 2
        step_sse, step_n = float(errors.sum()), int(target_mask.sum())
        selected = np.zeros(12, dtype=bool)
        selected[delivered] = True
        unreported = target_mask & ~selected
        full_sse += step_sse
        full_n += step_n
        unreported_sse += float(((prediction[unreported] - target[unreported]) ** 2).sum())
        unreported_n += int(unreported.sum())
        day = trace.timestamps[target_index].date().isoformat()
        daily.setdefault(day, [0.0, 0.0])
        daily[day][0] += step_sse
        daily[day][1] += step_n
        if position:
            bursts.append(len(delivered))
            delays.append(plan.delay_slots)
    reports = int(totals["measurement_frames"])
    result = {
        "full_field_mse": full_sse / full_n,
        "unreported_cell_mse": unreported_sse / unreported_n,
        "denominators": {"full": full_n, "unreported": unreported_n},
        "reports": reports,
        "bootstrap_reports": int(trace.observed[indices[0]].sum()),
        "measurement_payload_bytes": reports * measurement_bytes,
        **{key: int(value) for key, value in totals.items()},
        "total_tx_frames": int(
            totals["attempted_measurement_frames"]
            + totals["missing_status_frames"]
            + totals["availability_probe_frames"]
            + totals["bid_frames"]
            + totals["grant_frames"]
        ),
        "total_listener_slot_node_units": int(
            totals["sink_listen_slots"] + totals["sensor_listen_slots"]
        ),
        "maximum_node_tx_frames": int(node_frames.max()),
        "node_tx_frame_cv": float(node_frames.std() / max(node_frames.mean(), 1.0e-12)),
        "steady_burst_p95": float(np.quantile(bursts, 0.95)),
        "steady_burst_p99": float(np.quantile(bursts, 0.99)),
        "steady_burst_max": max(bursts),
        "delay_slots_p95": float(np.quantile(delays, 0.95)),
        "delay_slots_max": max(delays),
        "action_sha256": action_hash.hexdigest(),
        "per_node_tx_frames": {
            station: int(node_frames[node]) for node, station in enumerate(STATIONS)
        },
    }
    return result, [sse / count for sse, count in daily.values()]


__all__ = [
    "ACCESS_ARMS", "CANDIDATE_ARMS", "DIAGNOSTIC_ARMS", "REFERENCE_ARMS",
    "SharedTrigger", "fit_shared_trigger", "run_access_arm",
]
