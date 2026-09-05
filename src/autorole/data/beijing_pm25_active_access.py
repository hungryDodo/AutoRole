"""Active-sensing and frame-slotted access factors for Beijing PM2.5.

The mechanisms here are development-only sensitivities.  Active rosters are
chosen before the current sample, sender decisions are frozen before link
outcomes, and inactive values are never read by the policy.  The link remains
an aggregate-IID direct-star model rather than native Beijing radio evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Iterable, Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_access import SharedTrigger
from autorole.data.beijing_pm25_event import _update_full, interval_indices
from autorole.data.beijing_pm25_loss import LossSpec, _uniform
from autorole.data.beijing_pm25_state_space import ForecastModel, _greedy_covariance


SENSING_POLICIES = (
    "all12",
    "rotate6",
    "rotate8",
    "covariance6_epoch6",
    "covariance8_epoch6",
)
ACCESS_MODES = ("dedicated", "hash4", "hash6")
DECODERS = ("naive_silence", "received_only", "loss_label_oracle")


@dataclass(frozen=True)
class ActiveStep:
    position: int
    current_index: int
    target_index: int
    active: tuple[int, ...]
    measurements: tuple[int, ...]
    statuses: tuple[int, ...]
    silent: tuple[int, ...]
    role_update: bool

    def __post_init__(self) -> None:
        groups = self.measurements + self.statuses + self.silent
        if (
            tuple(sorted(groups)) != self.active
            or len(set(groups)) != len(groups)
            or any(not 0 <= node < 12 for node in self.active)
        ):
            raise ValueError("active action categories must exactly partition the active roster")


@dataclass(frozen=True)
class ActiveActionTrace:
    policy: str
    kind: str
    threshold_scale: float | None
    steps: tuple[ActiveStep, ...]
    action_sha256: str

    def __post_init__(self) -> None:
        if self.policy not in SENSING_POLICIES and self.policy != "periodic3":
            raise ValueError("unsupported active-sensing policy")
        if self.kind not in ("event", "periodic") or len(self.steps) < 2:
            raise ValueError("invalid active action trace")
        if (self.kind == "event") != (self.threshold_scale is not None):
            raise ValueError("only event traces carry a threshold scale")


@dataclass(frozen=True)
class ThresholdCalibration:
    policy: str
    scale: float
    target_measurements: int
    achieved_measurements: int
    absolute_slack: int
    grid: tuple[float, ...]


@dataclass(frozen=True)
class AccessCondition:
    mode: str
    loss: LossSpec

    def __post_init__(self) -> None:
        if self.mode not in ACCESS_MODES:
            raise ValueError("unsupported Beijing active-access mode")

    @property
    def width(self) -> int | None:
        return None if self.mode == "dedicated" else int(self.mode[4:])


def _policy_shape(policy: str) -> tuple[str, int, int]:
    if policy == "all12":
        return "all", 12, 1
    if policy.startswith("rotate"):
        return "rotate", int(policy[6:]), 1
    if policy.startswith("covariance") and "_epoch" in policy:
        left, right = policy.split("_epoch", 1)
        return "covariance", int(left[10:]), int(right)
    raise ValueError(f"unsupported active-sensing policy: {policy}")


def build_active_schedule(
    model: ForecastModel, steps: int, policy: str,
) -> tuple[tuple[tuple[int, ...], bool], ...]:
    """Build an outcome-independent pre-current active roster schedule."""

    kind, count, epoch = _policy_shape(policy)
    if steps < 2 or not 1 <= count <= 12 or epoch < 1:
        raise ValueError("invalid active-sensing schedule request")
    covariance = np.eye(12)
    active = tuple(range(12))
    rows: list[tuple[tuple[int, ...], bool]] = []
    for position in range(steps):
        prior = model.weights.T @ covariance @ model.weights + model.process_covariance
        role_update = False
        if position == 0 or kind == "all":
            active = tuple(range(12))
        elif kind == "rotate":
            start = ((position - 1) * count) % 12
            active = tuple(sorted((start + offset) % 12 for offset in range(count)))
        elif (position - 1) % epoch == 0:
            active = _greedy_covariance(prior, model, count)
            role_update = True
        selected = np.asarray(active, dtype=np.int64)
        _, covariance = _update_full(
            np.zeros(12), prior, selected, np.zeros(len(selected)),
            model.measurement_variance[selected],
        )
        rows.append((active, role_update))
    return tuple(rows)


def _action_digest(
    policy: str, kind: str, scale: float | None, steps: Iterable[ActiveStep],
) -> str:
    payload = {
        "policy": policy,
        "kind": kind,
        "threshold_scale": scale,
        "steps": [step.__dict__ for step in steps],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _freeze_event_with_schedule(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    indices: np.ndarray,
    schedule: Sequence[tuple[tuple[int, ...], bool]],
    policy: str,
    scale: float,
) -> ActiveActionTrace:
    cache = np.full(12, np.nan)
    steps: list[ActiveStep] = []
    threshold = trigger.thresholds[0.25] * scale
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        active, role_update = schedule[position]
        observed, current = trace.observed[current_index], trace.values[current_index]
        available = tuple(node for node in active if observed[node])
        statuses = tuple(node for node in active if not observed[node])
        if position == 0:
            measurements, silent = available, ()
        else:
            measurements_list, silent_list = [], []
            for node in available:
                if not math.isfinite(cache[node]):
                    measurements_list.append(node)
                    continue
                center = cache[node] * trigger.weight + trigger.bias
                score = (current[node] - center) ** 2 / trigger.residual_variance
                (measurements_list if score >= threshold else silent_list).append(node)
            measurements, silent = tuple(measurements_list), tuple(silent_list)
        step = ActiveStep(
            position, int(current_index), int(target_index), active,
            measurements, statuses, silent, role_update,
        )
        steps.append(step)
        if measurements:
            nodes = np.asarray(measurements)
            cache[nodes] = current[nodes]
    frozen = tuple(steps)
    return ActiveActionTrace(
        policy, "event", scale, frozen, _action_digest(policy, "event", scale, frozen),
    )


def freeze_event_actions(
    trace: BeijingPM25Trace, trigger: SharedTrigger, model: ForecastModel,
    start: datetime, stop: datetime, *, policy: str, threshold_scale: float,
) -> ActiveActionTrace:
    indices = interval_indices(trace, start, stop)
    schedule = build_active_schedule(model, len(indices) - 1, policy)
    return _freeze_event_with_schedule(
        trace, trigger, indices, schedule, policy, threshold_scale,
    )


def freeze_periodic_actions(
    trace: BeijingPM25Trace, start: datetime, stop: datetime,
) -> ActiveActionTrace:
    indices = interval_indices(trace, start, stop)
    rows = []
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        active = tuple(range(12)) if position == 0 else tuple(
            node for node in range(12) if (position + node) % 4 == 0
        )
        observed = trace.observed[current_index]
        measurements = tuple(node for node in active if observed[node])
        statuses = tuple(node for node in active if not observed[node])
        rows.append(ActiveStep(
            position, int(current_index), int(target_index), active,
            measurements, statuses, (), False,
        ))
    frozen = tuple(rows)
    return ActiveActionTrace(
        "periodic3", "periodic", None, frozen,
        _action_digest("periodic3", "periodic", None, frozen),
    )


def fit_threshold_scale(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    model: ForecastModel,
    start: datetime,
    stop: datetime,
    *,
    policy: str,
    target_measurements: int,
    grid: Sequence[float],
) -> ThresholdCalibration:
    values = tuple(sorted(set(float(item) for item in grid)))
    if not values or values[0] <= 0 or not all(math.isfinite(item) for item in values):
        raise ValueError("threshold grid must contain finite positive values")
    indices = interval_indices(trace, start, stop)
    schedule = build_active_schedule(model, len(indices) - 1, policy)
    rows = []
    for scale in values:
        action = _freeze_event_with_schedule(
            trace, trigger, indices, schedule, policy, scale,
        )
        count = sum(len(step.measurements) for step in action.steps)
        rows.append((abs(count - target_measurements), count > target_measurements, scale, count))
    _, _, scale, achieved = min(rows)
    return ThresholdCalibration(
        policy, scale, target_measurements, achieved,
        abs(achieved - target_measurements), values,
    )


def _slot(timestamp: datetime, node: int, frame_class: str, attempt: int, width: int) -> int:
    raw = json.dumps(
        ("beijing_active_fsa_v1", timestamp.isoformat(), STATIONS[node], frame_class, attempt),
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % width


def _transport_step(
    trace: BeijingPM25Trace,
    step: ActiveStep,
    condition: AccessCondition,
    seed: int,
    namespace: str,
) -> tuple[set[int], set[int], dict[str, int], list[dict[str, object]], np.ndarray, np.ndarray]:
    frames = [
        ("measurement", node, condition.loss.measurement_payload_bytes)
        for node in step.measurements
    ] + [
        ("status", node, condition.loss.status_payload_bytes) for node in step.statuses
    ]
    pending = frames
    delivered = {"measurement": set(), "status": set()}
    totals = {key: 0 for key in (
        "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
        "status_tx_attempts", "retry_attempts", "collision_attempts", "collision_slots",
        "failed_frames", "sensor_tx_bytes", "sink_rx_bytes", "sink_ack_tx_bytes",
        "sensor_ack_rx_bytes", "sink_listen_slots", "sensor_ack_listen_slots",
        "role_control_tx_bytes", "role_control_rx_bytes", "role_control_listener_slots",
    )}
    totals["measurement_frames_requested"] = len(step.measurements)
    totals["status_frames_requested"] = len(step.statuses)
    endpoint_tx, endpoint_rx = np.zeros(13, dtype=np.int64), np.zeros(13, dtype=np.int64)
    records: list[dict[str, object]] = []
    if step.role_update:
        role_bytes = condition.loss.frame_overhead_bytes + 2
        totals["role_control_tx_bytes"] += role_bytes
        totals["role_control_rx_bytes"] += 12 * role_bytes
        totals["role_control_listener_slots"] += 12
        endpoint_tx[12] += role_bytes
        endpoint_rx[:12] += role_bytes
    for attempt in range(condition.loss.max_retries + 1):
        width = len(step.active) if condition.width is None else condition.width
        totals["sink_listen_slots"] += width
        groups: dict[int, list[tuple[str, int, int]]] = {}
        for frame in pending:
            frame_class, node, _ = frame
            slot = node if condition.width is None else _slot(
                trace.timestamps[step.current_index], node, frame_class, attempt, width,
            )
            groups.setdefault(slot, []).append(frame)
        failed: list[tuple[str, int, int]] = []
        for slot, group in sorted(groups.items()):
            collision = len(group) > 1
            if collision:
                totals["collision_slots"] += 1
                totals["collision_attempts"] += len(group)
            for frame_class, node, payload in group:
                frame_bytes = payload + condition.loss.frame_overhead_bytes
                totals[f"{frame_class}_tx_attempts"] += 1
                totals["sensor_tx_bytes"] += frame_bytes
                totals["sensor_ack_listen_slots"] += 1
                if attempt:
                    totals["retry_attempts"] += 1
                endpoint_tx[node] += frame_bytes
                success = not collision and _uniform(
                    namespace, seed, trace.timestamps[step.current_index], node,
                    frame_class, attempt,
                ) < condition.loss.attempt_success_probability
                if success:
                    delivered[frame_class].add(node)
                    totals["sink_rx_bytes"] += frame_bytes
                    totals["sink_ack_tx_bytes"] += condition.loss.ack_frame_bytes
                    totals["sensor_ack_rx_bytes"] += condition.loss.ack_frame_bytes
                    endpoint_rx[12] += frame_bytes
                    endpoint_tx[12] += condition.loss.ack_frame_bytes
                    endpoint_rx[node] += condition.loss.ack_frame_bytes
                else:
                    failed.append((frame_class, node, payload))
                records.append({
                    "step": step.position, "attempt": attempt, "slot": slot,
                    "class": frame_class, "node": STATIONS[node],
                    "collision": collision, "delivered": success,
                })
        pending = failed
    totals["failed_frames"] = len(pending)
    return (
        delivered["measurement"], delivered["status"], totals, records,
        endpoint_tx, endpoint_rx,
    )


def run_active_access_arm(
    trace: BeijingPM25Trace,
    model: ForecastModel,
    trigger: SharedTrigger,
    actions: ActiveActionTrace,
    condition: AccessCondition,
    decoder: str,
    *,
    transport_seed: int,
    outcome_namespace: str,
) -> tuple[dict[str, object], list[float]]:
    """Replay one frozen active/action trace through a paid access condition."""

    if decoder not in DECODERS or (actions.kind == "periodic" and decoder != "received_only"):
        raise ValueError("invalid active-access decoder")
    state, covariance = np.zeros(12), np.eye(12)
    sink_cache = np.full(12, np.nan)
    totals: dict[str, int] = {}
    endpoint_tx, endpoint_rx = np.zeros(13, dtype=np.int64), np.zeros(13, dtype=np.int64)
    records: list[dict[str, object]] = []
    full_sse = unreported_sse = 0.0
    full_n = unreported_n = 0
    daily: dict[str, list[float]] = {}
    for expected_position, step in enumerate(actions.steps):
        if step.position != expected_position or step.target_index != step.current_index + 1:
            raise ValueError("active action trace is not contiguous")
        current, target = trace.values[step.current_index], trace.values[step.target_index]
        target_mask = trace.observed[step.target_index]
        totals["sensing_attempts"] = totals.get("sensing_attempts", 0) + len(step.active)
        totals["successful_senses"] = totals.get("successful_senses", 0) + sum(
            bool(trace.observed[step.current_index, node]) for node in step.active
        )
        prior = model.predict(state)
        prior_covariance = model.weights.T @ covariance @ model.weights + model.process_covariance
        received, statuses, work, attempts, node_tx, node_rx = _transport_step(
            trace, step, condition, transport_seed, outcome_namespace,
        )
        for key, value in work.items():
            totals[key] = totals.get(key, 0) + value
        endpoint_tx += node_tx
        endpoint_rx += node_rx
        records.extend(attempts)
        measurement_nodes = np.asarray(sorted(received), dtype=np.int64)
        pseudo_nodes: list[int] = []
        if decoder == "naive_silence":
            pseudo_nodes = sorted(
                node for node in set(step.active) - received - statuses
                if math.isfinite(sink_cache[node])
            )
        elif decoder == "loss_label_oracle":
            pseudo_nodes = [node for node in step.silent if math.isfinite(sink_cache[node])]
        if pseudo_nodes:
            if actions.threshold_scale is None:
                raise AssertionError("periodic trace cannot decode silence")
            pseudo = np.asarray(pseudo_nodes, dtype=np.int64)
            bound = math.sqrt(
                trigger.thresholds[0.25] * actions.threshold_scale * trigger.residual_variance,
            )
            nodes = np.concatenate((measurement_nodes, pseudo))
            values = np.concatenate((
                current[measurement_nodes],
                sink_cache[pseudo] * trigger.weight + trigger.bias,
            ))
            noise = np.concatenate((
                model.measurement_variance[measurement_nodes],
                model.measurement_variance[pseudo] + bound**2 / 3.0,
            ))
        else:
            nodes, values = measurement_nodes, current[measurement_nodes]
            noise = model.measurement_variance[measurement_nodes]
        state, covariance = _update_full(prior, prior_covariance, nodes, values, noise)
        prediction = model.predict(state)
        if len(measurement_nodes):
            sink_cache[measurement_nodes] = current[measurement_nodes]
        error = (prediction[target_mask] - target[target_mask]) ** 2
        full_sse += float(error.sum())
        full_n += int(target_mask.sum())
        unreported = target_mask.copy()
        unreported[measurement_nodes] = False
        unreported_sse += float(((prediction[unreported] - target[unreported]) ** 2).sum())
        unreported_n += int(unreported.sum())
        day = trace.timestamps[step.target_index].date().isoformat()
        daily.setdefault(day, [0.0, 0.0])
        daily[day][0] += float(error.sum())
        daily[day][1] += int(target_mask.sum())
    raw = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    total_tx = totals["sensor_tx_bytes"] + totals["sink_ack_tx_bytes"] + totals["role_control_tx_bytes"]
    total_rx = totals["sink_rx_bytes"] + totals["sensor_ack_rx_bytes"] + totals["role_control_rx_bytes"]
    result: dict[str, object] = {
        "policy": actions.policy,
        "access": condition.mode,
        "decoder": decoder,
        "full_field_mse": full_sse / full_n,
        "unreported_cell_mse": unreported_sse / unreported_n,
        "denominators": {"full": full_n, "unreported": unreported_n},
        **totals,
        "bootstrap_sensing_attempts": len(actions.steps[0].active),
        "steady_sensing_attempts": totals["sensing_attempts"] - len(actions.steps[0].active),
        "total_tx_bytes": total_tx,
        "total_rx_bytes": total_rx,
        "total_listener_slot_node_units": totals["sink_listen_slots"]
        + totals["sensor_ack_listen_slots"] + totals["role_control_listener_slots"],
        "maximum_endpoint_tx_bytes": int(endpoint_tx.max()),
        "maximum_endpoint_rx_bytes": int(endpoint_rx.max()),
        "per_endpoint_tx_bytes": [int(value) for value in endpoint_tx],
        "per_endpoint_rx_bytes": [int(value) for value in endpoint_rx],
        "action_sha256": actions.action_sha256,
        "transport_sha256": hashlib.sha256(raw).hexdigest(),
        "aggregate_iid_direct_star": True,
        "admission_eligible": decoder != "loss_label_oracle",
    }
    return result, [sse / count for sse, count in daily.values()]


__all__ = [
    "ACCESS_MODES", "DECODERS", "SENSING_POLICIES", "AccessCondition",
    "ActiveActionTrace", "ActiveStep", "ThresholdCalibration", "build_active_schedule",
    "fit_threshold_scale", "freeze_event_actions", "freeze_periodic_actions",
    "run_active_access_arm",
]
