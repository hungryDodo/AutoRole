"""Paired packet-loss semantics for the Beijing PM2.5 event-reporting task.

This module is deliberately narrower than a radio simulator.  It replays frozen
sender actions over semantic-keyed iid frame outcomes so that decoder variants
see identical attempted packets.  The result is aggregate-loss sensitivity,
not native Beijing radio evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Iterable

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_access import SharedTrigger
from autorole.data.beijing_pm25_event import _update_full, interval_indices
from autorole.data.beijing_pm25_state_space import ForecastModel


EVENT_DECODERS = ("naive_silence", "received_only", "loss_label_oracle")


@dataclass(frozen=True)
class LossSpec:
    """One direct-link aggregate-IID sensitivity condition."""

    attempt_success_probability: float
    max_retries: int
    frame_overhead_bytes: int = 9
    measurement_payload_bytes: int = 2
    status_payload_bytes: int = 1
    ack_frame_bytes: int = 4

    def __post_init__(self) -> None:
        if not 0.0 <= self.attempt_success_probability <= 1.0:
            raise ValueError("attempt success probability must be in [0, 1]")
        if self.max_retries not in (0, 1):
            raise ValueError("bounded pilot permits zero or one retry")
        sizes = (
            self.frame_overhead_bytes,
            self.measurement_payload_bytes,
            self.status_payload_bytes,
            self.ack_frame_bytes,
        )
        if any(not isinstance(value, int) or value < 0 for value in sizes):
            raise ValueError("frame byte counts must be nonnegative integers")

    @property
    def effective_success_probability(self) -> float:
        failure = 1.0 - self.attempt_success_probability
        return 1.0 - failure ** (self.max_retries + 1)


@dataclass(frozen=True)
class FrozenActionStep:
    position: int
    current_index: int
    target_index: int
    measurements: tuple[int, ...]
    statuses: tuple[int, ...]
    silent: tuple[int, ...]
    silent_centers: tuple[tuple[int, float], ...]
    sink_listen_slots: int

    def __post_init__(self) -> None:
        groups = self.measurements + self.statuses + self.silent
        if len(set(groups)) != len(groups) or any(not 0 <= node < 12 for node in groups):
            raise ValueError("action categories must be disjoint valid node indices")
        centers = {node: value for node, value in self.silent_centers}
        if set(centers) != set(self.silent) or not all(math.isfinite(v) for v in centers.values()):
            raise ValueError("every silent node needs one finite sender-local center")
        if self.sink_listen_slots < 0:
            raise ValueError("sink listen slots cannot be negative")


@dataclass(frozen=True)
class FrozenActionTrace:
    kind: str
    rate: float | None
    steps: tuple[FrozenActionStep, ...]
    action_sha256: str

    def __post_init__(self) -> None:
        if self.kind not in ("event", "periodic") or len(self.steps) < 2:
            raise ValueError("invalid frozen action trace")
        if self.kind == "event" and self.rate is None:
            raise ValueError("event trace requires a fitted rate")
        if self.kind == "periodic" and self.rate is not None:
            raise ValueError("periodic trace cannot carry an event rate")


def _action_digest(kind: str, rate: float | None, steps: Iterable[FrozenActionStep]) -> str:
    rows = []
    for step in steps:
        rows.append({
            "position": step.position,
            "current_index": step.current_index,
            "target_index": step.target_index,
            "measurements": step.measurements,
            "statuses": step.statuses,
            "silent": step.silent,
            "silent_centers": step.silent_centers,
            "sink_listen_slots": step.sink_listen_slots,
        })
    raw = json.dumps(
        {"kind": kind, "rate": rate, "steps": rows},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def freeze_event_actions(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    start: datetime,
    stop: datetime,
    *,
    rate: float = 0.25,
) -> FrozenActionTrace:
    """Freeze sender-local send-on-delta actions before any loss is drawn."""

    if rate not in trigger.thresholds or trigger.residual_variance <= 0:
        raise ValueError("event rate is not present in the fitted trigger")
    indices = interval_indices(trace, start, stop)
    cache = np.full(12, np.nan)
    steps: list[FrozenActionStep] = []
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        current, observed = trace.values[current_index], trace.observed[current_index]
        if position == 0:
            measurements = tuple(map(int, np.flatnonzero(observed)))
            statuses = tuple(map(int, np.flatnonzero(~observed)))
            silent: tuple[int, ...] = ()
        else:
            known = observed & np.isfinite(cache)
            urgency = np.full(12, -np.inf)
            urgency[known] = (
                current[known] - (cache[known] * trigger.weight + trigger.bias)
            ) ** 2 / trigger.residual_variance / trigger.thresholds[rate]
            triggered = observed & (~np.isfinite(cache) | (urgency >= 1.0))
            measurements = tuple(map(int, np.flatnonzero(triggered)))
            statuses = tuple(map(int, np.flatnonzero(~observed)))
            silent = tuple(map(int, np.flatnonzero(observed & ~triggered)))
        centers = tuple(
            (node, float(cache[node] * trigger.weight + trigger.bias)) for node in silent
        )
        step = FrozenActionStep(
            position, int(current_index), int(target_index), measurements, statuses,
            silent, centers, 12,
        )
        steps.append(step)
        if measurements:
            cache[np.asarray(measurements)] = current[np.asarray(measurements)]
    frozen = tuple(steps)
    return FrozenActionTrace("event", rate, frozen, _action_digest("event", rate, frozen))


def freeze_periodic_actions(
    trace: BeijingPM25Trace,
    start: datetime,
    stop: datetime,
) -> FrozenActionTrace:
    """Freeze the parent rotating K=3 schedule with explicit missing status."""

    indices = interval_indices(trace, start, stop)
    steps: list[FrozenActionStep] = []
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        observed = trace.observed[current_index]
        intended = set(range(12)) if position == 0 else {
            node for node in range(12) if (position + node) % 4 == 0
        }
        available = set(map(int, np.flatnonzero(observed)))
        measurements = tuple(sorted(intended & available))
        statuses = tuple(sorted(intended - available))
        step = FrozenActionStep(
            position, int(current_index), int(target_index), measurements, statuses,
            (), (), 12 if position == 0 else 3,
        )
        steps.append(step)
    frozen = tuple(steps)
    return FrozenActionTrace("periodic", None, frozen, _action_digest("periodic", None, frozen))


def _uniform(
    namespace: str, seed: int, timestamp: datetime, node: int,
    frame_class: str, attempt: int,
) -> float:
    identity = json.dumps(
        (namespace, seed, timestamp.isoformat(), STATIONS[node], frame_class, attempt),
        separators=(",", ":"), ensure_ascii=True,
    ).encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:8], "big") / 2**64


def _transport_step(
    trace: BeijingPM25Trace,
    step: FrozenActionStep,
    spec: LossSpec,
    seed: int,
    namespace: str,
) -> tuple[set[int], set[int], dict[str, int], list[dict[str, object]]]:
    delivered = {"measurement": set(), "status": set()}
    totals: dict[str, int] = {
        "measurement_frames_requested": len(step.measurements),
        "status_frames_requested": len(step.statuses),
        "measurement_tx_attempts": 0,
        "status_tx_attempts": 0,
        "retry_attempts": 0,
        "failed_frames": 0,
        "sensor_tx_bytes": 0,
        "sink_rx_bytes": 0,
        "sink_ack_tx_bytes": 0,
        "sensor_ack_rx_bytes": 0,
        "sink_listen_slots": step.sink_listen_slots,
        "sensor_ack_listen_slots": 0,
    }
    records: list[dict[str, object]] = []
    for frame_class, nodes, payload in (
        ("measurement", step.measurements, spec.measurement_payload_bytes),
        ("status", step.statuses, spec.status_payload_bytes),
    ):
        for node in nodes:
            success = False
            attempt_rows = []
            for attempt in range(spec.max_retries + 1):
                if attempt:
                    totals["retry_attempts"] += 1
                    totals["sink_listen_slots"] += 1
                totals[f"{frame_class}_tx_attempts"] += 1
                totals["sensor_tx_bytes"] += payload + spec.frame_overhead_bytes
                if spec.max_retries:
                    totals["sensor_ack_listen_slots"] += 1
                success = _uniform(
                    namespace, seed, trace.timestamps[step.current_index], node,
                    frame_class, attempt,
                ) < spec.attempt_success_probability
                attempt_rows.append((attempt, success))
                if success:
                    delivered[frame_class].add(node)
                    totals["sink_rx_bytes"] += payload + spec.frame_overhead_bytes
                    if spec.max_retries:
                        totals["sink_ack_tx_bytes"] += spec.ack_frame_bytes
                        totals["sensor_ack_rx_bytes"] += spec.ack_frame_bytes
                    break
            if not success:
                totals["failed_frames"] += 1
            records.append({
                "step": step.position,
                "timestamp": trace.timestamps[step.current_index].isoformat(),
                "node": STATIONS[node],
                "frame_class": frame_class,
                "attempts": attempt_rows,
                "delivered": success,
            })
    return delivered["measurement"], delivered["status"], totals, records


def _merge_totals(total: dict[str, int], row: dict[str, int]) -> None:
    for key, value in row.items():
        total[key] = total.get(key, 0) + int(value)


def run_lossy_arm(
    trace: BeijingPM25Trace,
    model: ForecastModel,
    trigger: SharedTrigger,
    actions: FrozenActionTrace,
    decoder: str,
    spec: LossSpec,
    *,
    transport_seed: int,
    outcome_namespace: str,
) -> tuple[dict[str, object], list[float]]:
    """Replay frozen actions and decode one paired aggregate-loss condition."""

    if actions.kind == "event" and decoder not in EVENT_DECODERS:
        raise ValueError("unsupported event loss decoder")
    if actions.kind == "periodic" and decoder != "received_only":
        raise ValueError("periodic actions have no informative-silence decoder")
    if not outcome_namespace or not isinstance(transport_seed, int):
        raise ValueError("loss outcomes require a stable namespace and integer seed")
    state, covariance = np.zeros(12), np.eye(12)
    sink_cache = np.full(12, np.nan)
    totals: dict[str, int] = {}
    node_attempts = np.zeros(12, dtype=np.int64)
    full_sse = unreported_sse = 0.0
    full_n = unreported_n = 0
    daily: dict[str, list[float]] = {}
    transport_rows: list[dict[str, object]] = []
    received_bursts: list[int] = []
    for expected_position, step in enumerate(actions.steps):
        if step.position != expected_position or step.target_index != step.current_index + 1:
            raise ValueError("frozen action trace is not contiguous")
        current, target = trace.values[step.current_index], trace.values[step.target_index]
        observed = trace.observed[step.current_index]
        target_mask = trace.observed[step.target_index]
        totals["sensing_ops"] = totals.get("sensing_ops", 0) + int(observed.sum())
        prior = model.predict(state)
        prior_covariance = model.weights.T @ covariance @ model.weights + model.process_covariance
        received_measurements, received_status, work, records = _transport_step(
            trace, step, spec, transport_seed, outcome_namespace,
        )
        _merge_totals(totals, work)
        transport_rows.extend(records)
        for record in records:
            node_attempts[STATIONS.index(str(record["node"]))] += len(record["attempts"])  # type: ignore[arg-type]
        measurement_nodes = np.asarray(sorted(received_measurements), dtype=np.int64)
        pseudo_nodes: list[int] = []
        pseudo_values: list[float] = []
        if decoder == "naive_silence":
            absent = set(range(12)) - received_measurements - received_status
            pseudo_nodes = sorted(node for node in absent if math.isfinite(sink_cache[node]))
            pseudo_values = [float(sink_cache[node] * trigger.weight + trigger.bias) for node in pseudo_nodes]
        elif decoder == "loss_label_oracle":
            center_by_node = dict(step.silent_centers)
            pseudo_nodes = list(step.silent)
            pseudo_values = [center_by_node[node] for node in pseudo_nodes]
        if pseudo_nodes:
            rate = actions.rate
            if rate is None:
                raise AssertionError("silence decoding requires an event rate")
            bound = math.sqrt(trigger.thresholds[rate] * trigger.residual_variance)
            nodes = np.concatenate((measurement_nodes, np.asarray(pseudo_nodes, dtype=np.int64)))
            values = np.concatenate((current[measurement_nodes], np.asarray(pseudo_values)))
            noise = np.concatenate((
                model.measurement_variance[measurement_nodes],
                model.measurement_variance[pseudo_nodes] + bound**2 / 3.0,
            ))
        else:
            nodes = measurement_nodes
            values = current[measurement_nodes]
            noise = model.measurement_variance[measurement_nodes]
        state, covariance = _update_full(prior, prior_covariance, nodes, values, noise)
        prediction = model.predict(state)
        if len(measurement_nodes):
            sink_cache[measurement_nodes] = current[measurement_nodes]
        errors = (prediction[target_mask] - target[target_mask]) ** 2
        step_sse, step_n = float(errors.sum()), int(target_mask.sum())
        received_mask = np.zeros(12, dtype=bool)
        received_mask[measurement_nodes] = True
        unreported = target_mask & ~received_mask
        full_sse += step_sse
        full_n += step_n
        unreported_sse += float(((prediction[unreported] - target[unreported]) ** 2).sum())
        unreported_n += int(unreported.sum())
        day = trace.timestamps[step.target_index].date().isoformat()
        daily.setdefault(day, [0.0, 0.0])
        daily[day][0] += step_sse
        daily[day][1] += step_n
        if step.position:
            received_bursts.append(len(measurement_nodes))
    raw = json.dumps(transport_rows, sort_keys=True, separators=(",", ":")).encode()
    data_tx = totals["sensor_tx_bytes"]
    ack_tx = totals["sink_ack_tx_bytes"]
    result: dict[str, object] = {
        "kind": actions.kind,
        "decoder": decoder,
        "attempt_success_probability": spec.attempt_success_probability,
        "effective_success_probability": spec.effective_success_probability,
        "max_retries": spec.max_retries,
        "full_field_mse": full_sse / full_n,
        "unreported_cell_mse": unreported_sse / unreported_n,
        "denominators": {"full": full_n, "unreported": unreported_n},
        "reports_received": totals["measurement_frames_requested"] - sum(
            1 for row in transport_rows
            if row["frame_class"] == "measurement" and not row["delivered"]
        ),
        **totals,
        "total_tx_bytes": data_tx + ack_tx,
        "total_rx_bytes": totals["sink_rx_bytes"] + totals["sensor_ack_rx_bytes"],
        "total_listener_slot_node_units": (
            totals["sink_listen_slots"] + totals["sensor_ack_listen_slots"]
        ),
        "maximum_node_tx_attempts": int(node_attempts.max()),
        "steady_received_burst_p95": float(np.quantile(received_bursts, 0.95)),
        "steady_received_burst_max": max(received_bursts),
        "action_sha256": actions.action_sha256,
        "transport_sha256": hashlib.sha256(raw).hexdigest(),
        "loss_evidence_class": "aggregate_iid_direct_link_sensitivity_not_native_radio",
        "privileged_loss_label": decoder == "loss_label_oracle",
        "admission_eligible": decoder != "loss_label_oracle",
    }
    return result, [sse / count for sse, count in daily.values()]


__all__ = [
    "EVENT_DECODERS", "FrozenActionStep", "FrozenActionTrace", "LossSpec",
    "freeze_event_actions", "freeze_periodic_actions", "run_lossy_arm",
]
