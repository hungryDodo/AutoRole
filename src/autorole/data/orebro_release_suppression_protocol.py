"""Small analytic transport used to localize Örebro duplicate-alarm costs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class SuppressionSpec:
    name: str
    kind: str
    window_slots: int
    score_exponent: float = 0.0
    threshold_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if not self.name or self.kind not in {
            "weighted_backoff",
            "unique_priority_timer",
            "score_censor",
            "unsuppressed",
            "static",
            "round_robin",
        }:
            raise ValueError("invalid Örebro suppression protocol identity")
        if self.window_slots <= 0 or self.score_exponent < 0.0 or self.threshold_multiplier < 1.0:
            raise ValueError("invalid Örebro suppression protocol parameters")

    @property
    def identity(self) -> str:
        return (
            f"{self.name}:w{self.window_slots}:p{self.score_exponent:g}:"
            f"m{self.threshold_multiplier:g}"
        )


def _keyed_uniform(
    seed: int, experiment_id: int, start: int, block: int, node: int
) -> float:
    raw = f"{seed}:{experiment_id}:{start}:{block}:{node}".encode("ascii")
    integer = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    return (integer + 0.5) / float(2**64)


def _priority_tier(ratio: float, edges_descending: Iterable[float]) -> int:
    for tier, edge in enumerate(edges_descending):
        if ratio >= edge:
            return tier
    raise ValueError("alarm score ratio is below the detector threshold")


def _timer_slots(
    scores: np.ndarray,
    nodes: np.ndarray,
    spec: SuppressionSpec,
    *,
    threshold: float,
    edges: tuple[float, ...],
    seed: int,
    experiment_id: int,
    start: int,
    block: int,
) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {}
    for value in nodes:
        node = int(value)
        ratio = max(float(scores[node]) / threshold, 1.0)
        if spec.kind == "unique_priority_timer":
            slot = _priority_tier(ratio, edges) * len(scores) + node
        elif spec.kind == "weighted_backoff":
            draw = _keyed_uniform(seed, experiment_id, start, block, node)
            priority = draw ** (1.0 / (ratio ** spec.score_exponent))
            slot = min(spec.window_slots - 1, int((1.0 - priority) * spec.window_slots))
        else:
            raise ValueError(f"unsupported timer protocol: {spec.kind}")
        result.setdefault(slot, []).append(node)
    return result


def _timer_block(
    schedule: Mapping[int, list[int]], *, window_slots: int
) -> dict[str, int | None]:
    attempts = collisions = collision_attempts = 0
    success_slot: int | None = None
    winner: int | None = None
    for slot, nodes in sorted(schedule.items()):
        attempts += len(nodes)
        if len(nodes) == 1:
            success_slot = int(slot)
            winner = int(nodes[0])
            break
        collisions += 1
        collision_attempts += len(nodes)
    sensor_listen = 0
    suppressed = 0
    peer_overhears = 0
    for slot, nodes in schedule.items():
        for _node in nodes:
            if success_slot is not None and slot > success_slot:
                sensor_listen += success_slot + 1
                suppressed += 1
                peer_overhears += 1
            else:
                sensor_listen += slot
    return {
        "attempts": attempts,
        "collisions": collisions,
        "collision_attempts": collision_attempts,
        "success_slot": success_slot,
        "winner": winner,
        "sink_listen": success_slot + 1 if success_slot is not None else window_slots,
        "sensor_listen": sensor_listen,
        "suppressed": suppressed,
        "peer_overhears": peer_overhears,
    }


def _fixed_block(
    reporters: np.ndarray,
    alarm_nodes: set[int],
    slot_by_node: Mapping[int, int],
    *,
    window_slots: int,
) -> dict[str, int | None]:
    slots = sorted((slot_by_node[int(node)], int(node)) for node in reporters)
    alarm_slots = [slot for slot, node in slots if node in alarm_nodes]
    first_alarm = min(alarm_slots) if alarm_slots else None
    return {
        "attempts": len(slots),
        "delivered": len(slots),
        "first_alarm_slot": first_alarm,
        "sink_listen": (max((slot for slot, _ in slots), default=window_slots - 1) + 1),
    }


def evaluate_protocol_case(
    row: Mapping[str, Any],
    spec: SuppressionSpec,
    config: Mapping[str, Any],
    *,
    candidate_threshold: float,
    static_nodes: tuple[int, ...],
    static_threshold: float,
    round_robin_threshold: float,
    network_seed: int,
) -> dict[str, Any]:
    scores = np.asarray(row["scores"], dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != 27 or not np.all(np.isfinite(scores)):
        raise ValueError("invalid Örebro detector score matrix")
    transport = config["transport"]
    payload = int(transport["alarm_payload_bytes"])
    alarm_frame = int(transport["alarm_frame_bytes"])
    ack_frame = int(transport["ack_frame_bytes"])
    slot_us = int(transport["slot_duration_us"])
    release = 20
    start = int(row["monitoring_start_block"])
    k = len(static_nodes)
    counters = {
        "attempted_reports": 0,
        "delivered_reports": 0,
        "tx_frame_bytes": 0,
        "sink_rx_frame_bytes": 0,
        "ack_tx_frame_bytes": 0,
        "ack_rx_frame_bytes": 0,
        "peer_overhear_rx_frame_bytes": 0,
        "sink_listen_slots": 0,
        "sensor_listen_slots": 0,
        "collision_slots": 0,
        "collided_tx_attempts": 0,
        "suppressed_reports": 0,
    }
    first: int | None = None
    first_slot: int | None = None
    for relative_block, current in enumerate(scores):
        absolute_block = start + relative_block
        if spec.kind == "round_robin":
            reporters = np.asarray(
                [(relative_block * k + offset) % scores.shape[1] for offset in range(k)],
                dtype=np.int64,
            )
            alarms = {int(node) for node in reporters if current[node] >= round_robin_threshold}
            slots = {int(node): offset for offset, node in enumerate(reporters)}
            block = _fixed_block(reporters, alarms, slots, window_slots=k)
        elif spec.kind == "static":
            reporters = np.asarray(
                [node for node in static_nodes if current[node] >= static_threshold],
                dtype=np.int64,
            )
            alarms = set(int(node) for node in reporters)
            slots = {node: offset for offset, node in enumerate(static_nodes)}
            block = _fixed_block(reporters, alarms, slots, window_slots=k)
        elif spec.kind in {"unsuppressed", "score_censor"}:
            threshold = candidate_threshold * spec.threshold_multiplier
            reporters = np.flatnonzero(current >= threshold)
            alarms = set(int(node) for node in reporters)
            slots = {int(node): int(node) for node in reporters}
            block = _fixed_block(reporters, alarms, slots, window_slots=27)
        else:
            reporters = np.flatnonzero(current >= candidate_threshold)
            edges = tuple(float(value) for value in config["mechanisms"]["unique_priority_ratio_edges_descending"])
            schedule = _timer_slots(
                current,
                reporters,
                spec,
                threshold=candidate_threshold,
                edges=edges,
                seed=network_seed,
                experiment_id=int(row["experiment_id"]),
                start=start,
                block=absolute_block,
            )
            block = _timer_block(schedule, window_slots=spec.window_slots)
            attempts = int(block["attempts"])
            delivered = int(block["success_slot"] is not None)
            counters["attempted_reports"] += attempts
            counters["delivered_reports"] += delivered
            counters["tx_frame_bytes"] += attempts * alarm_frame
            counters["sink_rx_frame_bytes"] += delivered * alarm_frame
            counters["ack_tx_frame_bytes"] += delivered * ack_frame
            counters["ack_rx_frame_bytes"] += delivered * ack_frame
            counters["peer_overhear_rx_frame_bytes"] += int(block["peer_overhears"]) * alarm_frame
            counters["sink_listen_slots"] += int(block["sink_listen"])
            counters["sensor_listen_slots"] += int(block["sensor_listen"])
            counters["collision_slots"] += int(block["collisions"])
            counters["collided_tx_attempts"] += int(block["collision_attempts"])
            counters["suppressed_reports"] += int(block["suppressed"])
            if delivered:
                first = relative_block
                first_slot = int(block["success_slot"])
                break
            continue
        attempts = int(block["attempts"])
        delivered = int(block["delivered"])
        counters["attempted_reports"] += attempts
        counters["delivered_reports"] += delivered
        counters["tx_frame_bytes"] += attempts * alarm_frame
        counters["sink_rx_frame_bytes"] += delivered * alarm_frame
        counters["ack_tx_frame_bytes"] += delivered * ack_frame
        counters["ack_rx_frame_bytes"] += delivered * ack_frame
        counters["sink_listen_slots"] += int(block["sink_listen"])
        if block["first_alarm_slot"] is not None:
            first = relative_block
            first_slot = int(block["first_alarm_slot"])
            break
    release_offset = release - start
    false_alarm = first is not None and first < release_offset
    miss = first is None
    censor = 1230.0
    delay = None if false_alarm or miss else float((start + first + 1 - release) * 30)
    loss = censor if false_alarm or miss else delay
    return {
        "experiment_id": int(row["experiment_id"]),
        "monitoring_start_block": start,
        "network_seed": int(network_seed),
        "mechanism": spec.identity,
        "first_alarm_relative_block": first,
        "first_alarm_slot": first_slot,
        "false_alarm": bool(false_alarm),
        "miss": bool(miss),
        "detection_delay_s": delay,
        "decision_loss_s": float(loss),
        "attempted_payload_bytes": counters["attempted_reports"] * payload,
        "delivered_payload_bytes": counters["delivered_reports"] * payload,
        "alarm_transport_latency_us": None if first_slot is None else (first_slot + 1) * slot_us,
        "feature_trace_sha256": row["feature_trace_sha256"],
        **counters,
    }


def aggregate_protocol_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    items = tuple(rows)
    if not items:
        raise ValueError("Örebro suppression aggregate requires rows")
    count = len(items)
    false_count = sum(bool(row["false_alarm"]) for row in items)
    miss_count = sum(bool(row["miss"]) for row in items)
    latencies = [int(row["alarm_transport_latency_us"]) for row in items if row["alarm_transport_latency_us"] is not None]
    summed = [
        "attempted_reports", "delivered_reports", "attempted_payload_bytes",
        "delivered_payload_bytes", "tx_frame_bytes", "sink_rx_frame_bytes",
        "ack_tx_frame_bytes", "ack_rx_frame_bytes", "peer_overhear_rx_frame_bytes",
        "sink_listen_slots", "sensor_listen_slots", "collision_slots",
        "collided_tx_attempts", "suppressed_reports",
    ]
    return {
        "case_count": count,
        "mean_decision_loss_s": float(np.mean([row["decision_loss_s"] for row in items])),
        "false_alarm_count": false_count,
        "false_alarm_rate": float(false_count / count),
        "miss_count": miss_count,
        "miss_rate": float(miss_count / count),
        "maximum_detection_delay_s": max(
            (float(row["detection_delay_s"]) for row in items if row["detection_delay_s"] is not None),
            default=None,
        ),
        "mean_alarm_transport_latency_us": float(np.mean(latencies)) if latencies else None,
        "maximum_alarm_transport_latency_us": max(latencies, default=None),
        **{field: int(sum(int(row[field]) for row in items)) for field in summed},
    }


__all__ = ["SuppressionSpec", "aggregate_protocol_rows", "evaluate_protocol_case"]
