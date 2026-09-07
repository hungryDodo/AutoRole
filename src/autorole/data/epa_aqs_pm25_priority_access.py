"""Causally local abstract priority-access primitives for EPA change events.

The model counts contention minislots and frame endpoints.  It does not assign
physical time or energy and deliberately excludes link loss, capture, retries,
queues, hidden terminals, and clock error.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import ChangeCalibration, LabelData


MECHANISMS = (
    "threshold_unique_wn",
    "threshold_sift32_one_shot",
    "threshold_hash_w8_one_shot",
)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PriorityAccessWork:
    data_frame_bytes: int
    attempted_frames: int
    delivered_frames: int
    collided_frames: int
    suppressed_high_nodes: int
    access_underfilled_steps: int
    elapsed_minislots: int
    sensor_listener_minislots: int
    gateway_listener_minislots: int
    sensor_data_tx_bytes: int
    gateway_data_rx_bytes: int
    peer_data_rx_bytes: int
    gateway_close_tx_bytes: int
    sensor_close_rx_bytes: int
    per_node_attempted_frames: tuple[int, ...]
    per_node_delivered_frames: tuple[int, ...]
    per_node_collided_frames: tuple[int, ...]
    per_node_suppressed_rounds: tuple[int, ...]
    per_node_listener_minislots: tuple[int, ...]
    per_node_data_tx_bytes: tuple[int, ...]
    per_node_data_and_close_rx_bytes: tuple[int, ...]

    def __post_init__(self) -> None:
        vectors = (
            self.per_node_attempted_frames,
            self.per_node_delivered_frames,
            self.per_node_collided_frames,
            self.per_node_suppressed_rounds,
            self.per_node_listener_minislots,
            self.per_node_data_tx_bytes,
            self.per_node_data_and_close_rx_bytes,
        )
        scalars = tuple(
            value for value in self.__dict__.values() if isinstance(value, int)
        )
        if (
            self.data_frame_bytes < 1
            or any(value < 0 for value in scalars)
            or not vectors[0]
            or any(len(row) != len(vectors[0]) for row in vectors)
            or any(value < 0 for row in vectors for value in row)
            or sum(self.per_node_attempted_frames) != self.attempted_frames
            or sum(self.per_node_delivered_frames) != self.delivered_frames
            or sum(self.per_node_collided_frames) != self.collided_frames
            or sum(self.per_node_suppressed_rounds) != self.suppressed_high_nodes
            or sum(self.per_node_listener_minislots) != self.sensor_listener_minislots
            or sum(self.per_node_data_tx_bytes) != self.sensor_data_tx_bytes
            or self.sensor_data_tx_bytes != self.attempted_frames * self.data_frame_bytes
            or self.gateway_data_rx_bytes != self.delivered_frames * self.data_frame_bytes
            or self.attempted_frames != self.delivered_frames + self.collided_frames
            or sum(self.per_node_data_and_close_rx_bytes)
            != self.peer_data_rx_bytes + self.sensor_close_rx_bytes
            or self.collided_frames > self.attempted_frames
        ):
            raise ValueError("invalid EPA priority-access accounting")

    @property
    def total_endpoint_bytes(self) -> int:
        return (
            self.sensor_data_tx_bytes + self.gateway_data_rx_bytes
            + self.peer_data_rx_bytes + self.gateway_close_tx_bytes
            + self.sensor_close_rx_bytes
        )

    @property
    def maximum_sensor_tx_bytes(self) -> int:
        return max(self.per_node_data_tx_bytes)

    @property
    def maximum_sensor_rx_bytes(self) -> int:
        return max(self.per_node_data_and_close_rx_bytes)

    @property
    def maximum_sensor_listener_minislots(self) -> int:
        return max(self.per_node_listener_minislots)


@dataclass(frozen=True)
class PriorityAccessTrace:
    field: str
    deployment: str
    year: int
    mechanism: str
    semantic_seed: int
    change_calibration_sha256: str
    decision_indices: tuple[int, ...]
    detection_scores: np.ndarray
    high_node_counts: np.ndarray
    attempted_counts: np.ndarray
    delivered_counts: np.ndarray
    collision_slot_counts: np.ndarray
    elapsed_minislots: np.ndarray
    all_node_sensing_ops: int
    all_node_priority_compute_ops: int
    work: PriorityAccessWork
    trace_sha256: str
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        steps = len(self.decision_indices)
        arrays = (
            self.detection_scores, self.high_node_counts, self.attempted_counts,
            self.delivered_counts, self.collision_slot_counts, self.elapsed_minislots,
        )
        nodes = len(self.work.per_node_attempted_frames)
        if (
            not self.field or not self.deployment or self.mechanism not in MECHANISMS
            or self.semantic_seed < 1 or len(self.change_calibration_sha256) != 64
            or steps < 48 or any(row.shape != (steps,) for row in arrays)
            or any(row.flags.writeable for row in arrays)
            or np.any(~np.isfinite(self.detection_scores))
            or np.any(self.detection_scores < 0)
            or np.any(self.high_node_counts < 0)
            or np.any(self.high_node_counts > nodes)
            or np.any(self.attempted_counts > self.high_node_counts)
            or np.any(self.attempted_counts < self.delivered_counts)
            or np.any(self.delivered_counts > 2)
            or np.any(self.elapsed_minislots < 1)
            or self.all_node_sensing_ops != nodes * steps
            or self.all_node_priority_compute_ops != nodes * steps
            or int(self.attempted_counts.sum()) != self.work.attempted_frames
            or int(self.delivered_counts.sum()) != self.work.delivered_frames
            or int(np.sum(
                (self.high_node_counts >= 2) & (self.delivered_counts < 2)
            )) != self.work.access_underfilled_steps
            or int(self.elapsed_minislots.sum()) != self.work.elapsed_minislots
            or self.work.gateway_listener_minislots != self.work.elapsed_minislots
            or len(self.trace_sha256) != 64 or self.admission_eligible
        ):
            raise ValueError("invalid EPA priority-access trace")


def _payload(field: str, timestamp: str, seed: int) -> bytes:
    return json.dumps(
        ["epa-aqs-priority-access-v1", field, timestamp, seed],
        ensure_ascii=True, separators=(",", ":"),
    ).encode("ascii")


def _digest(payload: bytes, domain: str, node_id: str) -> bytes:
    return hashlib.sha256(
        domain.encode("ascii") + b"\0" + payload + b"\0" + node_id.encode("ascii")
    ).digest()


def _uniform(digest: bytes) -> float:
    return (int.from_bytes(digest[:8], "big") + 0.5) / float(1 << 64)


def _slots(
    mechanism: str,
    node_ids: Sequence[str],
    high: np.ndarray,
    payload: bytes,
    *,
    sift_alpha: float,
) -> tuple[np.ndarray, int]:
    count = len(node_ids)
    result = np.full(count, -1, dtype=np.int64)
    if mechanism == "threshold_unique_wn":
        permutation = sorted(
            range(count),
            key=lambda node: (_digest(payload, "epa-unique-wn-v1", node_ids[node]), node_ids[node]),
        )
        rank = {node: position for position, node in enumerate(permutation)}
        for node in np.flatnonzero(high):
            result[node] = rank[int(node)]
        return result, count
    if mechanism == "threshold_hash_w8_one_shot":
        for node in np.flatnonzero(high):
            result[node] = int.from_bytes(
                _digest(payload, "epa-threshold-hash-w8-v1", node_ids[int(node)])[:8], "big"
            ) % 8
        return result, 8
    if mechanism != "threshold_sift32_one_shot" or not 0 < sift_alpha < 1:
        raise ValueError("invalid EPA priority-access mechanism")
    weights = sift_alpha ** np.arange(31, -1, -1, dtype=np.float64)
    cumulative = np.cumsum(weights / weights.sum())
    for node in np.flatnonzero(high):
        draw = _uniform(_digest(payload, "epa-sift32-one-shot-v1", node_ids[int(node)]))
        result[node] = min(int(np.searchsorted(cumulative, draw, side="right")), 31)
    return result, 32


def _one_step(
    node_ids: Sequence[str],
    severity: np.ndarray,
    mechanism: str,
    payload: bytes,
    *,
    threshold: float,
    maximum_reports: int,
    data_frame_bytes: int,
    frame_overhead_bytes: int,
    sift_alpha: float,
) -> dict[str, object]:
    high = np.asarray(severity >= threshold, dtype=np.bool_)
    slots, window = _slots(mechanism, node_ids, high, payload, sift_alpha=sift_alpha)
    groups: dict[int, tuple[int, ...]] = {}
    attempted, delivered, collided = [], [], []
    elapsed = window
    for slot in range(window):
        group = tuple(int(node) for node in np.flatnonzero(slots == slot))
        if not group:
            continue
        groups[slot] = group
        attempted.extend(group)
        if len(group) == 1:
            delivered.extend(group)
            if len(delivered) == maximum_reports:
                elapsed = slot + 1
                break
        else:
            collided.extend(group)
    suppressed = tuple(
        int(node) for node in np.flatnonzero(high)
        if slots[node] >= elapsed
    )
    close_bytes = (
        frame_overhead_bytes + math.ceil(len(node_ids) / 8)
        if suppressed else 0
    )
    listener = np.zeros(len(node_ids), dtype=np.int64)
    tx_bytes = np.zeros(len(node_ids), dtype=np.int64)
    rx_bytes = np.zeros(len(node_ids), dtype=np.int64)
    for node in np.flatnonzero(high):
        listener[node] = min(int(slots[node]), elapsed)
    for node in attempted:
        tx_bytes[node] += data_frame_bytes
    for slot, group in groups.items():
        if len(group) != 1:
            continue
        for node in np.flatnonzero(high & (slots > slot)):
            rx_bytes[node] += data_frame_bytes
    for node in suppressed:
        rx_bytes[node] += close_bytes
    score = (
        float(np.partition(severity[np.asarray(delivered, dtype=np.int64)], -2)[-2])
        if len(delivered) >= 2 else 0.0
    )
    return {
        "high": tuple(int(node) for node in np.flatnonzero(high)),
        "slots": tuple(int(value) for value in slots),
        "window": window,
        "groups": groups,
        "attempted": tuple(attempted),
        "delivered": tuple(delivered),
        "collided": tuple(collided),
        "suppressed": suppressed,
        "elapsed": elapsed,
        "close_bytes": close_bytes,
        "listener": listener,
        "tx_bytes": tx_bytes,
        "rx_bytes": rx_bytes,
        "score": score,
    }


def run_threshold_priority_access(
    field: str,
    trace: EPAAQSFieldTrace,
    label: LabelData,
    calibration: ChangeCalibration,
    mechanism: str,
    semantic_seed: int,
    *,
    threshold: float = 1.0,
    maximum_reports: int = 2,
    payload_bytes: int = 4,
    frame_overhead_bytes: int = 9,
    sift_alpha: float = 0.8,
) -> PriorityAccessTrace:
    if (
        mechanism not in MECHANISMS or not field or semantic_seed < 1
        or trace.deployment != calibration.deployment
        or trace.node_ids != calibration.node_ids
        or label.severity.shape != trace.values.shape
        or threshold != 1.0 or maximum_reports != 2
        or payload_bytes < 1 or frame_overhead_bytes < 1
    ):
        raise ValueError("invalid EPA priority-access run")
    indices = tuple(np.flatnonzero(label.node_valid.all(axis=1)).tolist())
    nodes, steps = len(trace.node_ids), len(indices)
    data_frame_bytes = payload_bytes + frame_overhead_bytes
    scores, high_counts, attempts, deliveries, collision_slots, elapsed = [], [], [], [], [], []
    per_attempt = np.zeros(nodes, dtype=np.int64)
    per_delivered = np.zeros(nodes, dtype=np.int64)
    per_collided = np.zeros(nodes, dtype=np.int64)
    per_suppressed = np.zeros(nodes, dtype=np.int64)
    per_listener = np.zeros(nodes, dtype=np.int64)
    per_tx = np.zeros(nodes, dtype=np.int64)
    per_rx = np.zeros(nodes, dtype=np.int64)
    gateway_rx = peer_rx = gateway_close = sensor_close = underfilled = 0
    digest = hashlib.sha256()
    digest.update(calibration.sha256.encode())
    digest.update(f"{field}/{mechanism}/{semantic_seed}".encode())
    for index in indices:
        severity = label.severity[index]
        if not np.isfinite(severity).all():
            raise ValueError("EPA priority access read unavailable local severity")
        payload = _payload(field, trace.timestamps_gmt[index].isoformat(), semantic_seed)
        row = _one_step(
            trace.node_ids, severity, mechanism, payload, threshold=threshold,
            maximum_reports=maximum_reports, data_frame_bytes=data_frame_bytes,
            frame_overhead_bytes=frame_overhead_bytes, sift_alpha=sift_alpha,
        )
        high, attempted = row["high"], row["attempted"]
        delivered, collided, suppressed = row["delivered"], row["collided"], row["suppressed"]
        for vector, selected in (
            (per_attempt, attempted), (per_delivered, delivered),
            (per_collided, collided), (per_suppressed, suppressed),
        ):
            vector[list(selected)] += 1
        per_listener += row["listener"]
        per_tx += row["tx_bytes"]
        per_rx += row["rx_bytes"]
        high_counts.append(len(high))
        attempts.append(len(attempted))
        deliveries.append(len(delivered))
        collision_slots.append(sum(len(group) > 1 for group in row["groups"].values()))
        elapsed.append(int(row["elapsed"]))
        scores.append(float(row["score"]))
        gateway_rx += len(delivered) * data_frame_bytes
        peer_rx += int(row["rx_bytes"].sum()) - len(suppressed) * int(row["close_bytes"])
        gateway_close += int(row["close_bytes"])
        sensor_close += len(suppressed) * int(row["close_bytes"])
        underfilled += int(len(high) >= maximum_reports and len(delivered) < maximum_reports)
        digest.update(json.dumps({
            "index": index, "high": high, "slots": row["slots"],
            "attempted": attempted, "delivered": delivered,
            "collided": collided, "suppressed": suppressed,
            "elapsed": row["elapsed"], "score": row["score"],
        }, sort_keys=True, separators=(",", ":")).encode())
    work = PriorityAccessWork(
        data_frame_bytes=data_frame_bytes,
        attempted_frames=int(per_attempt.sum()), delivered_frames=int(per_delivered.sum()),
        collided_frames=int(per_collided.sum()),
        suppressed_high_nodes=int(per_suppressed.sum()), access_underfilled_steps=underfilled,
        elapsed_minislots=int(sum(elapsed)),
        sensor_listener_minislots=int(per_listener.sum()),
        gateway_listener_minislots=int(sum(elapsed)),
        sensor_data_tx_bytes=int(per_tx.sum()), gateway_data_rx_bytes=gateway_rx,
        peer_data_rx_bytes=peer_rx, gateway_close_tx_bytes=gateway_close,
        sensor_close_rx_bytes=sensor_close,
        per_node_attempted_frames=tuple(per_attempt.tolist()),
        per_node_delivered_frames=tuple(per_delivered.tolist()),
        per_node_collided_frames=tuple(per_collided.tolist()),
        per_node_suppressed_rounds=tuple(per_suppressed.tolist()),
        per_node_listener_minislots=tuple(per_listener.tolist()),
        per_node_data_tx_bytes=tuple(per_tx.tolist()),
        per_node_data_and_close_rx_bytes=tuple(per_rx.tolist()),
    )
    return PriorityAccessTrace(
        field, trace.deployment, trace.year, mechanism, semantic_seed,
        calibration.sha256, indices, _readonly(np.asarray(scores)),
        _readonly(np.asarray(high_counts, dtype=np.int64)),
        _readonly(np.asarray(attempts, dtype=np.int64)),
        _readonly(np.asarray(deliveries, dtype=np.int64)),
        _readonly(np.asarray(collision_slots, dtype=np.int64)),
        _readonly(np.asarray(elapsed, dtype=np.int64)),
        nodes * steps, nodes * steps, work, digest.hexdigest(), False,
    )


__all__ = [
    "MECHANISMS", "PriorityAccessTrace", "PriorityAccessWork",
    "run_threshold_priority_access",
]
