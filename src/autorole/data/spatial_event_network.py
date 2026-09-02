"""Geometry, compact summaries, and bounded frame accounting for the P1R pilot."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable

import numpy as np

from autorole.sim.event_network_types import BurstLossConfig, RadioProfile
from autorole.sim.keyed_link_outcomes import KeyedLinkOutcomes, KeyedPacketIdentity


@dataclass(frozen=True)
class GeometryTree:
    node_count: int
    neighbors: tuple[tuple[int, ...], ...]
    root: int
    parent: tuple[int, ...]
    depth: tuple[int, ...]
    path_to_root: tuple[tuple[int, ...], ...]
    coordinate_sha256: str
    radio_graph_sha256: str
    data_tree_sha256: str

    @property
    def maximum_depth(self) -> int:
        return max(self.depth)

    @property
    def children(self) -> tuple[tuple[int, ...], ...]:
        rows = [[] for _ in range(self.node_count)]
        for node, parent in enumerate(self.parent):
            if parent >= 0:
                rows[parent].append(node)
        return tuple(tuple(row) for row in rows)


def _document_sha(document: object, *arrays: np.ndarray) -> str:
    digest = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode())
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def build_geometry_tree(coords_xy: np.ndarray, *, neighbors: int, maximum_hops: int) -> GeometryTree:
    """Build outcome-blind G_radio and G_data from one native coordinate tensor."""

    coords = np.asarray(coords_xy, dtype=np.float64)
    if (
        coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3
        or not np.all(np.isfinite(coords)) or len(np.unique(coords, axis=0)) != len(coords)
        or not 1 <= neighbors < len(coords) or maximum_hops < 1
    ):
        raise ValueError("finite unique native coordinates and valid graph bounds are required")
    distances = np.hypot(
        coords[:, None, 0] - coords[None, :, 0],
        coords[:, None, 1] - coords[None, :, 1],
    )
    coordinate_sha = _document_sha(
        {"schema": "autorole.native-coordinate-roster.v1", "units": "m"}, coords
    )
    ranking = distances.copy()
    np.fill_diagonal(ranking, np.inf)
    adjacency = [set() for _ in range(len(coords))]
    for node, row in enumerate(np.argsort(ranking, axis=1, kind="stable")[:, :neighbors]):
        for other_value in row:
            other = int(other_value)
            adjacency[node].add(other)
            adjacency[other].add(node)
    neighbor_rows = tuple(tuple(sorted(row)) for row in adjacency)
    edge_rows = tuple(
        (left, right, float(distances[left, right]))
        for left, row in enumerate(neighbor_rows) for right in row if left < right
    )
    graph_sha = _document_sha({
        "schema": "autorole.native-geometry-radio-proxy.v1",
        "coordinate_sha256": coordinate_sha,
        "neighbors": neighbors,
        "undirected_edges": edge_rows,
    })
    root = int(np.argmin(np.sum(distances, axis=1)))
    parent = [-2] * len(coords)
    depth = [-1] * len(coords)
    parent[root], depth[root] = -1, 0
    queue = [root]
    for node in queue:
        for other in neighbor_rows[node]:
            if depth[other] < 0:
                parent[other], depth[other] = node, depth[node] + 1
                queue.append(other)
    if len(queue) != len(coords):
        raise ValueError("native geometry radio proxy is disconnected")
    if max(depth) > maximum_hops:
        raise ValueError("native geometry data tree exceeds the finite-hop boundary")
    paths = []
    for node in range(len(coords)):
        path = [node]
        while path[-1] != root:
            path.append(parent[path[-1]])
        paths.append(tuple(path))
    tree_edges = tuple((node, parent[node]) for node in range(len(coords)) if node != root)
    tree_sha = _document_sha({
        "schema": "autorole.lexicographic-medoid-bfs-tree.v1",
        "radio_graph_sha256": graph_sha,
        "root": root,
        "edges_child_parent": tree_edges,
    })
    return GeometryTree(
        node_count=len(coords), neighbors=neighbor_rows, root=root,
        parent=tuple(parent), depth=tuple(depth), path_to_root=tuple(paths),
        coordinate_sha256=coordinate_sha, radio_graph_sha256=graph_sha,
        data_tree_sha256=tree_sha,
    )


def quantized_coordinates(coords_xy: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords_xy, dtype=np.float64)
    span = np.ptp(coords, axis=0)
    if coords.ndim != 2 or coords.shape[1] != 2 or np.any(span <= 0.0):
        raise ValueError("coordinate quantization requires a non-degenerate XY roster")
    return np.rint(255.0 * (coords - np.min(coords, axis=0)) / span).astype(np.uint8)


@dataclass(frozen=True)
class MomentSummary:
    weight: int
    weighted_x: int
    weighted_y: int
    contributors: int

    def __post_init__(self) -> None:
        bounds = ((self.weight, 0xFFFF), (self.weighted_x, 0xFFFFFF),
                  (self.weighted_y, 0xFFFFFF), (self.contributors, 0xFF))
        if any(type(value) is not int or not 0 <= value <= high for value, high in bounds):
            raise OverflowError("integer moment summary overflowed its frozen wire field")

    @property
    def has_evidence(self) -> bool:
        return self.weight > 0

    def encode(self) -> bytes:
        return (
            self.weight.to_bytes(2, "little")
            + self.weighted_x.to_bytes(3, "little")
            + self.weighted_y.to_bytes(3, "little")
            + self.contributors.to_bytes(1, "little")
        )

    @classmethod
    def decode(cls, payload: bytes) -> "MomentSummary":
        raw = bytes(payload)
        if len(raw) != 9:
            raise ValueError("moment summary must occupy exactly nine bytes")
        return cls(
            int.from_bytes(raw[:2], "little"), int.from_bytes(raw[2:5], "little"),
            int.from_bytes(raw[5:8], "little"), int(raw[8]),
        )


def merge_moments(
    local_code: int | None, qcoord: tuple[int, int], children: Iterable[MomentSummary],
    *, trigger_code: int,
) -> MomentSummary:
    values = list(children)
    if local_code is not None and not 0 <= local_code <= 254:
        raise ValueError("local score code must be in [0, 254] or unavailable")
    weight = max(int(local_code) - trigger_code, 0) if local_code is not None else 0
    return MomentSummary(
        weight + sum(row.weight for row in values),
        weight * int(qcoord[0]) + sum(row.weighted_x for row in values),
        weight * int(qcoord[1]) + sum(row.weighted_y for row in values),
        int(weight > 0) + sum(row.contributors for row in values),
    )


@dataclass(frozen=True)
class TopKSummary:
    entries: tuple[tuple[int, int], ...]

    def encode(self) -> bytes:
        if len(self.entries) > 255:
            raise OverflowError("top-k summary entry count exceeds one byte")
        raw = bytearray((len(self.entries),))
        for node, score in self.entries:
            if not 0 <= node <= 254 or not 0 <= score <= 254:
                raise ValueError("top-k wire entry is outside uint8")
            raw.extend((node, score))
        return bytes(raw)

    @classmethod
    def decode(cls, payload: bytes) -> "TopKSummary":
        raw = bytes(payload)
        if not raw or len(raw) != 1 + 2 * raw[0]:
            raise ValueError("top-k wire payload length is inconsistent")
        return cls(tuple((raw[offset], raw[offset + 1]) for offset in range(1, len(raw), 2)))


def merge_topk(
    node: int, local_code: int | None, children: Iterable[TopKSummary],
    *, trigger_code: int, k: int,
) -> TopKSummary:
    values = [] if local_code is None or local_code <= trigger_code else [(node, local_code)]
    for summary in children:
        values.extend(summary.entries)
    unique: dict[int, int] = {}
    for source, score in values:
        unique[source] = max(score, unique.get(source, -1))
    ranked = sorted(unique.items(), key=lambda row: (-row[1], row[0]))[:k]
    return TopKSummary(tuple(ranked))


_WORK_FIELDS = (
    "origin_payload_bytes", "relay_payload_byte_hops", "data_frame_bytes",
    "ack_frame_bytes", "tx_frame_bytes", "rx_frame_bytes", "tx_airtime_us",
    "rx_airtime_us", "scheduled_receive_window_us", "attempts", "retries",
    "failed_one_hop_frames",
)


class NetworkWork:
    def __init__(self, node_count: int) -> None:
        self.rows = {name: np.zeros(node_count, dtype=np.int64) for name in _WORK_FIELDS}

    def schedule_receive(self, node: int, duration_us: int) -> None:
        self.rows["scheduled_receive_window_us"][node] += duration_us

    def add(self, other: "NetworkWork") -> None:
        if set(other.rows) != set(self.rows) or any(
            other.rows[name].shape != self.rows[name].shape for name in self.rows
        ):
            raise ValueError("network work ledgers have incompatible schemas or node counts")
        for name in self.rows:
            self.rows[name] += other.rows[name]

    def summary(self) -> dict[str, object]:
        matrix = np.stack([self.rows[name] for name in _WORK_FIELDS])
        return {
            "totals": {name: int(self.rows[name].sum()) for name in _WORK_FIELDS},
            "maximum_per_node": {name: int(self.rows[name].max()) for name in _WORK_FIELDS},
            "per_node_sha256": hashlib.sha256(matrix.astype("<i8").tobytes()).hexdigest(),
        }


@dataclass(frozen=True)
class OneHopOutcome:
    delivered: bool
    acknowledged: bool
    attempts: int
    retries: int
    delivery_latency_us: int | None
    completion_latency_us: int


class KeyedFrameTransport:
    """Small no-contention frame model sharing the repository's keyed loss draws."""

    def __init__(
        self, node_count: int, *, seed: int, radio: RadioProfile,
        loss: BurstLossConfig, receive_window_us: int,
    ) -> None:
        radio.validate(), loss.validate()
        if receive_window_us <= 0:
            raise ValueError("receive_window_us must be positive")
        self.radio, self.loss = radio, loss
        self.outcomes = KeyedLinkOutcomes(seed)
        self.work = NetworkWork(node_count)
        self.receive_window_us = int(receive_window_us)

    def send(
        self, *, step: int, logical_packet: int, origin: int, final_dst: int,
        path_hop: int, src: int, dst: int, payload: bytes, origin_frame: bool,
    ) -> OneHopOutcome:
        raw = bytes(payload)
        if not raw or src == dst:
            raise ValueError("one-hop transport requires a non-empty payload and distinct endpoints")
        identity = KeyedPacketIdentity(step, logical_packet, origin, final_dst, path_hop, src, dst)
        self.work.schedule_receive(dst, self.receive_window_us)
        delivered, acknowledged, elapsed = False, False, 0
        delivery_latency: int | None = None
        attempts = 0
        for attempt in range(1, self.radio.max_retries + 2):
            attempts = attempt
            data = self.outcomes.sample(
                identity, retry_attempt=attempt, frame_type="data", burst_loss=self.loss
            )
            data_bytes = len(raw) + self.radio.frame_overhead_bytes
            data_airtime = self.radio.data_airtime_us(len(raw))
            self.work.rows["attempts"][src] += 1
            self.work.rows["data_frame_bytes"][src] += data_bytes
            self.work.rows["tx_frame_bytes"][src] += data_bytes
            self.work.rows["rx_frame_bytes"][dst] += data_bytes
            self.work.rows["tx_airtime_us"][src] += data_airtime
            self.work.rows["rx_airtime_us"][dst] += data_airtime
            if attempt == 1:
                if origin_frame:
                    self.work.rows["origin_payload_bytes"][src] += len(raw)
                else:
                    self.work.rows["relay_payload_byte_hops"][src] += len(raw)
            elapsed += data_airtime + self.radio.propagation_delay_us
            if not data.lost:
                delivered = True
                if delivery_latency is None:
                    delivery_latency = elapsed
                ack = self.outcomes.sample(
                    identity, retry_attempt=attempt, frame_type="ack", burst_loss=self.loss
                )
                ack_airtime = self.radio.ack_airtime_us()
                self.work.rows["ack_frame_bytes"][dst] += self.radio.ack_bytes
                self.work.rows["tx_frame_bytes"][dst] += self.radio.ack_bytes
                self.work.rows["rx_frame_bytes"][src] += self.radio.ack_bytes
                self.work.rows["tx_airtime_us"][dst] += ack_airtime
                self.work.rows["rx_airtime_us"][src] += ack_airtime
                elapsed += self.radio.ack_turnaround_us + ack_airtime + self.radio.propagation_delay_us
                if not ack.lost:
                    acknowledged = True
                    break
            if attempt <= self.radio.max_retries:
                self.work.rows["retries"][src] += 1
                elapsed += self.radio.retry_backoff_us
        if not delivered:
            self.work.rows["failed_one_hop_frames"][src] += 1
        return OneHopOutcome(
            delivered, acknowledged, attempts, attempts - 1, delivery_latency, elapsed
        )


__all__ = [
    "GeometryTree", "KeyedFrameTransport", "MomentSummary", "NetworkWork",
    "OneHopOutcome", "TopKSummary", "build_geometry_tree", "merge_moments",
    "merge_topk", "quantized_coordinates",
]
