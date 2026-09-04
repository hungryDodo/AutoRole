"""Directed Intel aggregate-link routing and deterministic transport sensitivity.
The Intel connectivity values are public deployment aggregates, not a packet trace.
Consequently, frame outcomes here are an explicitly labelled aggregate-IID
sensitivity model.  They must not be reported as native time-varying radio evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Iterable, Literal, Mapping

import pandas as pd

PUBLIC_AGGREGATE_SCOPE = "public_aggregate"
TRAIN_AGGREGATE_SCOPE = "train_aggregate"
AGGREGATE_IID_SENSITIVITY = "aggregate_iid_sensitivity_not_native_trace"
_EVIDENCE_SCOPES = frozenset((PUBLIC_AGGREGATE_SCOPE, TRAIN_AGGREGATE_SCOPE))
_ACCOUNTING_FIELDS = tuple("""
logical_payload_bytes payload_bytes data_frame_bytes ack_frame_bytes tx_bytes rx_bytes
hop_attempts retries data_receptions duplicate_receptions deduplicated_receptions
ack_attempts ack_successes hop_failures unacknowledged_hops requested_packets
delivered_packets failed_packets delivery_latency_us
""".split())

def _node_id(value: object) -> str:
    if isinstance(value, bool):
        raise ValueError("node IDs must be integers or non-empty strings")
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("node IDs must be integers or non-empty strings")

def _node_sort_key(value: str) -> tuple[int, object, str]:
    try:
        return (0, int(value), value)
    except ValueError:
        return (1, value, value)

def _exact_non_negative_int(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value

@dataclass(frozen=True)
class SelectedPrrMatrix:
    """Canonical selected-node matrix retaining missing and asymmetric entries."""
    node_ids: tuple[str, ...]
    probabilities: tuple[tuple[float | None, ...], ...]
    evidence_scope: str
    link_semantics: str = AGGREGATE_IID_SENSITIVITY
    native_trace: bool = False

    def __post_init__(self) -> None:
        if self.evidence_scope not in _EVIDENCE_SCOPES:
            raise ValueError("PRR evidence must be a public or train aggregate")
        if self.link_semantics != AGGREGATE_IID_SENSITIVITY or self.native_trace:
            raise ValueError("Intel links must remain aggregate-IID sensitivity values")
        if len(self.node_ids) < 2 or len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("a selected PRR matrix requires at least two unique nodes")
        if tuple(sorted(self.node_ids, key=_node_sort_key)) != self.node_ids:
            raise ValueError("selected PRR nodes must use canonical order")
        if len(self.probabilities) != len(self.node_ids) or any(
            len(row) != len(self.node_ids) for row in self.probabilities
        ):
            raise ValueError("PRR matrix shape does not match selected nodes")
        for row in self.probabilities:
            if any(value is not None and not 0.0 <= value <= 1.0 for value in row):
                raise ValueError("PRR values must be missing or in [0,1]")

    def probability(self, source: object, destination: object) -> float | None:
        source_id, destination_id = _node_id(source), _node_id(destination)
        try:
            source_index = self.node_ids.index(source_id)
            destination_index = self.node_ids.index(destination_id)
        except ValueError as exc:
            raise KeyError(f"node is outside the selected PRR matrix: {exc}") from exc
        return self.probabilities[source_index][destination_index]

def parse_selected_prr_matrix(
    connectivity: pd.DataFrame | str | Path,
    selected_nodes: Iterable[object],
    *,
    evidence_scope: str = PUBLIC_AGGREGATE_SCOPE,
) -> SelectedPrrMatrix:
    """Parse only selected Intel ``src dst prob`` aggregate connectivity rows.

    Missing reverse measurements remain missing.  Duplicate selected directed rows
    are rejected instead of silently averaging or selecting one observation.
    """
    if evidence_scope not in _EVIDENCE_SCOPES:
        raise ValueError("evidence_scope must be public_aggregate or train_aggregate")
    raw_nodes = tuple(_node_id(node) for node in selected_nodes)
    if len(raw_nodes) < 2 or len(set(raw_nodes)) != len(raw_nodes):
        raise ValueError("selected_nodes must contain at least two unique node IDs")
    nodes = tuple(sorted(raw_nodes, key=_node_sort_key))
    if isinstance(connectivity, (str, Path)):
        frame = pd.read_csv(
            Path(connectivity), sep=r"\s+", names=("src", "dst", "prob"),
            engine="python",
        )
    elif isinstance(connectivity, pd.DataFrame):
        frame = connectivity.copy()
    else:
        raise TypeError("connectivity must be a DataFrame or whitespace-delimited path")
    if not {"src", "dst", "prob"}.issubset(frame.columns):
        raise ValueError("connectivity must contain src, dst, and prob columns")
    selected = set(nodes)
    entries: dict[tuple[str, str], float] = {}
    seen_nodes: set[str] = set()
    for row in frame.loc[:, ["src", "dst", "prob"]].itertuples(index=False):
        source, destination = _node_id(row.src), _node_id(row.dst)
        if source not in selected or destination not in selected:
            continue
        try:
            probability = float(row.prob)
        except (TypeError, ValueError) as exc:
            raise ValueError("selected PRR values must be numeric") from exc
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("selected PRR values must be finite and in [0,1]")
        key = (source, destination)
        if key in entries:
            raise ValueError(
                f"duplicate selected directed PRR row: {source}->{destination}"
            )
        entries[key] = probability
        seen_nodes.update(key)
    absent = sorted(selected - seen_nodes, key=_node_sort_key)
    if absent:
        raise ValueError(f"selected nodes absent from connectivity values: {absent}")
    probabilities = tuple(
        tuple(entries.get((source, destination)) for destination in nodes)
        for source in nodes
    )
    return SelectedPrrMatrix(nodes, probabilities, evidence_scope)

@dataclass(frozen=True)
class DirectedDataPath:
    source: str
    nodes: tuple[str, ...]
    bidirectional_etx: float
    end_to_end_data_probability: float
    end_to_end_ack_probability: float

    @property
    def hops(self) -> int:
        return len(self.nodes) - 1
@dataclass(frozen=True)
class DirectedDataTree:
    """One deterministic parent and source-to-root data path per selected mote."""
    matrix: SelectedPrrMatrix
    root: str
    min_prr: float
    max_hops: int
    parent_edges: tuple[tuple[str, str], ...]
    paths: tuple[DirectedDataPath, ...]

    @property
    def link_semantics(self) -> str:
        return self.matrix.link_semantics

    @property
    def maximum_hops(self) -> int:
        return max(path.hops for path in self.paths)

    def path_for(self, source: object) -> DirectedDataPath:
        source_id = _node_id(source)
        for path in self.paths:
            if path.source == source_id:
                return path
        raise KeyError(f"source is outside the directed data tree: {source_id}")

    @property
    def end_to_end_data_probabilities(self) -> dict[str, float]:
        return {path.source: path.end_to_end_data_probability for path in self.paths}

    @property
    def end_to_end_ack_probabilities(self) -> dict[str, float]:
        return {path.source: path.end_to_end_ack_probability for path in self.paths}


def tree_from_parents(
    matrix: SelectedPrrMatrix, root: str, min_prr: float, max_hops: int,
    parent: Mapping[str, str],
) -> DirectedDataTree:
    paths = []
    for source in matrix.node_ids:
        nodes, cursor = [source], source
        while cursor != root:
            if cursor not in parent:
                raise ValueError(f"collection tree does not route selected node {cursor}")
            cursor = parent[cursor]
            if cursor in nodes or len(nodes) > max_hops:
                raise ValueError("collection tree is cyclic or exceeds max_hops")
            nodes.append(cursor)
        data_probability, ack_probability, etx = 1.0, 1.0, 0.0
        for child, destination in zip(nodes, nodes[1:]):
            data = matrix.probability(child, destination)
            ack = matrix.probability(destination, child)
            if data is None or ack is None:
                raise ValueError("tree path uses an unmeasured directed link")
            data_probability *= data
            ack_probability *= ack
            etx += 1.0 / (data * ack)
        paths.append(DirectedDataPath(
            source, tuple(nodes), etx, data_probability, ack_probability,
        ))
    edges = tuple(sorted(parent.items(), key=lambda item: _node_sort_key(item[0])))
    return DirectedDataTree(matrix, root, min_prr, max_hops, edges, tuple(paths))

def build_directed_data_tree(
    matrix: SelectedPrrMatrix,
    *,
    root: object,
    min_prr: float,
    max_hops: int,
) -> DirectedDataTree:
    """Build a bounded shortest-path tree using ``1 / (p_data * p_ack)`` ETX."""
    if not isinstance(matrix, SelectedPrrMatrix):
        raise TypeError("matrix must be SelectedPrrMatrix")
    root_id = _node_id(root)
    if root_id not in matrix.node_ids:
        raise ValueError("root must be one selected Intel mote")
    try:
        threshold = float(min_prr)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_prr must be finite and in (0,1]") from exc
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("min_prr must be finite and in (0,1]")
    if type(max_hops) is not int or max_hops < 1:
        raise ValueError("max_hops must be a positive integer")
    rank = {node: index for index, node in enumerate(matrix.node_ids)}
    adjacency: dict[str, list[tuple[str, float]]] = {node: [] for node in matrix.node_ids}
    for left_index, left in enumerate(matrix.node_ids):
        for right in matrix.node_ids[left_index + 1 :]:
            forward = matrix.probability(left, right)
            reverse = matrix.probability(right, left)
            if forward is None or reverse is None:
                continue
            if forward < threshold or reverse < threshold:
                continue
            cost = 1.0 / (forward * reverse)
            adjacency[left].append((right, cost))
            adjacency[right].append((left, cost))
    for node in adjacency:
        adjacency[node].sort(key=lambda item: rank[item[0]])
    if not adjacency[root_id]:
        raise ValueError("root has no eligible link measured in both directions")
    root_path = (rank[root_id],)
    best: dict[str, tuple[float, int, tuple[int, ...]]] = {
        root_id: (0.0, 0, root_path)}
    parent: dict[str, str] = {}
    heap = [(0.0, 0, root_path, root_id)]
    while heap:
        distance, hops, path_rank, node = heapq.heappop(heap)
        if best.get(node) != (distance, hops, path_rank) or hops >= max_hops:
            continue
        for neighbor, cost in adjacency[node]:
            candidate = (distance + cost, hops + 1, path_rank + (rank[neighbor],))
            if neighbor not in best or candidate < best[neighbor]:
                best[neighbor] = candidate
                parent[neighbor] = node
                heapq.heappush(heap, (*candidate, neighbor))
    unreachable = [node for node in matrix.node_ids if node not in best]
    if unreachable:
        raise ValueError(
            "no bidirectionally measured route to root within max_hops for: "
            f"{unreachable}"
        )
    return tree_from_parents(matrix, root_id, threshold, max_hops, parent)

@dataclass(frozen=True)
class AggregatePacket:
    """A logical packet identity shared by paired arms, never an arm-local ordinal."""
    logical_step: int
    logical_packet: int | str
    source: str
    payload_bytes: int

    def __post_init__(self) -> None:
        _exact_non_negative_int(self.logical_step, "logical_step")
        if isinstance(self.logical_packet, bool) or not isinstance(
            self.logical_packet, (int, str)
        ):
            raise ValueError("logical_packet must be an integer or non-empty string")
        if isinstance(self.logical_packet, int) and self.logical_packet < 0:
            raise ValueError("integer logical_packet must be non-negative")
        if isinstance(self.logical_packet, str) and not self.logical_packet:
            raise ValueError("string logical_packet must be non-empty")
        object.__setattr__(self, "source", _node_id(self.source))
        if type(self.payload_bytes) is not int or self.payload_bytes <= 0:
            raise ValueError("payload_bytes must be a positive integer")

    @property
    def semantic_key(self) -> tuple[int, str, str]:
        packet = json.dumps({
            "type": type(self.logical_packet).__name__, "value": self.logical_packet,
        }, sort_keys=True, separators=(",", ":"))
        return (self.logical_step, self.source, packet)

def keyed_frame_uniform(
    transport_seed: int, outcome_namespace: str, packet: AggregatePacket,
    path_hop: int, link_src: object, link_dst: object, attempt: int,
    frame_type: Literal["data", "ack"],
) -> float:
    """Return a stateless semantic draw that cannot shift with arm iteration order."""

    seed = _exact_non_negative_int(transport_seed, "transport_seed")
    hop = _exact_non_negative_int(path_hop, "path_hop")
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("attempt must be one or two")
    if frame_type not in ("data", "ack"):
        raise ValueError("frame_type must be data or ack")
    if not isinstance(outcome_namespace, str) or not outcome_namespace:
        raise ValueError("outcome_namespace must be a non-empty string")
    if not isinstance(packet, AggregatePacket):
        raise TypeError("packet must be AggregatePacket")
    document = {
        "schema": "autorole.intel-aggregate-iid-frame-key.v1",
        "transport_seed": seed,
        "outcome_namespace": outcome_namespace,
        "logical_step": packet.logical_step,
        "logical_packet": {"type": type(packet.logical_packet).__name__,
                           "value": packet.logical_packet},
        "packet_source": packet.source,
        "path_hop": hop,
        "link_src": _node_id(link_src),
        "link_dst": _node_id(link_dst),
        "attempt": attempt,
        "frame_type": frame_type,
    }
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / float(1 << 64)

@dataclass(frozen=True)
class FrameAttemptOutcome:
    attempt: int
    data_success: bool
    ack_sent: bool
    ack_success: bool
    duplicate: bool

@dataclass(frozen=True)
class HopOutcome:
    source: str
    destination: str
    delivered: bool
    acknowledged: bool
    retry_count: int
    first_delivery_latency_us: int | None
    completion_latency_us: int
    attempts: tuple[FrameAttemptOutcome, ...]

@dataclass(frozen=True)
class PacketOutcome:
    packet: AggregatePacket
    path: tuple[str, ...]
    delivered: bool
    failure_hop: int | None
    latency_us: int | None
    completion_latency_us: int
    hops: tuple[HopOutcome, ...]

@dataclass(frozen=True)
class LinkAccounting:
    logical_payload_bytes: int = 0
    payload_bytes: int = 0
    data_frame_bytes: int = 0
    ack_frame_bytes: int = 0
    tx_bytes: int = 0
    rx_bytes: int = 0
    hop_attempts: int = 0
    retries: int = 0
    data_receptions: int = 0
    duplicate_receptions: int = 0
    deduplicated_receptions: int = 0
    ack_attempts: int = 0
    ack_successes: int = 0
    hop_failures: int = 0
    unacknowledged_hops: int = 0
    requested_packets: int = 0
    delivered_packets: int = 0
    failed_packets: int = 0
    delivery_latency_us: int = 0

@dataclass(frozen=True)
class NodeLinkAccounting:
    node_id: str
    work: LinkAccounting

@dataclass(frozen=True)
class AggregateSimulationResult:
    outcomes: tuple[PacketOutcome, ...]
    totals: LinkAccounting
    per_node: tuple[NodeLinkAccounting, ...]
    maximum_per_node: LinkAccounting
    mean_delivery_latency_us: float | None
    maximum_delivery_latency_us: int | None
    link_semantics: str = AGGREGATE_IID_SENSITIVITY
    native_trace: bool = False
    accounting_semantics: str = (
        "full_intended_frame_rx_work_including_erased_frames;"
        "duplicate_data_is_charged_then_deduplicated"
    )
    def work_for(self, node: object) -> LinkAccounting:
        node_id = _node_id(node)
        for row in self.per_node:
            if row.node_id == node_id:
                return row.work
        raise KeyError(f"node is outside simulation accounting: {node_id}")

def _validate_transport_config(
    max_retries: int, frame_overhead_bytes: int, ack_bytes: int,
    bitrate_bps: int, propagation_delay_us: int, ack_turnaround_us: int,
    retry_backoff_us: int,
) -> None:
    if type(max_retries) is not int or max_retries not in (0, 1):
        raise ValueError("max_retries must be zero or one")
    for name, value in (
        ("frame_overhead_bytes", frame_overhead_bytes),
        ("propagation_delay_us", propagation_delay_us),
        ("ack_turnaround_us", ack_turnaround_us),
        ("retry_backoff_us", retry_backoff_us),
    ):
        _exact_non_negative_int(value, name)
    if type(ack_bytes) is not int or ack_bytes <= 0:
        raise ValueError("ack_bytes must be a positive integer")
    if type(bitrate_bps) is not int or bitrate_bps <= 0:
        raise ValueError("bitrate_bps must be a positive integer")


def _airtime_us(frame_bytes: int, bitrate_bps: int) -> int:
    return math.ceil(frame_bytes * 8_000_000 / bitrate_bps)

def _freeze_accounting(row: dict[str, int]) -> LinkAccounting:
    return LinkAccounting(**{field: int(row[field]) for field in _ACCOUNTING_FIELDS})

def simulate_directed_aggregate(
    tree: DirectedDataTree,
    packets: Iterable[AggregatePacket],
    *,
    transport_seed: int,
    max_retries: int,
    frame_overhead_bytes: int,
    ack_bytes: int,
    bitrate_bps: int = 250_000,
    propagation_delay_us: int = 1,
    ack_turnaround_us: int = 192,
    retry_backoff_us: int = 320,
    outcome_namespace: str = "intel_aggregate_link",
) -> AggregateSimulationResult:
    """Route logical packets with aggregate-IID data and reverse-ACK outcomes."""
    if not isinstance(tree, DirectedDataTree):
        raise TypeError("tree must be DirectedDataTree")
    _exact_non_negative_int(transport_seed, "transport_seed")
    _validate_transport_config(
        max_retries, frame_overhead_bytes, ack_bytes, bitrate_bps,
        propagation_delay_us, ack_turnaround_us, retry_backoff_us,
    )
    if not isinstance(outcome_namespace, str) or not outcome_namespace:
        raise ValueError("outcome_namespace must be a non-empty string")
    packet_rows = tuple(packets)
    if any(not isinstance(packet, AggregatePacket) for packet in packet_rows):
        raise TypeError("packets must contain only AggregatePacket values")
    if any(packet.source not in tree.matrix.node_ids for packet in packet_rows):
        raise ValueError("every packet source must be in the directed data tree")
    keys = [packet.semantic_key for packet in packet_rows]
    if len(keys) != len(set(keys)):
        raise ValueError("packets contain a duplicate semantic identity")
    packet_rows = tuple(sorted(packet_rows, key=lambda packet: packet.semantic_key))
    work = {
        node: {field: 0 for field in _ACCOUNTING_FIELDS}
        for node in tree.matrix.node_ids
    }
    received: set[tuple[tuple[int, str, str], int, str]] = set()
    packet_outcomes: list[PacketOutcome] = []
    delivered_latencies: list[int] = []
    for packet in packet_rows:
        path = tree.path_for(packet.source).nodes
        origin_work = work[packet.source]
        origin_work["requested_packets"] += 1
        origin_work["logical_payload_bytes"] += packet.payload_bytes
        elapsed, failure_hop = 0, None
        packet_latency: int | None = 0 if len(path) == 1 else None
        hop_outcomes: list[HopOutcome] = []
        for hop_index, (source, destination) in enumerate(zip(path, path[1:])):
            data_probability = tree.matrix.probability(source, destination)
            ack_probability = tree.matrix.probability(destination, source)
            if data_probability is None or ack_probability is None:
                raise ValueError("tree contains an unmeasured directed hop")
            frame_bytes = packet.payload_bytes + frame_overhead_bytes
            data_airtime = _airtime_us(frame_bytes, bitrate_bps)
            ack_airtime = _airtime_us(ack_bytes, bitrate_bps)
            hop_elapsed, first_delivery = 0, None
            delivered, acknowledged = False, False
            attempts: list[FrameAttemptOutcome] = []
            for attempt in range(1, max_retries + 2):
                if attempt == 2:
                    work[source]["retries"] += 1
                    hop_elapsed += retry_backoff_us
                work[source]["payload_bytes"] += packet.payload_bytes
                work[source]["data_frame_bytes"] += frame_bytes
                work[source]["tx_bytes"] += frame_bytes
                work[source]["hop_attempts"] += 1
                work[destination]["rx_bytes"] += frame_bytes
                hop_elapsed += data_airtime + propagation_delay_us
                data_success = keyed_frame_uniform(
                    transport_seed, outcome_namespace, packet, hop_index,
                    source, destination, attempt, "data",
                ) < data_probability
                duplicate = False
                ack_success = False
                if data_success:
                    reception_key = (packet.semantic_key, hop_index, destination)
                    duplicate = reception_key in received
                    if duplicate:
                        work[destination]["duplicate_receptions"] += 1
                        work[destination]["deduplicated_receptions"] += 1
                    else:
                        received.add(reception_key)
                        delivered = True
                        first_delivery = hop_elapsed
                    work[destination]["data_receptions"] += 1
                    work[destination]["ack_frame_bytes"] += ack_bytes
                    work[destination]["tx_bytes"] += ack_bytes
                    work[destination]["ack_attempts"] += 1
                    work[source]["rx_bytes"] += ack_bytes
                    hop_elapsed += ack_turnaround_us + ack_airtime + propagation_delay_us
                    ack_success = keyed_frame_uniform(
                        transport_seed, outcome_namespace, packet, hop_index,
                        destination, source, attempt, "ack",
                    ) < ack_probability
                    if ack_success:
                        work[destination]["ack_successes"] += 1
                        acknowledged = True
                attempts.append(FrameAttemptOutcome(
                    attempt, data_success, data_success, ack_success, duplicate,
                ))
                if acknowledged:
                    break
            if not delivered:
                work[source]["hop_failures"] += 1
                failure_hop = hop_index
            elif not acknowledged:
                work[source]["unacknowledged_hops"] += 1
            hop_outcomes.append(HopOutcome(
                source, destination, delivered, acknowledged, len(attempts) - 1,
                first_delivery, hop_elapsed, tuple(attempts),
            ))
            if not delivered:
                elapsed += hop_elapsed
                break
            if hop_index == len(path) - 2:
                if first_delivery is None:
                    raise ValueError("delivered hop lacks a delivery timestamp")
                packet_latency = elapsed + first_delivery
            elapsed += hop_elapsed
        delivered_packet = failure_hop is None
        if delivered_packet:
            if packet_latency is None:
                raise ValueError("delivered packet lacks a delivery timestamp")
            origin_work["delivered_packets"] += 1
            origin_work["delivery_latency_us"] += packet_latency
            delivered_latencies.append(packet_latency)
        else:
            origin_work["failed_packets"] += 1
        packet_outcomes.append(PacketOutcome(
            packet, path, delivered_packet, failure_hop,
            packet_latency if delivered_packet else None, elapsed, tuple(hop_outcomes),
        ))
    per_node = tuple(
        NodeLinkAccounting(node, _freeze_accounting(work[node]))
        for node in tree.matrix.node_ids
    )
    total_values = {
        field: sum(getattr(row.work, field) for row in per_node)
        for field in _ACCOUNTING_FIELDS
    }
    maxima = {
        field: max((getattr(row.work, field) for row in per_node), default=0)
        for field in _ACCOUNTING_FIELDS
    }
    totals = _freeze_accounting(total_values)
    maximum_per_node = _freeze_accounting(maxima)
    mean_latency = (
        sum(delivered_latencies) / len(delivered_latencies)
        if delivered_latencies else None
    )
    return AggregateSimulationResult(
        tuple(packet_outcomes), totals, per_node, maximum_per_node, mean_latency,
        max(delivered_latencies) if delivered_latencies else None,
    )
