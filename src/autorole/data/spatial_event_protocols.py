"""Causal finite-hop protocols for the bounded Freiburg event pilot."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Literal, Mapping

import numpy as np

from autorole.data.spatial_event_network import (
    GeometryTree,
    KeyedFrameTransport,
    MomentSummary,
    NetworkWork,
    TopKSummary,
    merge_moments,
    merge_topk,
    quantized_coordinates,
)
from autorole.sim.event_network_types import BurstLossConfig, RadioProfile


ProtocolName = Literal[
    "fixed_sentinel_tracker",
    "routed_individual_topk",
    "routed_individual_tracker",
    "exact_tree_topk",
    "spatial_moment_tree",
    "wrong_coordinate_moment_tree",
]


@dataclass(frozen=True)
class ProtocolResult:
    arm: str
    requested_actions: tuple[tuple[int, ...], ...]
    realized_actions: tuple[tuple[int, ...], ...]
    work: dict[str, object]
    rich_sensing_requests: int
    rich_sensing_realized: int
    assignment_failures: int
    integer_adds: int
    integer_multiplies: int
    integer_compares: int
    uplink_latencies_us: tuple[int, ...]
    assignment_latencies_us: tuple[int, ...]
    action_sha256: str
    uplink_work: dict[str, object]
    assignment_work: dict[str, object]


def one_byte_scores(observations: np.ndarray, availability: np.ndarray) -> np.ndarray:
    values = np.asarray(observations, dtype=np.float64)
    mask = np.asarray(availability, dtype=bool)
    if values.shape != mask.shape or values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("finite score observations and a matching availability mask are required")
    codes = np.rint(np.clip(np.abs(values), 0.0, 10.0) * (254.0 / 10.0)).astype(np.uint8)
    return np.where(mask, codes, np.uint8(255))


def _fill_topk(entries: Mapping[int, int], k: int, fallback: tuple[int, ...]) -> tuple[int, ...]:
    ranked = [node for node, _ in sorted(entries.items(), key=lambda row: (-row[1], row[0]))]
    chosen = []
    for node in ranked + list(fallback):
        if node not in chosen:
            chosen.append(node)
        if len(chosen) == k:
            break
    if len(chosen) != k:
        raise RuntimeError("reporter selection could not fill its fixed budget")
    return tuple(chosen)


class _Tracker:
    def __init__(
        self, coords: np.ndarray, k: int, fallback: tuple[int, ...], cadence: int,
    ) -> None:
        self.coords = np.asarray(coords, dtype=np.float64)
        self.k, self.fallback, self.cadence = k, fallback, cadence
        self.previous: np.ndarray | None = None
        self.velocity = np.zeros(2, dtype=np.float64)

    def select_from_scores(self, scores: Mapping[int, int], trigger: int) -> tuple[int, ...]:
        weighted = {node: max(score - trigger, 0) for node, score in scores.items()}
        weighted = {node: value for node, value in weighted.items() if value > 0}
        if not weighted:
            return self.fallback
        nodes = np.asarray(sorted(weighted), dtype=np.int64)
        weights = np.asarray([weighted[int(node)] for node in nodes], dtype=np.float64)
        center = np.average(self.coords[nodes], axis=0, weights=weights)
        return self._select_center(center)

    def select_from_moment(self, summary: MomentSummary, qcoords: np.ndarray) -> tuple[int, ...]:
        if not summary.has_evidence:
            return self.fallback
        center_q = np.asarray(
            (summary.weighted_x / summary.weight, summary.weighted_y / summary.weight),
            dtype=np.float64,
        )
        low, span = np.min(self.coords, axis=0), np.ptp(self.coords, axis=0)
        # qcoords is an explicit binding: a wrong-coordinate arm decodes and ranks in
        # its own permuted coordinate system without changing transport availability.
        expected = quantized_coordinates(self.coords)
        if not np.array_equal(qcoords, expected):
            raise ValueError("moment decoder coordinates do not match its ranking coordinates")
        return self._select_center(low + span * center_q / 255.0)

    def _select_center(self, center: np.ndarray) -> tuple[int, ...]:
        if self.previous is not None:
            self.velocity = (center - self.previous) / self.cadence
        prediction = center + self.velocity * (self.cadence + 1.0) / 2.0
        self.previous = center
        ranking = np.argsort(
            np.linalg.norm(self.coords - prediction, axis=1), kind="stable"
        )[: self.k]
        return tuple(int(node) for node in ranking)


def _send_path(
    transport: KeyedFrameTransport, tree: GeometryTree, *, step: int,
    logical_packet: int, path: tuple[int, ...], payload: bytes,
) -> tuple[bool, int]:
    elapsed = 0
    edges = tuple(zip(path[:-1], path[1:], strict=True))
    for hop, (left, right) in enumerate(edges):
        outcome = transport.send(
            step=step, logical_packet=logical_packet, origin=path[0], final_dst=path[-1],
            path_hop=hop, src=left, dst=right, payload=payload, origin_frame=hop == 0,
        )
        if not outcome.delivered:
            elapsed += outcome.completion_latency_us
            return False, elapsed
        elapsed += (
            int(outcome.delivery_latency_us)
            if hop == len(edges) - 1
            else outcome.completion_latency_us
        )
    return True, elapsed


def _individual_uplink(
    codes: np.ndarray, tree: GeometryTree, transport: KeyedFrameTransport,
    *, step: int, trigger: int, eligible: frozenset[int] | None,
) -> tuple[dict[int, int], int]:
    received: dict[int, int] = {}
    maximum_latency = 0
    for node, value in enumerate(codes):
        code = int(value)
        if code == 255 or code <= trigger or (eligible is not None and node not in eligible):
            continue
        if node == tree.root:
            received[node] = code
            continue
        path = tree.path_to_root[node]
        delivered, latency = _send_path(
            transport, tree, step=step, logical_packet=10_000 + node,
            path=path, payload=bytes((code,)),
        )
        maximum_latency = max(maximum_latency, latency)
        if delivered:
            received[node] = code
    root_code = int(codes[tree.root])
    if root_code != 255 and root_code > trigger and (
        eligible is None or tree.root in eligible
    ):
        received[tree.root] = root_code
    return received, maximum_latency


def _tree_topk_uplink(
    codes: np.ndarray, tree: GeometryTree, transport: KeyedFrameTransport,
    *, step: int, trigger: int, k: int,
) -> tuple[TopKSummary, int, int]:
    delivered_children: dict[int, list[TopKSummary]] = {node: [] for node in range(tree.node_count)}
    maximum_latency, compares = 0, 0
    root_summary = TopKSummary(())
    for depth in range(tree.maximum_depth, -1, -1):
        for node in (n for n, value in enumerate(tree.depth) if value == depth):
            code = None if int(codes[node]) == 255 else int(codes[node])
            child_rows = delivered_children[node]
            candidates = int(code is not None and code > trigger) + sum(
                len(row.entries) for row in child_rows
            )
            compares += max(candidates - 1, 0)
            summary = merge_topk(node, code, child_rows, trigger_code=trigger, k=k)
            if node == tree.root:
                root_summary = summary
            elif summary.entries:
                outcome = transport.send(
                    step=step, logical_packet=20_000 + node, origin=node,
                    final_dst=tree.parent[node], path_hop=0, src=node,
                    dst=tree.parent[node], payload=summary.encode(), origin_frame=True,
                )
                maximum_latency = max(
                    maximum_latency,
                    int(outcome.delivery_latency_us)
                    if outcome.delivered else outcome.completion_latency_us,
                )
                if outcome.delivered:
                    delivered_children[tree.parent[node]].append(summary)
    return root_summary, tree.maximum_depth * maximum_latency, compares


def _tree_moment_uplink(
    codes: np.ndarray, tree: GeometryTree, coords: np.ndarray,
    transport: KeyedFrameTransport, *, step: int, trigger: int,
) -> tuple[MomentSummary, int, int, int]:
    qcoords = quantized_coordinates(coords)
    delivered_children: dict[int, list[MomentSummary]] = {node: [] for node in range(tree.node_count)}
    maximum_latency, additions, multiplies = 0, 0, 0
    root_summary = MomentSummary(0, 0, 0, 0)
    for depth in range(tree.maximum_depth, -1, -1):
        for node in (n for n, value in enumerate(tree.depth) if value == depth):
            code = None if int(codes[node]) == 255 else int(codes[node])
            child_rows = delivered_children[node]
            additions += 4 * len(child_rows)
            multiplies += 2 * int(code is not None and code > trigger)
            summary = merge_moments(
                code, tuple(int(v) for v in qcoords[node]), child_rows, trigger_code=trigger
            )
            if node == tree.root:
                root_summary = summary
            elif summary.has_evidence:
                outcome = transport.send(
                    step=step, logical_packet=20_000 + node, origin=node,
                    final_dst=tree.parent[node], path_hop=0, src=node,
                    dst=tree.parent[node], payload=summary.encode(), origin_frame=True,
                )
                maximum_latency = max(
                    maximum_latency,
                    int(outcome.delivery_latency_us)
                    if outcome.delivered else outcome.completion_latency_us,
                )
                if outcome.delivered:
                    delivered_children[tree.parent[node]].append(summary)
    return root_summary, tree.maximum_depth * maximum_latency, additions, multiplies


def _deliver_assignments(
    selected: tuple[int, ...], tree: GeometryTree, transport: KeyedFrameTransport,
    *, step: int,
) -> tuple[tuple[int, ...], int]:
    realized, maximum_latency = [], 0
    for node in selected:
        if node == tree.root:
            realized.append(node)
            continue
        delivered, latency = _send_path(
            transport, tree, step=step, logical_packet=40_000 + node,
            path=tuple(reversed(tree.path_to_root[node])), payload=b"\x01",
        )
        maximum_latency = max(maximum_latency, latency)
        if delivered:
            realized.append(node)
    return tuple(realized), maximum_latency


def _radio(config: Mapping[str, object]) -> RadioProfile:
    return RadioProfile(
        bitrate_bps=int(config["bitrate_bps"]),
        frame_overhead_bytes=int(config["data_frame_overhead_bytes"]),
        ack_bytes=int(config["ack_bytes"]),
        propagation_delay_us=int(config["propagation_delay_us"]),
        ack_turnaround_us=int(config["ack_turnaround_us"]),
        retry_backoff_us=int(config["retry_backoff_us"]),
        max_retries=int(config["max_retries"]),
    )


def run_protocol(
    arm: ProtocolName, codes: np.ndarray, tree: GeometryTree, coords: np.ndarray,
    *, k: int, static: tuple[int, ...], sentinels: tuple[int, ...], trigger_code: int,
    transport_config: Mapping[str, object], loss_config: Mapping[str, object], seed: int,
    wrong_coordinate_permutation: np.ndarray | None = None,
    cadence: int = 1,
) -> ProtocolResult:
    if (
        codes.shape[1] != tree.node_count or len(static) != k or len(codes) < 2
        or type(cadence) is not int or cadence < 1
    ):
        raise ValueError("protocol inputs differ from the frozen node/time/budget shape")
    loss = BurstLossConfig(**{name: loss_config[name] for name in (
        "good_drop_probability", "bad_drop_probability", "good_to_bad_probability",
        "bad_to_good_probability", "initial_bad",
    )})
    uplink_transport = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    assignment_transport = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    ranking_coords = np.asarray(coords, dtype=np.float64)
    if arm == "wrong_coordinate_moment_tree":
        if wrong_coordinate_permutation is None:
            raise ValueError("wrong-coordinate arm requires its frozen permutation")
        ranking_coords = ranking_coords[np.asarray(wrong_coordinate_permutation, dtype=np.int64)]
    tracker = _Tracker(ranking_coords, k, static, cadence)
    requested, realized, up_latencies, down_latencies = [], [], [], []
    adds = multiplies = compares = 0
    sentinel_set = frozenset(sentinels)
    held_requested, held_realized = static, static
    for step in range(len(codes) - 1):
        if step % cadence:
            requested.append(held_requested), realized.append(held_realized)
            up_latencies.append(0), down_latencies.append(0)
            continue
        row = codes[step]
        if arm in ("fixed_sentinel_tracker", "routed_individual_topk", "routed_individual_tracker"):
            scores, up_latency = _individual_uplink(
                row, tree, uplink_transport, step=step, trigger=trigger_code,
                eligible=sentinel_set if arm == "fixed_sentinel_tracker" else None,
            )
            if arm == "routed_individual_topk":
                selected = _fill_topk(scores, k, static)
                compares += max(len(scores) - 1, 0)
            else:
                selected = tracker.select_from_scores(scores, trigger_code)
                compares += len(scores) + tree.node_count
        elif arm == "exact_tree_topk":
            summary, up_latency, local_compares = _tree_topk_uplink(
                row, tree, uplink_transport, step=step, trigger=trigger_code, k=k
            )
            selected = _fill_topk(dict(summary.entries), k, static)
            compares += local_compares
        else:
            summary, up_latency, local_adds, local_multiplies = _tree_moment_uplink(
                row, tree, ranking_coords, uplink_transport, step=step, trigger=trigger_code
            )
            selected = tracker.select_from_moment(summary, quantized_coordinates(ranking_coords))
            adds += local_adds
            multiplies += local_multiplies
            compares += tree.node_count
        delivered, down_latency = _deliver_assignments(
            selected, tree, assignment_transport, step=step
        )
        if up_latency + down_latency > int(transport_config["deadline_us"]):
            raise RuntimeError("analytic finite-hop protocol exceeded its frozen step deadline")
        held_requested, held_realized = selected, delivered
        requested.append(selected), realized.append(delivered)
        up_latencies.append(up_latency), down_latencies.append(down_latency)
    action_bytes = json_action_bytes(requested, realized)
    total_requested = (len(codes) - 1) * k
    total_realized = sum(len(row) for row in realized)
    combined = NetworkWork(tree.node_count)
    combined.add(uplink_transport.work)
    combined.add(assignment_transport.work)
    return ProtocolResult(
        arm=arm, requested_actions=tuple(requested), realized_actions=tuple(realized),
        work=combined.summary(), rich_sensing_requests=total_requested,
        rich_sensing_realized=total_realized,
        assignment_failures=total_requested - total_realized,
        integer_adds=adds, integer_multiplies=multiplies, integer_compares=compares,
        uplink_latencies_us=tuple(up_latencies), assignment_latencies_us=tuple(down_latencies),
        action_sha256=hashlib.sha256(action_bytes).hexdigest(),
        uplink_work=uplink_transport.work.summary(),
        assignment_work=assignment_transport.work.summary(),
    )


def json_action_bytes(
    requested: list[tuple[int, ...]], realized: list[tuple[int, ...]]
) -> bytes:
    document = {"requested": requested, "realized": realized}
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


__all__ = ["ProtocolName", "ProtocolResult", "one_byte_scores", "run_protocol"]
