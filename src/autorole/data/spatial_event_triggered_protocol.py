"""Local event-triggered updates and persistent sink state for the spatial pilot."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import numpy as np

from autorole.data.spatial_event_network import GeometryTree, KeyedFrameTransport, NetworkWork
from autorole.data.spatial_event_protocols import (
    _deliver_assignments,
    _radio,
    _send_path,
    json_action_bytes,
)
from autorole.sim.event_network_types import BurstLossConfig


@dataclass(frozen=True)
class TriggeredProtocolResult:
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
    local_trigger_events: int
    local_update_deliveries: int
    decision_updates: int
    maximum_cache_entries: int
    shared_trigger_trace_sha256: str
    persistent_sink_state: bool


@dataclass(frozen=True)
class TriggeredProtocolPair:
    persistent: TriggeredProtocolResult
    reset_state: TriggeredProtocolResult

    def __post_init__(self) -> None:
        if (
            self.persistent.shared_trigger_trace_sha256
            != self.reset_state.shared_trigger_trace_sha256
            or self.persistent.uplink_work != self.reset_state.uplink_work
            or self.persistent.local_trigger_events != self.reset_state.local_trigger_events
            or self.persistent.local_update_deliveries != self.reset_state.local_update_deliveries
        ):
            raise ValueError("persistent/reset arms do not share an exact triggered uplink")


class _CausalTracker:
    def __init__(self, coords: np.ndarray, k: int, fallback: tuple[int, ...]) -> None:
        self.coords, self.k, self.fallback = np.asarray(coords), k, fallback
        self.previous_center: np.ndarray | None = None
        self.previous_step: int | None = None

    def select(self, scores: Mapping[int, int], *, trigger: int, step: int) -> tuple[int, ...]:
        weighted = {node: max(score - trigger, 0) for node, score in scores.items()}
        weighted = {node: value for node, value in weighted.items() if value > 0}
        if not weighted:
            return self.fallback
        nodes = np.asarray(sorted(weighted), dtype=np.int64)
        weights = np.asarray([weighted[int(node)] for node in nodes], dtype=np.float64)
        center = np.average(self.coords[nodes], axis=0, weights=weights)
        velocity = np.zeros(2, dtype=np.float64)
        if self.previous_center is not None and self.previous_step is not None:
            velocity = (center - self.previous_center) / max(step - self.previous_step, 1)
        self.previous_center, self.previous_step = center, step
        prediction = center + velocity
        ranking = np.argsort(
            np.linalg.norm(self.coords - prediction, axis=1), kind="stable"
        )[: self.k]
        return tuple(int(node) for node in ranking)


def _loss(config: Mapping[str, object]) -> BurstLossConfig:
    return BurstLossConfig(**{name: config[name] for name in (
        "good_drop_probability", "bad_drop_probability", "good_to_bad_probability",
        "bad_to_good_probability", "initial_bad",
    )})


def _triggered_nodes(
    row: np.ndarray, previous: np.ndarray, last_sent: np.ndarray,
    last_sent_step: np.ndarray, *, step: int, trigger: int,
    delta_code: int, maximum_silence: int,
) -> tuple[tuple[int, ...], int]:
    selected = []
    comparisons = 0
    for node, raw in enumerate(row):
        code = int(raw)
        comparisons += 2
        if code == 255 or code <= trigger:
            continue
        prior = int(previous[node])
        last = int(last_sent[node])
        crossed = prior == 255 or prior <= trigger
        changed = last == 255 or abs(code - last) >= delta_code
        stale = step - int(last_sent_step[node]) >= maximum_silence
        comparisons += 3
        if crossed or changed or stale:
            selected.append(node)
    return tuple(selected), comparisons


def _send_updates(
    row: np.ndarray, nodes: tuple[int, ...], tree: GeometryTree,
    transport: KeyedFrameTransport, *, step: int,
) -> tuple[dict[int, int], int, list[tuple[int, int, bool]]]:
    received: dict[int, int] = {}
    maximum_latency = 0
    trace = []
    for node in nodes:
        code = int(row[node])
        if node == tree.root:
            delivered, latency = True, 0
        else:
            delivered, latency = _send_path(
                transport, tree, step=step, logical_packet=60_000 + node,
                path=tree.path_to_root[node], payload=bytes((code,)),
            )
        if delivered:
            received[node] = code
        maximum_latency = max(maximum_latency, latency)
        trace.append((node, code, delivered))
    return received, maximum_latency, trace


def _trace_sha(rows: list[tuple[int, tuple[tuple[int, int, bool], ...]]]) -> str:
    raw = json.dumps(rows, separators=(",", ":"), sort_keys=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _result(
    arm: str, requested: list[tuple[int, ...]], realized: list[tuple[int, ...]],
    uplink: KeyedFrameTransport, assignment: KeyedFrameTransport,
    up_latencies: list[int], down_latencies: list[int], *, nodes: int, k: int,
    local_trigger_events: int, local_update_deliveries: int, decision_updates: int,
    maximum_cache_entries: int, trace_sha: str, persistent: bool, compares: int,
) -> TriggeredProtocolResult:
    combined = NetworkWork(nodes)
    combined.add(uplink.work)
    combined.add(assignment.work)
    total_requested = len(requested) * k
    total_realized = sum(len(row) for row in realized)
    return TriggeredProtocolResult(
        arm=arm, requested_actions=tuple(requested), realized_actions=tuple(realized),
        work=combined.summary(), rich_sensing_requests=total_requested,
        rich_sensing_realized=total_realized,
        assignment_failures=total_requested - total_realized,
        integer_adds=0, integer_multiplies=0, integer_compares=compares,
        uplink_latencies_us=tuple(up_latencies),
        assignment_latencies_us=tuple(down_latencies),
        action_sha256=hashlib.sha256(json_action_bytes(requested, realized)).hexdigest(),
        uplink_work=uplink.work.summary(), assignment_work=assignment.work.summary(),
        local_trigger_events=local_trigger_events,
        local_update_deliveries=local_update_deliveries,
        decision_updates=decision_updates, maximum_cache_entries=maximum_cache_entries,
        shared_trigger_trace_sha256=trace_sha, persistent_sink_state=persistent,
    )


def run_event_triggered_pair(
    codes: np.ndarray, tree: GeometryTree, coords: np.ndarray,
    *, k: int, static: tuple[int, ...], trigger_code: int, delta_code: int,
    maximum_silence_steps: int, cache_ttl_steps: int,
    transport_config: Mapping[str, object], loss_config: Mapping[str, object], seed: int,
) -> TriggeredProtocolPair:
    raw_values = np.asarray(codes)
    if raw_values.dtype != np.uint8:
        raise ValueError("event-triggered score codes must be an explicit uint8 matrix")
    values = raw_values
    positions = np.asarray(coords, dtype=np.float64)
    if (
        values.ndim != 2 or values.shape[1] != tree.node_count or len(values) < 2
        or positions.shape != (tree.node_count, 2) or not np.all(np.isfinite(positions))
        or len(static) != k or len(set(static)) != k
        or any(not 0 <= node < tree.node_count for node in static)
        or not 0 <= trigger_code < 254 or not 1 <= delta_code <= 254
        or not 1 <= maximum_silence_steps <= 64 or not 1 <= cache_ttl_steps <= 64
    ):
        raise ValueError("event-triggered protocol inputs differ from the bounded contract")
    loss = _loss(loss_config)
    uplink = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    assignments = tuple(KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    ) for _ in range(2))
    trackers = [_CausalTracker(positions, k, static), _CausalTracker(positions, k, static)]
    requested = [[static], [static]]
    realized = [[static], [static]]
    up_latencies = [[0], [0]]
    down_latencies = [[0], [0]]
    previous = np.full(tree.node_count, 255, dtype=np.int16)
    last_sent = np.full(tree.node_count, 255, dtype=np.int16)
    last_sent_step = np.full(tree.node_count, -maximum_silence_steps, dtype=np.int64)
    cache: dict[int, tuple[int, int]] = {}
    trace_rows: list[tuple[int, tuple[tuple[int, int, bool], ...]]] = []
    local_trigger_events = local_update_deliveries = decision_updates = maximum_cache = 0
    maximum_current_entries = 0
    compares = [0, 0]
    for step in range(len(values) - 1):
        row = values[step]
        fired, local_compares = _triggered_nodes(
            row, previous, last_sent, last_sent_step, step=step, trigger=trigger_code,
            delta_code=delta_code, maximum_silence=maximum_silence_steps,
        )
        received, up_latency, trace = _send_updates(
            row, fired, tree, uplink, step=step,
        )
        trace_rows.append((step, tuple(trace)))
        for node in fired:
            last_sent[node], last_sent_step[node] = int(row[node]), step
        previous = row.astype(np.int16, copy=True)
        compares[0] += local_compares
        compares[1] += local_compares
        local_trigger_events += len(fired)
        local_update_deliveries += len(received)
        maximum_current_entries = max(maximum_current_entries, len(received))
        if up_latency > int(transport_config["deadline_us"]):
            raise RuntimeError("event-triggered uplink exceeded its step deadline")
        if received:
            decision_updates += 1
            cache = {
                node: value for node, value in cache.items()
                if step - value[1] < cache_ttl_steps
            }
            cache.update({node: (code, step) for node, code in received.items()})
            maximum_cache = max(maximum_cache, len(cache))
            score_rows = ({node: code for node, (code, _) in cache.items()}, received)
            for index, scores in enumerate(score_rows):
                if index == 1:
                    trackers[index] = _CausalTracker(positions, k, static)
                selected = trackers[index].select(scores, trigger=trigger_code, step=step)
                delivered, down_latency = _deliver_assignments(
                    selected, tree, assignments[index], step=step,
                )
                if up_latency + down_latency > int(transport_config["deadline_us"]):
                    raise RuntimeError("event-triggered protocol exceeded its step deadline")
                requested[index].append(selected), realized[index].append(delivered)
                up_latencies[index].append(up_latency), down_latencies[index].append(down_latency)
                compares[index] += len(scores) + tree.node_count
        else:
            for index in range(2):
                requested[index].append(requested[index][-1])
                realized[index].append(realized[index][-1])
                up_latencies[index].append(up_latency), down_latencies[index].append(0)
    trace_sha = _trace_sha(trace_rows)
    rows = tuple(_result(
        "event_triggered_persistent" if index == 0 else "event_triggered_reset_state",
        requested[index][1:], realized[index][1:], uplink, assignments[index],
        up_latencies[index][1:], down_latencies[index][1:], nodes=tree.node_count, k=k,
        local_trigger_events=local_trigger_events,
        local_update_deliveries=local_update_deliveries,
        decision_updates=decision_updates,
        maximum_cache_entries=maximum_cache if index == 0 else maximum_current_entries,
        trace_sha=trace_sha, persistent=index == 0, compares=compares[index],
    ) for index in range(2))
    return TriggeredProtocolPair(rows[0], rows[1])


__all__ = ["TriggeredProtocolPair", "TriggeredProtocolResult", "run_event_triggered_pair"]
