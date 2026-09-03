"""Causal censored-score belief for the Freiburg event-triggered development route."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping

import numpy as np

from autorole.data.spatial_event_network import GeometryTree, KeyedFrameTransport, NetworkWork
from autorole.data.spatial_event_protocols import _radio, _send_path, json_action_bytes
from autorole.data.spatial_event_triggered_protocol import _loss, _triggered_nodes


MODEL_KINDS = ("deterministic_expiry", "fit_conditional_mean")


def _sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _model_document(
    *, kind: str, trigger_code: int, delta_code: int, maximum_silence_steps: int,
    conditional_means: tuple[tuple[int, ...], ...] | None,
    support_counts: tuple[tuple[int, ...], ...] | None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "schema": "autorole.censored-score-belief.v1",
        "kind": kind,
        "trigger_code": trigger_code,
        "delta_code": delta_code,
        "maximum_silence_steps": maximum_silence_steps,
    }
    if kind == "fit_conditional_mean":
        document["conditional_means"] = conditional_means
        document["support_counts"] = support_counts
    return document


@dataclass(frozen=True)
class CensoredBeliefModel:
    kind: str
    trigger_code: int
    delta_code: int
    maximum_silence_steps: int
    conditional_means: tuple[tuple[int, ...], ...] | None
    support_counts: tuple[tuple[int, ...], ...] | None
    model_sha256: str

    def __post_init__(self) -> None:
        if (
            self.kind not in MODEL_KINDS
            or not 0 <= self.trigger_code < 254
            or not 1 <= self.delta_code <= 254
            or not 1 <= self.maximum_silence_steps <= 64
            or len(self.model_sha256) != 64
        ):
            raise ValueError("censored belief model differs from its bounded schema")
        expected_shape = (256, self.maximum_silence_steps + 1)
        for table in (self.conditional_means, self.support_counts):
            if table is not None and (
                len(table) != expected_shape[0]
                or any(len(row) != expected_shape[1] for row in table)
            ):
                raise ValueError("censored belief table shape changed")
        if self.kind == "fit_conditional_mean" and (
            self.conditional_means is None or self.support_counts is None
        ):
            raise ValueError("conditional belief lacks its fit-only table")
        if self.kind == "deterministic_expiry" and (
            self.conditional_means is not None or self.support_counts is not None
        ):
            raise ValueError("deterministic expiry must not carry a fit table")
        if self.conditional_means is not None and any(
            not isinstance(value, int) or not 0 <= value <= 254
            for row in self.conditional_means for value in row
        ):
            raise ValueError("conditional belief means leave the uint8 score domain")
        if self.support_counts is not None and any(
            not isinstance(value, int) or value < 0
            for row in self.support_counts for value in row
        ):
            raise ValueError("conditional belief support counts must be nonnegative integers")
        document = _model_document(
            kind=self.kind,
            trigger_code=self.trigger_code,
            delta_code=self.delta_code,
            maximum_silence_steps=self.maximum_silence_steps,
            conditional_means=self.conditional_means,
            support_counts=self.support_counts,
        )
        if self.model_sha256 != _sha(document):
            raise ValueError("censored belief model hash does not bind its contents")

    def estimate_silence(self, last_sent_code: int, age_steps: int) -> int:
        if not 0 <= last_sent_code <= 255 or age_steps < 0:
            raise ValueError("censored belief state is outside its wire range")
        age = min(int(age_steps), self.maximum_silence_steps)
        if self.kind == "fit_conditional_mean":
            assert self.conditional_means is not None
            return int(self.conditional_means[last_sent_code][age])
        if last_sent_code == 255 or age >= self.maximum_silence_steps:
            return 0
        return int(last_sent_code)

    def summary(self) -> dict[str, object]:
        supports = self.support_counts
        return {
            "kind": self.kind,
            "trigger_code": self.trigger_code,
            "delta_code": self.delta_code,
            "maximum_silence_steps": self.maximum_silence_steps,
            "fit_cells_with_support": (
                0 if supports is None else sum(value > 0 for row in supports for value in row)
            ),
            "fit_silent_observations": (
                0 if supports is None else sum(value for row in supports for value in row)
            ),
            "model_sha256": self.model_sha256,
        }


def _fallback_code(last_sent: int, age: int, maximum_silence: int) -> int:
    return 0 if last_sent == 255 or age >= maximum_silence else int(last_sent)


def make_expiry_model(
    *, trigger_code: int, delta_code: int, maximum_silence_steps: int
) -> CensoredBeliefModel:
    document = _model_document(
        kind="deterministic_expiry", trigger_code=trigger_code, delta_code=delta_code,
        maximum_silence_steps=maximum_silence_steps,
        conditional_means=None, support_counts=None,
    )
    return CensoredBeliefModel(
        kind="deterministic_expiry",
        trigger_code=trigger_code,
        delta_code=delta_code,
        maximum_silence_steps=maximum_silence_steps,
        conditional_means=None,
        support_counts=None,
        model_sha256=_sha(document),
    )


def fit_conditional_mean_model(
    sequences: Iterable[np.ndarray], *, trigger_code: int, delta_code: int,
    maximum_silence_steps: int,
) -> CensoredBeliefModel:
    """Fit E[current uint8 score | last transmitted score, silence age] on fit tapes."""

    shape = (256, maximum_silence_steps + 1)
    sums = np.zeros(shape, dtype=np.int64)
    counts = np.zeros(shape, dtype=np.int64)
    sequence_count = 0
    for raw in sequences:
        codes = np.asarray(raw)
        if codes.dtype != np.uint8 or codes.ndim != 2 or len(codes) < 2:
            raise ValueError("conditional fit requires explicit uint8 score sequences")
        sequence_count += 1
        previous = np.full(codes.shape[1], 255, dtype=np.int16)
        last_sent = np.full(codes.shape[1], 255, dtype=np.int16)
        last_step = np.full(codes.shape[1], -maximum_silence_steps, dtype=np.int64)
        for step, row in enumerate(codes[:-1]):
            fired, _ = _triggered_nodes(
                row, previous, last_sent, last_step, step=step, trigger=trigger_code,
                delta_code=delta_code, maximum_silence=maximum_silence_steps,
            )
            fired_set = frozenset(fired)
            for node, raw_code in enumerate(row):
                code = int(raw_code)
                if node in fired_set or code == 255:
                    continue
                last = int(last_sent[node])
                age = min(step - int(last_step[node]), maximum_silence_steps)
                sums[last, age] += code
                counts[last, age] += 1
            for node in fired:
                last_sent[node], last_step[node] = int(row[node]), step
            previous = row.astype(np.int16, copy=True)
    if sequence_count == 0 or int(counts.sum()) == 0:
        raise ValueError("conditional belief fit has no silent observations")
    means = np.empty(shape, dtype=np.int16)
    for last in range(shape[0]):
        for age in range(shape[1]):
            means[last, age] = (
                int(np.rint(sums[last, age] / counts[last, age]))
                if counts[last, age]
                else _fallback_code(last, age, maximum_silence_steps)
            )
    means = np.clip(means, 0, 254)
    mean_rows = tuple(tuple(int(value) for value in row) for row in means)
    count_rows = tuple(tuple(int(value) for value in row) for row in counts)
    document = _model_document(
        kind="fit_conditional_mean", trigger_code=trigger_code, delta_code=delta_code,
        maximum_silence_steps=maximum_silence_steps,
        conditional_means=mean_rows, support_counts=count_rows,
    )
    return CensoredBeliefModel(
        kind="fit_conditional_mean",
        trigger_code=trigger_code,
        delta_code=delta_code,
        maximum_silence_steps=maximum_silence_steps,
        conditional_means=mean_rows,
        support_counts=count_rows,
        model_sha256=_sha(document),
    )


class _BeliefTracker:
    def __init__(self, coords: np.ndarray, k: int, fallback: tuple[int, ...]) -> None:
        self.coords = np.asarray(coords, dtype=np.float64)
        self.k, self.fallback = k, fallback
        self.previous_center: np.ndarray | None = None
        self.previous_step: int | None = None

    def select(self, belief: np.ndarray, *, trigger: int, step: int) -> tuple[int, ...]:
        weights = np.maximum(np.asarray(belief, dtype=np.float64) - trigger, 0.0)
        if float(weights.sum()) <= 0.0:
            return self.fallback
        center = np.average(self.coords, axis=0, weights=weights)
        velocity = np.zeros(2, dtype=np.float64)
        if self.previous_center is not None and self.previous_step is not None:
            velocity = (center - self.previous_center) / max(step - self.previous_step, 1)
        self.previous_center, self.previous_step = center, step
        prediction = center + velocity
        ranking = np.argsort(np.linalg.norm(self.coords - prediction, axis=1), kind="stable")
        return tuple(int(node) for node in ranking[: self.k])


@dataclass(frozen=True)
class CensoredProtocolResult:
    arm: str
    model: dict[str, object]
    requested_actions: tuple[tuple[int, ...], ...]
    realized_actions: tuple[tuple[int, ...], ...]
    work: dict[str, object]
    uplink_work: dict[str, object]
    assignment_work: dict[str, object]
    always_announce_assignment_work: dict[str, object]
    always_announce_simulated: bool
    action_sha256: str
    trigger_trace_sha256: str
    belief_trace_sha256: str
    local_trigger_events: int
    local_update_deliveries: int
    reporter_set_changes: int
    suppressed_unchanged_assignments: int
    rich_sensing_requests: int
    rich_sensing_realized: int
    scheduled_silence_receive_windows: int
    integer_adds: int
    integer_multiplies: int
    integer_compares: int
    uplink_latencies_us: tuple[int, ...]
    assignment_latencies_us: tuple[int, ...]


def _schedule_silence(
    transport: KeyedFrameTransport, tree: GeometryTree, nodes: Iterable[int]
) -> int:
    windows = 0
    for node in nodes:
        if node == tree.root:
            continue
        path = tree.path_to_root[node]
        for receiver in path[1:]:
            transport.work.schedule_receive(receiver, transport.receive_window_us)
            windows += 1
    return windows


def _send_assignment_changes(
    previous: tuple[int, ...], selected: tuple[int, ...], tree: GeometryTree,
    transport: KeyedFrameTransport, *, step: int,
) -> int:
    maximum_latency = 0
    for node in sorted(set(previous) ^ set(selected)):
        if node == tree.root:
            continue
        delivered, latency = _send_path(
            transport, tree, step=step, logical_packet=50_000 + node,
            path=tuple(reversed(tree.path_to_root[node])),
            payload=b"\x01" if node in selected else b"\x00",
        )
        if not delivered:
            raise RuntimeError("change-only assignment failed in the required no-loss profile")
        maximum_latency = max(maximum_latency, latency)
    return maximum_latency


def _send_full_assignment(
    selected: tuple[int, ...], tree: GeometryTree, transport: KeyedFrameTransport,
    *, step: int,
) -> None:
    for node in selected:
        if node == tree.root:
            continue
        delivered, _ = _send_path(
            transport, tree, step=step, logical_packet=70_000 + node,
            path=tuple(reversed(tree.path_to_root[node])), payload=b"\x01",
        )
        if not delivered:
            raise RuntimeError("always-announce ablation failed in the no-loss profile")


def run_censored_belief_protocol(
    codes: np.ndarray, tree: GeometryTree, coords: np.ndarray, model: CensoredBeliefModel,
    *, k: int, static: tuple[int, ...], transport_config: Mapping[str, object],
    loss_config: Mapping[str, object], seed: int, arm: str | None = None,
    simulate_always_announce: bool = True,
) -> CensoredProtocolResult:
    values = np.asarray(codes)
    positions = np.asarray(coords, dtype=np.float64)
    if (
        values.dtype != np.uint8 or values.ndim != 2 or values.shape[1] != tree.node_count
        or len(values) < 2 or positions.shape != (tree.node_count, 2)
        or not np.all(np.isfinite(positions)) or len(static) != k or len(set(static)) != k
    ):
        raise ValueError("censored protocol inputs differ from the bounded shape")
    loss = _loss(loss_config)
    if loss.good_drop_probability != 0.0 or loss.bad_drop_probability != 0.0:
        raise ValueError("per-node silence is unambiguous only in the bounded no-loss diagnostic")
    uplink = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    assignment = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    always = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    tracker = _BeliefTracker(positions, k, static)
    previous = np.full(tree.node_count, 255, dtype=np.int16)
    last_sent = np.full(tree.node_count, 255, dtype=np.int16)
    last_step = np.full(tree.node_count, -model.maximum_silence_steps, dtype=np.int64)
    held = static
    requested: list[tuple[int, ...]] = []
    realized: list[tuple[int, ...]] = []
    up_latencies: list[int] = []
    down_latencies: list[int] = []
    trigger_rows: list[tuple[int, tuple[int, ...]]] = []
    belief_rows: list[tuple[int, ...]] = []
    trigger_events = deliveries = changes = suppressed = silence_windows = 0
    comparisons = 0
    for step, row in enumerate(values[:-1]):
        fired, local_compares = _triggered_nodes(
            row, previous, last_sent, last_step, step=step,
            trigger=model.trigger_code, delta_code=model.delta_code,
            maximum_silence=model.maximum_silence_steps,
        )
        fired_set = frozenset(fired)
        received: dict[int, int] = {}
        maximum_up = 0
        for node in fired:
            code = int(row[node])
            if node == tree.root:
                delivered, latency = True, 0
            else:
                delivered, latency = _send_path(
                    uplink, tree, step=step, logical_packet=60_000 + node,
                    path=tree.path_to_root[node], payload=bytes((code,)),
                )
            if delivered:
                received[node] = code
            maximum_up = max(maximum_up, latency)
        silence_windows += _schedule_silence(
            uplink, tree, (node for node in range(tree.node_count) if node not in fired_set)
        )
        for node in fired:
            last_sent[node], last_step[node] = int(row[node]), step
        belief = np.empty(tree.node_count, dtype=np.int16)
        for node in range(tree.node_count):
            if node in received:
                belief[node] = received[node]
            else:
                belief[node] = model.estimate_silence(
                    int(last_sent[node]), step - int(last_step[node])
                )
        selected = tracker.select(belief, trigger=model.trigger_code, step=step)
        changed = selected != held
        maximum_down = (
            _send_assignment_changes(held, selected, tree, assignment, step=step)
            if changed else 0
        )
        if simulate_always_announce:
            _send_full_assignment(selected, tree, always, step=step)
        if maximum_up + maximum_down > int(transport_config["deadline_us"]):
            raise RuntimeError("censored protocol exceeded its frozen step deadline")
        if changed:
            changes += 1
        else:
            suppressed += 1
        held = selected
        requested.append(selected), realized.append(selected)
        up_latencies.append(maximum_up), down_latencies.append(maximum_down)
        trigger_rows.append((step, fired))
        belief_rows.append(tuple(int(value) for value in belief))
        trigger_events += len(fired)
        deliveries += len(received)
        comparisons += local_compares + tree.node_count
        previous = row.astype(np.int16, copy=True)
    combined = NetworkWork(tree.node_count)
    combined.add(uplink.work), combined.add(assignment.work)
    return CensoredProtocolResult(
        arm=arm or f"censored_belief_{model.kind}", model=model.summary(),
        requested_actions=tuple(requested), realized_actions=tuple(realized),
        work=combined.summary(), uplink_work=uplink.work.summary(),
        assignment_work=assignment.work.summary(),
        always_announce_assignment_work=always.work.summary(),
        always_announce_simulated=simulate_always_announce,
        action_sha256=hashlib.sha256(json_action_bytes(requested, realized)).hexdigest(),
        trigger_trace_sha256=_sha(trigger_rows), belief_trace_sha256=_sha(belief_rows),
        local_trigger_events=trigger_events, local_update_deliveries=deliveries,
        reporter_set_changes=changes, suppressed_unchanged_assignments=suppressed,
        rich_sensing_requests=len(requested) * k, rich_sensing_realized=len(realized) * k,
        scheduled_silence_receive_windows=silence_windows,
        integer_adds=0, integer_multiplies=0, integer_compares=comparisons,
        uplink_latencies_us=tuple(up_latencies), assignment_latencies_us=tuple(down_latencies),
    )


__all__ = [
    "CensoredBeliefModel", "CensoredProtocolResult", "MODEL_KINDS",
    "fit_conditional_mean_model", "make_expiry_model", "run_censored_belief_protocol",
]
