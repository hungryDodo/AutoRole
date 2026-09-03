"""Causal temporal evidence and explicit state-transition reporting for spatial events."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import numpy as np

from autorole.data.spatial_event_network import GeometryTree, KeyedFrameTransport, NetworkWork
from autorole.data.spatial_event_protocols import _radio, _send_path, json_action_bytes
from autorole.data.spatial_event_triggered_protocol import _loss


MODEL_DEFINITIONS = (
    {"name": "fir_mean_w4", "kind": "fir_mean", "window_steps": 4},
    {"name": "fir_mean_w8", "kind": "fir_mean", "window_steps": 8},
    {"name": "ewma_a3_4", "kind": "ewma", "alpha_numerator": 3, "alpha_denominator": 4},
    {"name": "ewma_a7_8", "kind": "ewma", "alpha_numerator": 7, "alpha_denominator": 8},
    {"name": "cusum_d0_5", "kind": "two_sided_cusum", "drift": 0.5},
    {"name": "cusum_d1_0", "kind": "two_sided_cusum", "drift": 1.0},
)


def _sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _model_document(model: "TemporalEvidenceModel") -> dict[str, object]:
    return {
        "schema": "autorole.spatial-temporal-evidence-model.v1",
        "name": model.name,
        "kind": model.kind,
        "window_steps": model.window_steps,
        "alpha_numerator": model.alpha_numerator,
        "alpha_denominator": model.alpha_denominator,
        "drift": model.drift,
        "background_quantile": model.background_quantile,
        "quantile_target_score": model.quantile_target_score,
        "minimum_scale": model.minimum_scale,
        "maximum_score": model.maximum_score,
        "calibration_center": model.calibration_center,
        "calibration_scale": model.calibration_scale,
    }


@dataclass(frozen=True)
class TemporalEvidenceModel:
    name: str
    kind: str
    window_steps: int | None
    alpha_numerator: int | None
    alpha_denominator: int | None
    drift: float | None
    background_quantile: float
    quantile_target_score: float
    minimum_scale: float
    maximum_score: float
    calibration_center: tuple[float, ...]
    calibration_scale: tuple[float, ...]
    model_sha256: str

    def __post_init__(self) -> None:
        allowed = {row["name"]: row for row in MODEL_DEFINITIONS}
        definition = allowed.get(self.name)
        if (
            definition is None
            or self.kind != definition["kind"]
            or self.window_steps != definition.get("window_steps")
            or self.alpha_numerator != definition.get("alpha_numerator")
            or self.alpha_denominator != definition.get("alpha_denominator")
            or self.drift != definition.get("drift")
            or self.background_quantile != 0.95
            or self.quantile_target_score != 2.0
            or self.minimum_scale != 0.1
            or self.maximum_score != 10.0
            or not self.calibration_center
            or len(self.calibration_center) != len(self.calibration_scale)
            or not all(np.isfinite(value) for value in self.calibration_center)
            or not all(np.isfinite(value) and value > 0.0 for value in self.calibration_scale)
        ):
            raise ValueError("temporal evidence model differs from its frozen schema")
        if self.model_sha256 != _sha(_model_document(self)):
            raise ValueError("temporal evidence model hash does not bind its contents")

    @property
    def node_count(self) -> int:
        return len(self.calibration_center)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "window_steps": self.window_steps,
            "alpha_numerator": self.alpha_numerator,
            "alpha_denominator": self.alpha_denominator,
            "drift": self.drift,
            "background_quantile": self.background_quantile,
            "quantile_target_score": self.quantile_target_score,
            "calibration_center_median": float(np.median(self.calibration_center)),
            "calibration_scale_median": float(np.median(self.calibration_scale)),
            "model_sha256": self.model_sha256,
        }


def _temporal_statistic(
    observations: np.ndarray, availability: np.ndarray, definition: Mapping[str, object]
) -> np.ndarray:
    values = np.asarray(observations, dtype=np.float64)
    observed = np.asarray(availability, dtype=bool)
    if (
        values.ndim != 2 or observed.shape != values.shape
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("temporal evidence requires finite observations and a matching mask")
    output = np.zeros_like(values)
    kind = definition["kind"]
    if kind == "fir_mean":
        window = int(definition["window_steps"])
        running = np.zeros(values.shape[1], dtype=np.float64)
        counts = np.zeros(values.shape[1], dtype=np.int64)
        for step, row in enumerate(values):
            running += np.where(observed[step], row, 0.0)
            counts += observed[step]
            if step >= window:
                running -= np.where(observed[step - window], values[step - window], 0.0)
                counts -= observed[step - window]
            mean = np.divide(running, counts, out=np.zeros_like(running), where=counts > 0)
            output[step] = np.abs(mean)
    elif kind == "ewma":
        alpha = float(definition["alpha_numerator"]) / float(definition["alpha_denominator"])
        state = np.zeros(values.shape[1], dtype=np.float64)
        initialized = np.zeros(values.shape[1], dtype=bool)
        for step, row in enumerate(values):
            first = observed[step] & ~initialized
            state[first] = row[first]
            initialized |= observed[step]
            update = observed[step] & ~first
            state[update] = alpha * state[update] + (1.0 - alpha) * row[update]
            state[~observed[step]] *= alpha
            output[step] = np.abs(state)
    elif kind == "two_sided_cusum":
        drift = float(definition["drift"])
        positive = np.zeros(values.shape[1], dtype=np.float64)
        negative = np.zeros(values.shape[1], dtype=np.float64)
        for step, row in enumerate(values):
            local = np.where(observed[step], row, 0.0)
            positive = np.maximum(0.0, positive + local - drift)
            negative = np.maximum(0.0, negative - local - drift)
            output[step] = np.maximum(positive, negative)
    else:
        raise ValueError("unknown temporal evidence mechanism")
    if not np.all(np.isfinite(output)) or np.any(output < 0.0):
        raise RuntimeError("temporal evidence produced a non-finite or negative statistic")
    return output


def fit_temporal_evidence_models(
    background: np.ndarray, availability: np.ndarray,
) -> tuple[TemporalEvidenceModel, ...]:
    values = np.asarray(background, dtype=np.float64)
    observed = np.asarray(availability, dtype=bool)
    models = []
    for definition in MODEL_DEFINITIONS:
        statistic = _temporal_statistic(values, observed, definition)
        centers, scales = [], []
        for node in range(values.shape[1]):
            fit = statistic[:, node][observed[:, node]]
            if len(fit) < 32:
                raise ValueError("temporal evidence calibration has too few node observations")
            center = float(np.median(fit))
            upper = float(np.quantile(fit, 0.95, method="linear"))
            centers.append(center)
            scales.append(max((upper - center) / 2.0, 0.1))
        fields = dict(
            name=str(definition["name"]),
            kind=str(definition["kind"]),
            window_steps=definition.get("window_steps"),
            alpha_numerator=definition.get("alpha_numerator"),
            alpha_denominator=definition.get("alpha_denominator"),
            drift=definition.get("drift"),
            background_quantile=0.95,
            quantile_target_score=2.0,
            minimum_scale=0.1,
            maximum_score=10.0,
            calibration_center=tuple(centers),
            calibration_scale=tuple(scales),
        )
        document = {"schema": "autorole.spatial-temporal-evidence-model.v1", **fields}
        models.append(TemporalEvidenceModel(**fields, model_sha256=_sha(document)))
    return tuple(models)


def temporal_evidence_codes(
    observations: np.ndarray, availability: np.ndarray, model: TemporalEvidenceModel,
) -> np.ndarray:
    observed = np.asarray(availability, dtype=bool)
    if observed.ndim != 2 or observed.shape[1] != model.node_count:
        raise ValueError("temporal evidence mask does not match its fitted model")
    statistic = _temporal_statistic(observations, observed, _model_document(model))
    center = np.asarray(model.calibration_center, dtype=np.float64)
    scale = np.asarray(model.calibration_scale, dtype=np.float64)
    score = np.clip((statistic - center) / scale, 0.0, model.maximum_score)
    codes = np.rint(score * (254.0 / model.maximum_score)).astype(np.uint8)
    return np.where(observed, codes, np.uint8(255))


class _SpatialTracker:
    def __init__(self, coords: np.ndarray, k: int, fallback: tuple[int, ...]) -> None:
        self.coords = np.asarray(coords, dtype=np.float64)
        self.k, self.fallback = k, fallback
        self.previous: np.ndarray | None = None
        self.velocity = np.zeros(2, dtype=np.float64)

    def propose(self, row: np.ndarray, trigger_code: int) -> tuple[int, ...]:
        valid = np.flatnonzero((row != 255) & (row > trigger_code))
        if not len(valid):
            return self.fallback
        weights = row[valid].astype(np.float64) - trigger_code
        center = np.average(self.coords[valid], axis=0, weights=weights)
        if self.previous is not None:
            self.velocity = center - self.previous
        self.previous = center
        prediction = center + self.velocity
        ranking = np.argsort(np.linalg.norm(self.coords - prediction, axis=1), kind="stable")
        return tuple(int(node) for node in ranking[: self.k])


@dataclass(frozen=True)
class TemporalActionTrace:
    actions: tuple[tuple[int, ...], ...]
    reporter_set_changes: int
    reporter_set_change_rate: float
    element_turnover_rate: float
    mean_reporter_dwell_steps: float
    action_sha256: str


def _action_trace(actions: list[tuple[int, ...]], k: int, changes: int) -> TemporalActionTrace:
    transitions = list(zip(actions[:-1], actions[1:], strict=True))
    turnover = [1.0 - len(set(left) & set(right)) / k for left, right in transitions]
    entries = k + sum(len(set(now) - set(before)) for before, now in transitions)
    payload = json_action_bytes(actions, actions)
    return TemporalActionTrace(
        actions=tuple(actions), reporter_set_changes=changes,
        reporter_set_change_rate=changes / max(len(actions), 1),
        element_turnover_rate=float(np.mean(turnover)) if turnover else 0.0,
        mean_reporter_dwell_steps=len(actions) * k / max(entries, 1),
        action_sha256=hashlib.sha256(payload).hexdigest(),
    )


def temporal_teacher_actions(
    codes: np.ndarray, coords: np.ndarray, *, k: int, static: tuple[int, ...],
    trigger_code: int, minimum_dwell_steps: int,
) -> TemporalActionTrace:
    values = np.asarray(codes)
    if (
        values.dtype != np.uint8 or values.ndim != 2 or len(values) < 2
        or np.asarray(coords).shape != (values.shape[1], 2)
        or len(static) != k or len(set(static)) != k
        or not 0 <= trigger_code < 254 or minimum_dwell_steps < 1
    ):
        raise ValueError("temporal teacher inputs differ from the bounded schema")
    tracker = _SpatialTracker(coords, k, static)
    held, last_change, changes = static, -minimum_dwell_steps, 0
    actions = []
    for step, row in enumerate(values[:-1]):
        proposed = tracker.propose(row, trigger_code)
        if proposed != held and step - last_change >= minimum_dwell_steps:
            held, last_change, changes = proposed, step, changes + 1
        actions.append(held)
    return _action_trace(actions, k, changes)


@dataclass(frozen=True)
class TemporalProtocolResult:
    arm: str
    actions: TemporalActionTrace
    work: dict[str, object]
    uplink_work: dict[str, object]
    assignment_work: dict[str, object]
    activation_messages: int
    deactivation_messages: int
    delta_messages: int
    refresh_messages: int
    local_update_deliveries: int
    scheduled_silence_receive_windows: int
    potential_slot_listen_us: int
    low_rate_sensing_requests: int
    low_rate_sensing_realized: int
    local_filter_operation_proxy: int
    uplink_latencies_us: tuple[int, ...]
    assignment_latencies_us: tuple[int, ...]
    transition_trace_sha256: str


def _schedule_silent_source(
    transport: KeyedFrameTransport, tree: GeometryTree, node: int,
) -> int:
    if node == tree.root:
        return 0
    for receiver in tree.path_to_root[node][1:]:
        transport.work.schedule_receive(receiver, transport.receive_window_us)
    return len(tree.path_to_root[node]) - 1


def _send_assignment_delta(
    previous: tuple[int, ...], selected: tuple[int, ...], tree: GeometryTree,
    transport: KeyedFrameTransport, *, step: int,
) -> int:
    maximum = 0
    for node in sorted(set(previous) ^ set(selected)):
        if node == tree.root:
            continue
        delivered, latency = _send_path(
            transport, tree, step=step, logical_packet=200_000 + node,
            path=tuple(reversed(tree.path_to_root[node])),
            payload=b"\x01" if node in selected else b"\x00",
        )
        if not delivered:
            raise RuntimeError("transition assignment failed in the required no-loss profile")
        maximum = max(maximum, latency)
    return maximum


def run_temporal_transition_protocol(
    codes: np.ndarray, tree: GeometryTree, coords: np.ndarray, model: TemporalEvidenceModel,
    *, k: int, static: tuple[int, ...], trigger_code: int, delta_code: int,
    maximum_refresh_steps: int, minimum_dwell_steps: int,
    transport_config: Mapping[str, object], loss_config: Mapping[str, object], seed: int,
    cadence: int = 1,
) -> TemporalProtocolResult:
    values = np.asarray(codes)
    if (
        values.dtype != np.uint8 or values.ndim != 2 or len(values) < 2
        or values.shape[1] != tree.node_count or type(cadence) is not int or cadence < 1
    ):
        raise ValueError("temporal transition codes do not match the physical tree")
    loss = _loss(loss_config)
    if loss.good_drop_probability != 0.0 or loss.bad_drop_probability != 0.0:
        raise ValueError("explicit transition fit diagnostic requires the frozen no-loss profile")
    if not 1 <= delta_code <= 254 or maximum_refresh_steps < 1:
        raise ValueError("temporal transition trigger parameters are invalid")
    uplink = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    assignment = KeyedFrameTransport(
        tree.node_count, seed=seed, radio=_radio(transport_config), loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    tracker = _SpatialTracker(coords, k, static)
    active = np.zeros(tree.node_count, dtype=bool)
    last_code = np.zeros(tree.node_count, dtype=np.int16)
    last_step = np.full(tree.node_count, -maximum_refresh_steps, dtype=np.int64)
    sink_cache = np.zeros(tree.node_count, dtype=np.uint8)
    held, last_change, changes = static, -minimum_dwell_steps, 0
    actions: list[tuple[int, ...]] = []
    up_latencies, down_latencies, trace = [], [], []
    activation = deactivation = delta = refresh = delivered_count = silence_windows = 0
    realized_samples = int(np.count_nonzero(values[:-1] != 255))
    for step, row in enumerate(values[:-1]):
        if step % cadence:
            actions.append(held)
            up_latencies.append(0), down_latencies.append(0)
            trace.append((step, (), held))
            continue
        fired: list[tuple[int, int, str]] = []
        for node, raw in enumerate(row):
            code = int(raw)
            if code == 255:
                continue
            now_active = code > trigger_code
            reason = None
            if now_active != bool(active[node]):
                reason = "activation" if now_active else "deactivation"
            elif now_active and abs(code - int(last_code[node])) >= delta_code:
                reason = "delta"
            elif now_active and step - int(last_step[node]) >= maximum_refresh_steps:
                reason = "refresh"
            if reason is not None:
                payload = code if now_active else 0
                fired.append((node, payload, reason))
                active[node], last_code[node], last_step[node] = now_active, payload, step
        received, maximum_up = {}, 0
        fired_nodes = frozenset(node for node, _, _ in fired)
        for node, payload, reason in fired:
            if node == tree.root:
                delivered, latency = True, 0
            else:
                delivered, latency = _send_path(
                    uplink, tree, step=step, logical_packet=100_000 + node,
                    path=tree.path_to_root[node], payload=bytes((payload,)),
                )
            if not delivered:
                raise RuntimeError("temporal transition failed in the required no-loss profile")
            received[node] = payload
            maximum_up = max(maximum_up, latency)
            activation += reason == "activation"
            deactivation += reason == "deactivation"
            delta += reason == "delta"
            refresh += reason == "refresh"
        for node in range(tree.node_count):
            if node not in fired_nodes:
                silence_windows += _schedule_silent_source(uplink, tree, node)
        for node, payload in received.items():
            sink_cache[node] = payload
        proposed = tracker.propose(sink_cache, trigger_code)
        previous = held
        if proposed != held and step - last_change >= minimum_dwell_steps:
            held, last_change, changes = proposed, step, changes + 1
        maximum_down = (
            _send_assignment_delta(previous, held, tree, assignment, step=step)
            if held != previous else 0
        )
        if maximum_up + maximum_down > int(transport_config["deadline_us"]):
            raise RuntimeError("temporal transition protocol exceeded its frozen deadline")
        sink_cache = sink_cache.copy()
        actions.append(held)
        up_latencies.append(maximum_up), down_latencies.append(maximum_down)
        trace.append((step, tuple(fired), held))
        delivered_count += len(received)
    combined = NetworkWork(tree.node_count)
    combined.add(uplink.work), combined.add(assignment.work)
    operation_factor = {"fir_mean": 3, "ewma": 4, "two_sided_cusum": 6}[model.kind]
    steps = len(values) - 1
    return TemporalProtocolResult(
        arm=(
            f"paid_transition_{model.name}_dwell{minimum_dwell_steps}"
            if cadence == 1 else
            f"paid_transition_{model.name}_dwell{minimum_dwell_steps}_cadence{cadence}"
        ),
        actions=_action_trace(actions, k, changes), work=combined.summary(),
        uplink_work=uplink.work.summary(), assignment_work=assignment.work.summary(),
        activation_messages=activation, deactivation_messages=deactivation,
        delta_messages=delta, refresh_messages=refresh,
        local_update_deliveries=delivered_count,
        scheduled_silence_receive_windows=silence_windows,
        potential_slot_listen_us=(
            len(range(0, steps, cadence)) * sum(tree.depth)
            * int(transport_config["scheduled_receive_window_us"])
        ),
        low_rate_sensing_requests=steps * tree.node_count,
        low_rate_sensing_realized=realized_samples,
        local_filter_operation_proxy=realized_samples * operation_factor,
        uplink_latencies_us=tuple(up_latencies), assignment_latencies_us=tuple(down_latencies),
        transition_trace_sha256=_sha(trace),
    )


__all__ = [
    "MODEL_DEFINITIONS", "TemporalActionTrace", "TemporalEvidenceModel",
    "TemporalProtocolResult", "fit_temporal_evidence_models",
    "run_temporal_transition_protocol", "temporal_evidence_codes",
    "temporal_teacher_actions",
]
