"""Causal slow-role and local-priority reporting for indoor fields.

This module deliberately stops at a reliable, collision-free shared-channel
ceiling.  It records contention opportunities separately and does not claim a
radio, latency, or energy implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_patterns_priority_access import (
    PriorityCodec,
    fit_priority_codec,
    select_priority_timer,
)
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, information_nodes


ROLE_POLICIES = (
    "persistent_covariance",
    "covariance_no_hysteresis",
    "periodic_rotation",
    "fit_static",
)
REPORT_POLICIES = (
    "local_voi",
    "local_voi_timer2",
    "local_voi_timer4",
    "local_voi_timer8",
    "periodic",
    "oldest",
)


@dataclass(frozen=True)
class ActiveRoleSpec:
    node_count: int
    active_count: int
    epoch_steps: int
    incumbent_multiplier: float = 1.5
    q7_scale_margin: float = 4.0
    gain_damping: float = 0.5
    report_cycle: tuple[int, ...] = (3, 3, 3, 2, 2)
    role_bitmap_bytes: int = 2
    report_payload_bytes: int = 2
    frame_overhead_bytes: int = 9

    def __post_init__(self) -> None:
        if (
            self.node_count < 3
            or not 1 < self.active_count < self.node_count
            or self.epoch_steps < 1
            or not 1.0 <= self.incumbent_multiplier <= 4.0
            or not 1.0 <= self.q7_scale_margin <= 16.0
            or not 0.0 < self.gain_damping <= 1.0
            or len(self.report_cycle) < 1
            or any(count < 1 or count > self.active_count for count in self.report_cycle)
            or self.role_bitmap_bytes < 1
            or self.report_payload_bytes < 1
            or self.frame_overhead_bytes < 0
        ):
            raise ValueError("Indoor active-role specification is invalid")

    def reports_at(self, step: int) -> int:
        if step < 1:
            raise ValueError("steady report step must be positive")
        return self.report_cycle[(step - 1) % len(self.report_cycle)]


@dataclass(frozen=True)
class ActiveRoleModel:
    field: FieldModel
    q7_scale: np.ndarray
    static_gain: np.ndarray
    priority_weight: np.ndarray
    priority_codec: PriorityCodec
    fit_static_nodes: tuple[int, ...]

    def __post_init__(self) -> None:
        nodes = self.field.node_count
        if (
            self.q7_scale.shape != (nodes,)
            or self.static_gain.shape != (nodes, nodes)
            or self.priority_weight.shape != (nodes,)
            or len(self.fit_static_nodes) < 2
            or len(set(self.fit_static_nodes)) != len(self.fit_static_nodes)
            or any(node < 0 or node >= nodes for node in self.fit_static_nodes)
            or not np.all(np.isfinite(self.q7_scale))
            or not np.all(np.isfinite(self.static_gain))
            or not np.all(np.isfinite(self.priority_weight))
            or np.any(self.q7_scale <= 0)
            or np.any(self.priority_weight <= 0)
        ):
            raise ValueError("Indoor active-role model is invalid")
        self.q7_scale.setflags(write=False)
        self.static_gain.setflags(write=False)
        self.priority_weight.setflags(write=False)


@dataclass(frozen=True)
class ActiveRoleTrace:
    role_policy: str
    report_policy: str
    actions: np.ndarray
    active: np.ndarray
    sync_mask: np.ndarray
    sync_state_q7: np.ndarray
    role_replacements: int
    q7_saturations: int
    priority_timer_elapsed_minislots: int
    priority_timer_listening_node_minislots: int
    priority_bucket_ties: int
    priority_saturations: int
    priority_grant_receptions: int
    trace_sha256: str

    def __post_init__(self) -> None:
        arrays = (self.actions, self.active, self.sync_mask, self.sync_state_q7)
        if (
            self.role_policy not in ROLE_POLICIES
            or self.report_policy not in REPORT_POLICIES
            or any(array.ndim != 2 for array in arrays)
            or any(array.shape != self.actions.shape for array in arrays)
            or self.actions.dtype != np.bool_
            or self.active.dtype != np.bool_
            or self.sync_mask.dtype != np.bool_
            or self.sync_state_q7.dtype != np.int8
            or not np.all(self.actions[0])
            or not np.all(self.active[0])
            or np.any(self.actions[1:] & ~self.active[1:])
            or np.any(self.sync_mask & ~self.active)
            or np.any(self.sync_state_q7[~self.sync_mask] != 0)
            or self.role_replacements < 0
            or not 0 <= self.q7_saturations <= int(self.sync_mask.sum())
            or min(
                self.priority_timer_elapsed_minislots,
                self.priority_timer_listening_node_minislots,
                self.priority_bucket_ties,
                self.priority_saturations,
                self.priority_grant_receptions,
            )
            < 0
        ):
            raise ValueError("Indoor active-role trace is invalid")
        if self.trace_sha256 != _trace_sha(self):
            raise ValueError("Indoor active-role trace digest changed")
        for array in arrays:
            array.setflags(write=False)


@dataclass(frozen=True)
class ActiveRoleDecodeResult:
    summary: Mapping[str, object]
    squared_error: np.ndarray

    def __post_init__(self) -> None:
        if self.squared_error.ndim != 2 or not np.all(np.isfinite(self.squared_error)):
            raise ValueError("Indoor active-role decode result is invalid")
        self.squared_error.setflags(write=False)


def fit_active_role_model(
    fit_values: np.ndarray,
    field: FieldModel,
    spec: ActiveRoleSpec,
) -> ActiveRoleModel:
    source = np.asarray(fit_values, dtype=np.float64)
    if (
        source.ndim != 2
        or source.shape[0] < 100
        or source.shape[1] != field.node_count
        or field.node_count != spec.node_count
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("Indoor active-role fit input is invalid")
    maximum = np.max(np.abs(source - field.mean), axis=0)
    scale = np.maximum(maximum * spec.q7_scale_margin / 127.0, 1.0e-8)
    denominator = np.diag(field.initial_covariance) + field.measurement_variance
    gain = spec.gain_damping * field.initial_covariance / denominator[None, :]
    weight = np.sum(gain * gain, axis=0)
    static_nodes = information_nodes(field, spec.active_count)
    predicted = field.mean + field.alpha * (source[:-1] - field.mean)
    priority_codec = fit_priority_codec((source[1:] - predicted) ** 2 * weight)
    return ActiveRoleModel(field, scale, gain, weight, priority_codec, static_nodes)


def _trace_sha_fields(
    role_policy: str,
    report_policy: str,
    actions: np.ndarray,
    active: np.ndarray,
    sync_mask: np.ndarray,
    sync_state_q7: np.ndarray,
    role_replacements: int,
    q7_saturations: int,
    timer_elapsed: int,
    timer_listening: int,
    bucket_ties: int,
    priority_saturations: int,
    grant_receptions: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(role_policy.encode("ascii"))
    digest.update(b"\0")
    digest.update(report_policy.encode("ascii"))
    for array in (actions, active, sync_mask):
        digest.update(np.packbits(array, axis=None).tobytes())
    digest.update(sync_state_q7.tobytes())
    digest.update(role_replacements.to_bytes(8, "big"))
    digest.update(q7_saturations.to_bytes(8, "big"))
    for value in (
        timer_elapsed,
        timer_listening,
        bucket_ties,
        priority_saturations,
        grant_receptions,
    ):
        digest.update(value.to_bytes(8, "big"))
    return digest.hexdigest()


def _trace_sha(trace: ActiveRoleTrace) -> str:
    return _trace_sha_fields(
        trace.role_policy,
        trace.report_policy,
        trace.actions,
        trace.active,
        trace.sync_mask,
        trace.sync_state_q7,
        trace.role_replacements,
        trace.q7_saturations,
        trace.priority_timer_elapsed_minislots,
        trace.priority_timer_listening_node_minislots,
        trace.priority_bucket_ties,
        trace.priority_saturations,
        trace.priority_grant_receptions,
    )


def _role_nodes(
    role_policy: str,
    covariance: np.ndarray,
    previous: np.ndarray | None,
    epoch: int,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
) -> np.ndarray:
    if role_policy == "fit_static":
        return np.asarray(model.fit_static_nodes, dtype=np.int64)
    if role_policy == "periodic_rotation":
        start = (epoch * 5) % spec.node_count
        return np.asarray(
            [(start + offset) % spec.node_count for offset in range(spec.active_count)],
            dtype=np.int64,
        )
    score = np.diag(covariance).copy()
    if role_policy == "persistent_covariance" and previous is not None:
        score[previous] *= spec.incumbent_multiplier
    return np.argsort(-score, kind="stable")[: spec.active_count]


def _kalman_update(
    state: np.ndarray,
    covariance: np.ndarray,
    nodes: np.ndarray,
    observations: np.ndarray,
    field: FieldModel,
) -> tuple[np.ndarray, np.ndarray]:
    innovation = covariance[np.ix_(nodes, nodes)] + np.diag(
        field.measurement_variance[nodes]
    )
    gain = np.linalg.solve(innovation, covariance[nodes, :]).T
    state = state + gain @ (observations - state[nodes])
    covariance = covariance - gain @ covariance[nodes, :]
    state[nodes] = observations
    return state, (covariance + covariance.T) * 0.5


def build_active_role_trace(
    actor_values: np.ndarray,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
    *,
    role_policy: str,
    report_policy: str,
) -> ActiveRoleTrace:
    """Build actions at the declared pre-role/current-local/post-report cuts.

    Row zero is the all-node bootstrap.  At later rows, role selection and Q7
    synchronization happen before any current value is read.  Only values of
    active nodes are accessed.  The local-VoI policy never consumes a peer's
    current value or report when updating another node's local prior.
    """

    source = np.asanyarray(actor_values)
    if (
        source.ndim != 2
        or source.shape[0] < 3
        or source.shape[1] != spec.node_count
        or model.field.node_count != spec.node_count
        or role_policy not in ROLE_POLICIES
        or report_policy not in REPORT_POLICIES
        or not np.all(np.isfinite(source[0]))
    ):
        raise ValueError("Indoor active-role actor input is invalid")
    shape = source.shape
    actions = np.zeros(shape, dtype=np.bool_)
    active_mask = np.zeros(shape, dtype=np.bool_)
    sync_mask = np.zeros(shape, dtype=np.bool_)
    sync_q7 = np.zeros(shape, dtype=np.int8)
    actions[0] = True
    active_mask[0] = True

    state = np.asarray(source[0], dtype=np.float64).copy()
    local = state.copy()
    covariance = model.field.initial_covariance.copy()
    active: np.ndarray | None = None
    last_report = np.zeros(spec.node_count, dtype=np.int64)
    periodic_cursor = 0
    replacements = saturations = 0
    timer_elapsed = timer_listening = bucket_ties = priority_saturations = 0
    grant_receptions = 0

    for step in range(1, len(source)):
        state = model.field.predict_mean(state)
        covariance = model.field.predict_covariance(covariance, diagonal=False)
        local = model.field.predict_mean(local)
        if (step - 1) % spec.epoch_steps == 0:
            epoch = (step - 1) // spec.epoch_steps
            prior_active = active
            active = _role_nodes(
                role_policy, covariance, prior_active, epoch, model, spec
            )
            if prior_active is not None:
                replacements += len(set(prior_active) ^ set(active)) // 2
            sync_mask[step, active] = True
            raw = (state[active] - model.field.mean[active]) / model.q7_scale[active]
            saturations += int(np.sum(np.abs(raw) > 127.0))
            encoded = np.clip(np.rint(raw), -127, 127).astype(np.int8)
            sync_q7[step, active] = encoded
            local[active] = (
                model.field.mean[active] + encoded.astype(np.float64) * model.q7_scale[active]
            )
        assert active is not None
        active_mask[step, active] = True
        current = np.asarray(source[step, active], dtype=np.float64)
        if not np.all(np.isfinite(current)):
            raise ValueError("active node exposed a nonfinite current value")
        count = spec.reports_at(step)
        if report_policy.startswith("local_voi"):
            priority = (current - local[active]) ** 2 * model.priority_weight[active]
            if report_policy == "local_voi":
                chosen_positions = np.argsort(-priority, kind="stable")[:count]
                chosen = active[chosen_positions]
                observations = current[chosen_positions]
            else:
                bits = int(report_policy[-1])
                selection = select_priority_timer(
                    active,
                    priority,
                    count,
                    model.priority_codec,
                    bits=bits,
                    node_count=spec.node_count,
                )
                chosen = selection.chosen
                locations = {int(node): index for index, node in enumerate(active)}
                observations = np.asarray(
                    [current[locations[int(node)]] for node in chosen]
                )
                timer_elapsed += selection.elapsed_minislots
                timer_listening += selection.listening_node_minislots
                bucket_ties += selection.tied_nodes
                priority_saturations += selection.saturated_nodes
                grant_receptions += selection.grant_receptions
        elif report_policy == "oldest":
            chosen = np.asarray(
                sorted(active, key=lambda node: (-(step - last_report[node]), node))[:count],
                dtype=np.int64,
            )
            locations = {int(node): index for index, node in enumerate(active)}
            observations = np.asarray([current[locations[int(node)]] for node in chosen])
        else:
            ordered = np.roll(active, -(periodic_cursor % len(active)))
            chosen = ordered[:count]
            periodic_cursor = (periodic_cursor + count) % len(active)
            locations = {int(node): index for index, node in enumerate(active)}
            observations = np.asarray([current[locations[int(node)]] for node in chosen])
        actions[step, chosen] = True
        state, covariance = _kalman_update(
            state, covariance, chosen, observations, model.field
        )
        # A node may correct its own persistent state after its report.  Peer
        # report values are deliberately not folded into another node's state.
        local[chosen] = observations
        last_report[chosen] = step

    return ActiveRoleTrace(
        role_policy,
        report_policy,
        actions,
        active_mask,
        sync_mask,
        sync_q7,
        replacements,
        saturations,
        timer_elapsed,
        timer_listening,
        bucket_ties,
        priority_saturations,
        grant_receptions,
        _trace_sha_fields(
            role_policy,
            report_policy,
            actions,
            active_mask,
            sync_mask,
            sync_q7,
            replacements,
            saturations,
            timer_elapsed,
            timer_listening,
            bucket_ties,
            priority_saturations,
            grant_receptions,
        ),
    )


def decode_active_role_trace(
    truth: np.ndarray,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
    trace: ActiveRoleTrace,
    *,
    block_steps: int,
) -> ActiveRoleDecodeResult:
    source = np.asarray(truth, dtype=np.float64)
    expected_sync = np.zeros_like(trace.sync_mask)
    replacements = 0
    previous: np.ndarray | None = None
    for step in range(1, len(trace.actions)):
        if (step - 1) % spec.epoch_steps == 0:
            expected_sync[step] = trace.active[step]
            current = np.flatnonzero(trace.active[step])
            if previous is not None:
                replacements += len(set(previous) ^ set(current)) // 2
            previous = current
        elif not np.array_equal(trace.active[step], trace.active[step - 1]):
            raise ValueError("Indoor active roles changed outside an epoch cut")
    if (
        source.shape != trace.actions.shape
        or not np.all(np.isfinite(source))
        or block_steps < 1
        or np.any(trace.active[1:].sum(axis=1) != spec.active_count)
        or not np.array_equal(trace.sync_mask, expected_sync)
        or trace.role_replacements != replacements
        or any(
            int(trace.actions[step].sum()) != spec.reports_at(step)
            for step in range(1, len(source))
        )
    ):
        raise ValueError("Indoor active-role decode input is invalid")
    state = source[0].copy()
    covariance = model.field.initial_covariance.copy()
    squared = np.empty((len(source) - 1, spec.node_count), dtype=np.float64)
    block_sse = np.zeros((int(np.ceil((len(source) - 1) / block_steps)), 2))
    reported_sse = unreported_sse = 0.0
    reported_n = unreported_n = 0
    for step in range(1, len(source)):
        state = model.field.predict_mean(state)
        covariance = model.field.predict_covariance(covariance, diagonal=False)
        nodes = np.flatnonzero(trace.actions[step])
        state, covariance = _kalman_update(
            state, covariance, nodes, source[step, nodes], model.field
        )
        error = (state - source[step]) ** 2
        squared[step - 1] = error
        selected = trace.actions[step]
        reported_sse += float(error[selected].sum())
        unreported_sse += float(error[~selected].sum())
        reported_n += int(selected.sum())
        unreported_n += int((~selected).sum())
        block = (step - 1) // block_steps
        block_sse[block] += (float(error.sum()), spec.node_count)
    steady = trace.actions[1:]
    active = trace.active[1:]
    epochs = int(np.any(trace.sync_mask, axis=1).sum())
    reports = int(steady.sum())
    sync_payload = epochs * (spec.role_bitmap_bytes + spec.active_count)
    bitmap_payload = epochs * spec.role_bitmap_bytes
    summary: dict[str, object] = {
        "role_policy": trace.role_policy,
        "report_policy": trace.report_policy,
        "trace_sha256": trace.trace_sha256,
        "steps": len(source) - 1,
        "node_count": spec.node_count,
        "full_sse": float(squared.sum()),
        "full_n": int(squared.size),
        "full_mse": float(squared.mean()),
        "reported_sse": reported_sse,
        "reported_n": reported_n,
        "unreported_sse": unreported_sse,
        "unreported_n": unreported_n,
        "unreported_mse": unreported_sse / unreported_n,
        "steady_reports": reports,
        "report_rate_all_nodes": reports / steady.size,
        "active_sensing_node_bins": int(active.sum()),
        "active_fraction": float(active.mean()),
        "report_payload_bytes": reports * spec.report_payload_bytes,
        "report_frame_bytes": reports
        * (spec.report_payload_bytes + spec.frame_overhead_bytes),
        "role_epochs": epochs,
        "role_replacements": trace.role_replacements,
        "role_replacements_per_epoch": trace.role_replacements / max(epochs - 1, 1),
        "role_bitmap_payload_bytes": bitmap_payload,
        "role_bitmap_frame_bytes": bitmap_payload + epochs * spec.frame_overhead_bytes,
        "q7_state_sync_payload_bytes": epochs * spec.active_count,
        "candidate_role_sync_payload_bytes": sync_payload,
        "candidate_role_sync_frame_bytes": sync_payload
        + epochs * spec.frame_overhead_bytes,
        "q7_saturations": trace.q7_saturations,
        "q7_sync_values": int(trace.sync_mask.sum()),
        "q7_saturation_rate": trace.q7_saturations / max(int(trace.sync_mask.sum()), 1),
        "ideal_priority_contention_node_slots": (
            int(active.sum()) if trace.report_policy == "local_voi" else 0
        ),
        "priority_evaluations": (
            int(active.sum()) if trace.report_policy.startswith("local_voi") else 0
        ),
        "priority_timer_elapsed_minislots": trace.priority_timer_elapsed_minislots,
        "priority_timer_listening_node_minislots": (
            trace.priority_timer_listening_node_minislots
        ),
        "priority_bucket_ties": trace.priority_bucket_ties,
        "priority_saturations": trace.priority_saturations,
        "priority_grant_frames": reports if "timer" in trace.report_policy else 0,
        "priority_grant_frame_bytes": (
            reports * (1 + spec.frame_overhead_bytes)
            if "timer" in trace.report_policy
            else 0
        ),
        "priority_grant_receptions": trace.priority_grant_receptions,
        "priority_grant_rx_frame_bytes": (
            trace.priority_grant_receptions * (1 + spec.frame_overhead_bytes)
        ),
        "scheduled_report_node_slots": reports,
        "node_report_rate_min": float(steady.sum(axis=0).min() / len(steady)),
        "node_report_rate_max": float(steady.sum(axis=0).max() / len(steady)),
        "node_active_rate_min": float(active.sum(axis=0).min() / len(active)),
        "node_active_rate_max": float(active.sum(axis=0).max() / len(active)),
        "blocks": [
            {"sse": float(row[0]), "n": int(row[1])}
            for row in block_sse
            if row[1] > 0
        ],
        "claim_boundary": (
            "reliable_collision_free_priority_contention_task_ceiling; "
            "no_radio_latency_energy_or_deployment_claim"
        ),
    }
    return ActiveRoleDecodeResult(summary, squared)


__all__ = [
    "ActiveRoleDecodeResult",
    "ActiveRoleModel",
    "ActiveRoleSpec",
    "ActiveRoleTrace",
    "REPORT_POLICIES",
    "ROLE_POLICIES",
    "build_active_role_trace",
    "decode_active_role_trace",
    "fit_active_role_model",
]
