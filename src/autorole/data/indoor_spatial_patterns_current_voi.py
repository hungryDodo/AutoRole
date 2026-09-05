"""Causal current-information factorial primitives for Indoor LAB1.

The action builder fixes an outcome-independent rotating active roster.  Local
priority arms may inspect only the current values of those active nodes;
scheduled arms inspect only values selected before the current-sample cut.
Decoder evaluation is separated from action construction so a single trace can
be scored with full or diagonal temporal updates.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import math
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_patterns_active_roles import (
    ActiveRoleModel,
    ActiveRoleSpec,
)
from autorole.data.indoor_spatial_patterns_priority_access import select_priority_timer
from autorole.data.indoor_spatial_patterns_reporting import FieldModel


ACTION_POLICIES = (
    "current_timer4",
    "lagged_timer4",
    "shuffled_weight_timer4",
    "exact_covariance",
    "causal_age_risk",
    "periodic",
    "oldest",
)
DECODERS = ("full", "diagonal")
LOCAL_PRIORITY_POLICIES = ACTION_POLICIES[:3]


@dataclass(frozen=True)
class CausalAgeRiskModel:
    expected_squared_error: np.ndarray

    def __post_init__(self) -> None:
        table = self.expected_squared_error
        if (
            table.ndim != 2
            or table.shape[0] < 2
            or table.shape[1] < 3
            or not np.all(np.isfinite(table))
            or np.any(table < 0)
            or np.any(np.diff(table, axis=1) < -1.0e-15)
        ):
            raise ValueError("Indoor causal age-risk model is invalid")
        table.setflags(write=False)

    @property
    def node_count(self) -> int:
        return int(self.expected_squared_error.shape[0])

    @property
    def maximum_age(self) -> int:
        return int(self.expected_squared_error.shape[1] - 1)


@dataclass(frozen=True)
class CurrentVoiTrace:
    policy: str
    actions: np.ndarray
    active: np.ndarray
    sync_mask: np.ndarray
    q7_saturations: int
    role_replacements: int
    timer_elapsed_minislots: int
    timer_listening_node_minislots: int
    priority_saturations: int
    trace_sha256: str

    def __post_init__(self) -> None:
        arrays = (self.actions, self.active, self.sync_mask)
        if (
            self.policy not in ACTION_POLICIES
            or any(array.ndim != 2 for array in arrays)
            or any(array.shape != self.actions.shape for array in arrays)
            or any(array.dtype != np.bool_ for array in arrays)
            or not np.all(self.actions[0])
            or not np.all(self.active[0])
            or np.any(self.actions[1:] & ~self.active[1:])
            or np.any(self.sync_mask & ~self.active)
            or min(
                self.q7_saturations,
                self.role_replacements,
                self.timer_elapsed_minislots,
                self.timer_listening_node_minislots,
                self.priority_saturations,
            )
            < 0
            or self.trace_sha256 != _trace_sha_fields(self.policy, *arrays)
        ):
            raise ValueError("Indoor current-VoI trace is invalid")
        for array in arrays:
            array.setflags(write=False)


@dataclass(frozen=True)
class CurrentVoiDecode:
    summary: Mapping[str, object]
    pre_squared_error: np.ndarray
    post_squared_error: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.pre_squared_error.ndim != 2
            or self.post_squared_error.shape != self.pre_squared_error.shape
            or not np.all(np.isfinite(self.pre_squared_error))
            or not np.all(np.isfinite(self.post_squared_error))
        ):
            raise ValueError("Indoor current-VoI decode is invalid")
        self.pre_squared_error.setflags(write=False)
        self.post_squared_error.setflags(write=False)


def fit_causal_age_risk(
    values: np.ndarray,
    field: FieldModel,
    *,
    maximum_age: int,
) -> CausalAgeRiskModel:
    """Fit expected forecast error by node and report age on development rows."""

    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or source.shape[0] < maximum_age + 32
        or source.shape[1] != field.node_count
        or maximum_age < 2
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("Indoor causal age-risk fit input is invalid")
    table = np.zeros((field.node_count, maximum_age + 1), dtype=np.float64)
    for age in range(1, maximum_age + 1):
        forecast = field.mean + np.power(field.alpha, age) * (
            source[:-age] - field.mean
        )
        table[:, age] = np.mean((forecast - source[age:]) ** 2, axis=0)
    table = np.maximum.accumulate(table, axis=1)
    return CausalAgeRiskModel(table)


def _trace_sha_fields(policy: str, *arrays: np.ndarray) -> str:
    digest = hashlib.sha256(policy.encode("ascii"))
    for array in arrays:
        digest.update(np.packbits(array, axis=None).tobytes())
    return digest.hexdigest()


def _periodic_active(epoch: int, spec: ActiveRoleSpec) -> np.ndarray:
    start = (epoch * 5) % spec.node_count
    return np.asarray(
        [(start + offset) % spec.node_count for offset in range(spec.active_count)],
        dtype=np.int64,
    )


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
    updated_state = state + gain @ (observations - state[nodes])
    updated_covariance = covariance - gain @ covariance[nodes, :]
    updated_state[nodes] = observations
    return updated_state, (updated_covariance + updated_covariance.T) * 0.5


def _posterior_trace(
    covariance: np.ndarray,
    nodes: tuple[int, ...],
    measurement_variance: np.ndarray,
) -> float:
    selected = np.asarray(nodes, dtype=np.int64)
    innovation = covariance[np.ix_(selected, selected)] + np.diag(
        measurement_variance[selected]
    )
    gain = np.linalg.solve(innovation, covariance[selected, :]).T
    posterior = covariance - gain @ covariance[selected, :]
    return float(np.trace(posterior))


def exact_covariance_nodes(
    covariance: np.ndarray,
    measurement_variance: np.ndarray,
    candidates: np.ndarray,
    count: int,
) -> np.ndarray:
    roster = tuple(int(node) for node in candidates)
    if not 1 <= count < len(roster) or len(set(roster)) != len(roster):
        raise ValueError("Indoor exact covariance selection input is invalid")
    selected = min(
        combinations(roster, count),
        key=lambda nodes: (_posterior_trace(covariance, nodes, measurement_variance), nodes),
    )
    return np.asarray(selected, dtype=np.int64)


def build_current_voi_trace(
    actor_values: np.ndarray,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
    *,
    policy: str,
    age_risk: CausalAgeRiskModel | None = None,
) -> CurrentVoiTrace:
    """Build one fixed-role action trace at legal causal cuts."""

    source = np.asanyarray(actor_values)
    if (
        source.ndim != 2
        or source.shape[0] < 3
        or source.shape[1] != spec.node_count
        or model.field.node_count != spec.node_count
        or policy not in ACTION_POLICIES
        or not np.all(np.isfinite(source[0]))
        or (policy == "causal_age_risk") != (age_risk is not None)
        or (age_risk is not None and age_risk.node_count != spec.node_count)
    ):
        raise ValueError("Indoor current-VoI actor input is invalid")
    shape = source.shape
    actions = np.zeros(shape, dtype=np.bool_)
    active_mask = np.zeros(shape, dtype=np.bool_)
    sync_mask = np.zeros(shape, dtype=np.bool_)
    actions[0] = True
    active_mask[0] = True
    state = np.asarray(source[0], dtype=np.float64).copy()
    local = state.copy()
    covariance = model.field.initial_covariance.copy()
    active: np.ndarray | None = None
    previous_active: np.ndarray | None = None
    last_report = np.zeros(spec.node_count, dtype=np.int64)
    lagged_priority = np.zeros(spec.node_count, dtype=np.float64)
    periodic_cursor = replacements = q7_saturations = 0
    timer_elapsed = timer_listening = priority_saturations = 0
    shuffled_weight = model.priority_weight[np.roll(np.arange(spec.node_count), 1)]

    for step in range(1, len(source)):
        state = model.field.predict_mean(state)
        covariance = model.field.predict_covariance(covariance, diagonal=False)
        local = model.field.predict_mean(local)
        if (step - 1) % spec.epoch_steps == 0:
            epoch = (step - 1) // spec.epoch_steps
            active = _periodic_active(epoch, spec)
            if previous_active is not None:
                replacements += len(set(previous_active) ^ set(active)) // 2
            previous_active = active.copy()
            lagged_priority[active] = 0.0
            sync_mask[step, active] = True
            raw = (state[active] - model.field.mean[active]) / model.q7_scale[active]
            q7_saturations += int(np.sum(np.abs(raw) > 127.0))
            encoded = np.clip(np.rint(raw), -127, 127).astype(np.int8)
            local[active] = (
                model.field.mean[active]
                + encoded.astype(np.float64) * model.q7_scale[active]
            )
        assert active is not None
        active_mask[step, active] = True
        count = spec.reports_at(step)
        current_priority: np.ndarray | None = None
        if policy in LOCAL_PRIORITY_POLICIES:
            current = np.asarray(source[step, active], dtype=np.float64)
            if not np.all(np.isfinite(current)):
                raise ValueError("active node exposed a nonfinite current value")
            base = (current - local[active]) ** 2
            current_priority = base * model.priority_weight[active]
            if policy == "current_timer4":
                priority = current_priority
            elif policy == "lagged_timer4":
                priority = lagged_priority[active]
            else:
                priority = base * shuffled_weight[active]
            selection = select_priority_timer(
                active,
                priority,
                count,
                model.priority_codec,
                bits=4,
                node_count=spec.node_count,
            )
            chosen = selection.chosen
            positions = {int(node): index for index, node in enumerate(active)}
            observations = np.asarray([current[positions[int(node)]] for node in chosen])
            timer_elapsed += selection.elapsed_minislots
            timer_listening += selection.listening_node_minislots
            priority_saturations += selection.saturated_nodes
        elif policy == "exact_covariance":
            chosen = exact_covariance_nodes(
                covariance, model.field.measurement_variance, active, count
            )
            observations = np.asarray(source[step, chosen], dtype=np.float64)
        elif policy == "causal_age_risk":
            assert age_risk is not None
            ages = np.minimum(step - last_report[active], age_risk.maximum_age)
            scores = age_risk.expected_squared_error[active, ages]
            chosen = active[np.argsort(-scores, kind="stable")[:count]]
            observations = np.asarray(source[step, chosen], dtype=np.float64)
        elif policy == "oldest":
            chosen = np.asarray(
                sorted(active, key=lambda node: (-(step - last_report[node]), node))[:count],
                dtype=np.int64,
            )
            observations = np.asarray(source[step, chosen], dtype=np.float64)
        else:
            ordered = np.roll(active, -(periodic_cursor % len(active)))
            chosen = ordered[:count]
            periodic_cursor = (periodic_cursor + count) % len(active)
            observations = np.asarray(source[step, chosen], dtype=np.float64)
        if not np.all(np.isfinite(observations)):
            raise ValueError("scheduled node exposed a nonfinite current value")
        actions[step, chosen] = True
        state, covariance = _kalman_update(
            state, covariance, chosen, observations, model.field
        )
        if current_priority is not None:
            lagged_priority[active] = current_priority
        local[chosen] = observations
        last_report[chosen] = step

    trace_sha = _trace_sha_fields(policy, actions, active_mask, sync_mask)
    return CurrentVoiTrace(
        policy,
        actions,
        active_mask,
        sync_mask,
        q7_saturations,
        replacements,
        timer_elapsed,
        timer_listening,
        priority_saturations,
        trace_sha,
    )


def decode_current_voi_trace(
    truth: np.ndarray,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
    trace: CurrentVoiTrace,
    *,
    decoder: str,
    block_steps: int,
) -> CurrentVoiDecode:
    source = np.asarray(truth, dtype=np.float64)
    if (
        source.shape != trace.actions.shape
        or decoder not in DECODERS
        or block_steps < 1
        or not np.all(np.isfinite(source))
        or np.any(trace.active[1:].sum(axis=1) != spec.active_count)
        or any(
            int(trace.actions[step].sum()) != spec.reports_at(step)
            for step in range(1, len(source))
        )
    ):
        raise ValueError("Indoor current-VoI decode input is invalid")
    diagonal = decoder == "diagonal"
    state = source[0].copy()
    covariance = model.field.initial_covariance.copy()
    if diagonal:
        covariance = np.diag(np.diag(covariance))
    shape = (len(source) - 1, spec.node_count)
    pre = np.empty(shape, dtype=np.float64)
    post = np.empty(shape, dtype=np.float64)
    for step in range(1, len(source)):
        state = model.field.predict_mean(state)
        covariance = model.field.predict_covariance(covariance, diagonal=diagonal)
        pre[step - 1] = (state - source[step]) ** 2
        nodes = np.flatnonzero(trace.actions[step])
        state, covariance = _kalman_update(
            state, covariance, nodes, source[step, nodes], model.field
        )
        post[step - 1] = (state - source[step]) ** 2
    local_priority = trace.policy in LOCAL_PRIORITY_POLICIES
    reports = int(trace.actions[1:].sum())
    summary: dict[str, object] = {
        "policy": trace.policy,
        "decoder": decoder,
        "trace_sha256": trace.trace_sha256,
        "post_sse": float(post.sum()),
        "post_n": int(post.size),
        "post_mse": float(post.mean()),
        "post_rmse_c": float(math.sqrt(post.mean())),
        "pre_sse": float(pre.sum()),
        "pre_n": int(pre.size),
        "pre_mse": float(pre.mean()),
        "pre_rmse_c": float(math.sqrt(pre.mean())),
        "reports": reports,
        "padded_sensing_node_bins": int(trace.active[1:].sum()),
        "minimum_sensing_node_bins": (
            int(trace.active[1:].sum()) if local_priority else reports
        ),
        "q7_saturations": trace.q7_saturations,
        "role_replacements": trace.role_replacements,
        "timer_elapsed_minislots": trace.timer_elapsed_minislots,
        "timer_listening_node_minislots": trace.timer_listening_node_minislots,
        "priority_saturations": trace.priority_saturations,
        "node_report_counts": trace.actions[1:].sum(axis=0).astype(int).tolist(),
        "post_node_sse": post.sum(axis=0).tolist(),
        "pre_node_sse": pre.sum(axis=0).tolist(),
        "post_blocks": _blocks(post, block_steps),
        "pre_blocks": _blocks(pre, block_steps),
    }
    return CurrentVoiDecode(summary, pre, post)


def _blocks(squared: np.ndarray, block_steps: int) -> list[dict[str, float | int]]:
    return [
        {"sse": float(squared[start : start + block_steps].sum()),
         "n": int(squared[start : start + block_steps].size)}
        for start in range(0, len(squared), block_steps)
    ]


def _paired_interval(
    candidate_blocks: list[dict[str, float | int]],
    reference_blocks: list[dict[str, float | int]],
) -> list[float]:
    if len(candidate_blocks) != len(reference_blocks) or len(candidate_blocks) < 8:
        raise ValueError("Indoor current-VoI paired block roster is invalid")
    generator = np.random.default_rng(2026090403)
    samples = np.empty(4000, dtype=np.float64)
    for row, roster in enumerate(
        generator.integers(0, len(candidate_blocks), size=(4000, len(candidate_blocks)))
    ):
        candidate = sum(float(candidate_blocks[index]["sse"]) for index in roster)
        reference = sum(float(reference_blocks[index]["sse"]) for index in roster)
        samples[row] = 1.0 - candidate / reference
    return [float(value) for value in np.quantile(samples, (0.025, 0.975))]


def compare_current_voi(
    candidate: CurrentVoiDecode,
    reference: CurrentVoiDecode,
    candidate_trace: CurrentVoiTrace,
    reference_trace: CurrentVoiTrace,
) -> dict[str, object]:
    if (
        candidate.pre_squared_error.shape != reference.pre_squared_error.shape
        or candidate_trace.actions.shape != reference_trace.actions.shape
        or candidate.summary["decoder"] != reference.summary["decoder"]
    ):
        raise ValueError("Indoor current-VoI comparison input is invalid")
    masks = {
        "both_report": candidate_trace.actions[1:] & reference_trace.actions[1:],
        "candidate_only": candidate_trace.actions[1:] & ~reference_trace.actions[1:],
        "reference_only": ~candidate_trace.actions[1:] & reference_trace.actions[1:],
        "neither": ~candidate_trace.actions[1:] & ~reference_trace.actions[1:],
    }
    decomposition = {}
    for name, mask in masks.items():
        decomposition[name] = {
            "n": int(mask.sum()),
            "candidate_sse": float(candidate.post_squared_error[mask].sum()),
            "reference_sse": float(reference.post_squared_error[mask].sum()),
        }
    post_candidate = float(candidate.summary["post_mse"])
    post_reference = float(reference.summary["post_mse"])
    pre_candidate = float(candidate.summary["pre_mse"])
    pre_reference = float(reference.summary["pre_mse"])
    candidate_blocks = candidate.summary["post_blocks"]
    reference_blocks = reference.summary["post_blocks"]
    if not isinstance(candidate_blocks, list) or not isinstance(reference_blocks, list):
        raise ValueError("Indoor current-VoI block rows are invalid")
    daily_gains = [
        1.0 - float(left["sse"]) / float(right["sse"])
        for left, right in zip(candidate_blocks, reference_blocks, strict=True)
    ]
    node_candidate = np.asarray(candidate.summary["post_node_sse"], dtype=np.float64)
    node_reference = np.asarray(reference.summary["post_node_sse"], dtype=np.float64)
    total_improvement = float(reference.post_squared_error.sum() - candidate.post_squared_error.sum())
    neither_improvement = (
        decomposition["neither"]["reference_sse"]
        - decomposition["neither"]["candidate_sse"]
    )
    return {
        "candidate": candidate_trace.policy,
        "reference": reference_trace.policy,
        "decoder": candidate.summary["decoder"],
        "post_gain": 1.0 - post_candidate / post_reference,
        "pre_gain": 1.0 - pre_candidate / pre_reference,
        "post_absolute_rmse_improvement_c": math.sqrt(post_reference)
        - math.sqrt(post_candidate),
        "pre_absolute_rmse_improvement_c": math.sqrt(pre_reference)
        - math.sqrt(pre_candidate),
        "paired_daily_gain_interval_95": _paired_interval(
            candidate_blocks, reference_blocks
        ),
        "positive_day_blocks": int(np.sum(np.asarray(daily_gains) > 0)),
        "day_blocks": len(daily_gains),
        "positive_nodes": int(np.sum(node_candidate < node_reference)),
        "node_count": len(node_candidate),
        "action_overlap": int(
            np.sum(candidate_trace.actions[1:] & reference_trace.actions[1:])
        ),
        "decomposition": decomposition,
        "neither_fraction_of_total_sse_improvement": (
            neither_improvement / total_improvement if total_improvement > 0 else None
        ),
    }


__all__ = [
    "ACTION_POLICIES",
    "DECODERS",
    "CausalAgeRiskModel",
    "CurrentVoiDecode",
    "CurrentVoiTrace",
    "build_current_voi_trace",
    "compare_current_voi",
    "decode_current_voi_trace",
    "exact_covariance_nodes",
    "fit_causal_age_risk",
]
