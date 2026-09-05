"""Station-free persistence triggers for the consumed Indoor LAB1 campaigns.

This module transfers only the *meaning* of the Beijing portable state: event
severity and sign, report-run length, non-report age, current value, and the
last reported value.  Coefficients and cutoffs are fitted again on Sample00.
An action at ordinal ``t`` may only keep its own node awake at ``t + 1``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_patterns_reporting import FieldModel


CONTEXT_GROUPS = ("portable_local_state", "portable_plus_calendar")
ACTION_POLICIES = (
    "periodic_event_no_burst",
    "fixed_burst1",
    *CONTEXT_GROUPS,
    "scheduled_periodic2",
    "scheduled_oldest2",
    "scheduled_periodic3",
    "scheduled_oldest3",
)
DECODERS = ("full", "diagonal")
FEATURE_NAMES = (
    "log_event_severity",
    "signed_sqrt_event_severity",
    "prior_report_run",
    "intervening_nonreport_age",
    "current_normalized_value",
    "last_reported_normalized_value",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
)
FEATURE_INDICES = {
    "portable_local_state": tuple(range(6)),
    "portable_plus_calendar": tuple(range(10)),
}
RUN_CAP = 4
AGE_CAP = 24


@dataclass(frozen=True)
class ContextModel:
    group: str
    coefficients: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    fit_examples: int
    fit_positive_fraction: float
    fit_auc: float
    fit_brier: float
    sha256: str

    def __post_init__(self) -> None:
        width = len(FEATURE_INDICES.get(self.group, ()))
        numeric = self.coefficients + self.feature_mean + self.feature_scale
        if (
            self.group not in CONTEXT_GROUPS
            or len(self.coefficients) != width + 1
            or len(self.feature_mean) != width
            or len(self.feature_scale) != width
            or not all(math.isfinite(value) for value in numeric)
            or any(value <= 0 for value in self.feature_scale)
            or self.fit_examples < 100
            or not 0 < self.fit_positive_fraction < 1
            or not 0.5 <= self.fit_auc <= 1
            or not 0 <= self.fit_brier <= 1
            or len(self.sha256) != 64
        ):
            raise ValueError("invalid Indoor context model")

    def score(self, features: np.ndarray) -> float:
        row = np.asarray(features, dtype=np.float64)
        if row.shape != (len(self.feature_mean),) or not np.all(np.isfinite(row)):
            raise ValueError("invalid Indoor context feature row")
        normalized = (row - self.feature_mean) / self.feature_scale
        logit = self.coefficients[0] + float(
            np.dot(self.coefficients[1:], normalized)
        )
        return 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))


@dataclass(frozen=True)
class ContextTrace:
    policy: str
    actions: np.ndarray
    active: np.ndarray
    threshold: float | None
    context_model_sha256: str | None
    context_cutoff: float | None
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.policy not in ACTION_POLICIES
            or self.actions.ndim != 2
            or self.active.shape != self.actions.shape
            or self.actions.dtype != np.bool_
            or self.active.dtype != np.bool_
            or not np.all(self.actions[0])
            or not np.all(self.active[0])
            or np.any(self.actions & ~self.active)
            or (self.policy.startswith("scheduled_")) != (self.threshold is None)
            or (self.policy in CONTEXT_GROUPS)
            != (self.context_model_sha256 is not None)
            or (self.policy in CONTEXT_GROUPS) != (self.context_cutoff is not None)
            or self.action_sha256 != _trace_sha(
                self.policy,
                self.actions,
                self.active,
                self.threshold,
                self.context_model_sha256,
                self.context_cutoff,
            )
        ):
            raise ValueError("invalid Indoor context trace")
        self.actions.setflags(write=False)
        self.active.setflags(write=False)


@dataclass(frozen=True)
class ContextDecode:
    summary: Mapping[str, object]
    squared_error: np.ndarray

    def __post_init__(self) -> None:
        if self.squared_error.ndim != 2 or not np.all(np.isfinite(self.squared_error)):
            raise ValueError("invalid Indoor context decode")
        self.squared_error.setflags(write=False)
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))


def _trace_sha(
    policy: str,
    actions: np.ndarray,
    active: np.ndarray,
    threshold: float | None,
    model_sha: str | None,
    cutoff: float | None,
) -> str:
    payload = {
        "schema": "autorole.indoor_spatial.context_action.v1",
        "policy": policy,
        "threshold": threshold,
        "context_model_sha256": model_sha,
        "context_cutoff": cutoff,
        "actions": hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest(),
        "active": hashlib.sha256(np.packbits(active, axis=None).tobytes()).hexdigest(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _calendar(timestamp_us: int) -> tuple[float, ...]:
    moment = np.datetime64(int(timestamp_us), "us")
    day = moment.astype("datetime64[D]")
    year = day.astype("datetime64[Y]")
    seconds = int((moment - day) / np.timedelta64(1, "s"))
    day_of_year = int((day - year) / np.timedelta64(1, "D"))
    return (
        math.sin(2 * math.pi * seconds / 86400),
        math.cos(2 * math.pi * seconds / 86400),
        math.sin(2 * math.pi * day_of_year / 365.25),
        math.cos(2 * math.pi * day_of_year / 365.25),
    )


def _features(
    node: int,
    current: float,
    center: float,
    cache: float,
    score: float,
    threshold: float,
    report_run: np.ndarray,
    nonreport_age: np.ndarray,
    timestamp_us: int,
    field: FieldModel,
) -> np.ndarray:
    severity = max(score / threshold, 1.0)
    scale = math.sqrt(max(float(field.process_covariance[node, node]), 1.0e-12))
    return np.asarray(
        (
            math.log(severity),
            math.copysign(math.sqrt(severity), current - center),
            float(min(int(report_run[node]), RUN_CAP)),
            float(min(int(nonreport_age[node]), AGE_CAP)),
            (current - float(field.mean[node])) / scale,
            (cache - float(field.mean[node])) / scale,
            *_calendar(timestamp_us),
        ),
        dtype=np.float64,
    )


def _base_nodes(step: int, node_count: int) -> np.ndarray:
    return np.flatnonzero((np.arange(node_count) + step - 1) % 5 == 0)


def _event_trace(
    values: np.ndarray,
    timestamp_us: np.ndarray,
    field: FieldModel,
    threshold: float,
    policy: str,
    model: ContextModel | None,
    cutoff: float | None,
    *,
    collect_group: str | None = None,
) -> tuple[ContextTrace, np.ndarray, tuple[tuple[int, int], ...]]:
    source = np.asanyarray(values)
    times = np.asarray(timestamp_us)
    if (
        source.ndim != 2
        or len(source) < 3
        or source.shape[1] != field.node_count
        or times.shape != (len(source),)
        or np.any(np.diff(times) <= 0)
        or not math.isfinite(threshold)
        or threshold <= 0
        or policy not in ACTION_POLICIES[:4]
        or (policy in CONTEXT_GROUPS) != (model is not None and cutoff is not None)
        or (model is not None and model.group != policy)
        or collect_group not in (*CONTEXT_GROUPS, None)
        or not np.all(np.isfinite(source[0]))
    ):
        raise ValueError("invalid Indoor context action input")
    actions = np.zeros(source.shape, dtype=np.bool_)
    active = np.zeros(source.shape, dtype=np.bool_)
    actions[0] = active[0] = True
    cache = np.asarray(source[0], dtype=np.float64).copy()
    last_report = np.zeros(field.node_count, dtype=np.int64)
    lease = np.zeros(field.node_count, dtype=np.int64)
    report_run = np.ones(field.node_count, dtype=np.int64)
    nonreport_age = np.zeros(field.node_count, dtype=np.int64)
    records: list[np.ndarray] = []
    positions: list[tuple[int, int]] = []
    for step in range(1, len(source)):
        nodes = set(map(int, _base_nodes(step, field.node_count)))
        if policy != "periodic_event_no_burst":
            nodes.update(map(int, np.flatnonzero(lease > 0)))
        current_active = np.asarray(sorted(nodes), dtype=np.int64)
        active[step, current_active] = True
        ages = step - last_report
        centers = field.local_center(cache, ages)
        variances = field.local_forecast_variance(ages)
        chosen: list[int] = []
        rows: dict[int, np.ndarray] = {}
        for node in current_active:
            current = float(source[step, node])
            if not math.isfinite(current):
                raise ValueError("active node exposed a nonfinite current value")
            score = (current - float(centers[node])) ** 2 / float(variances[node])
            if score < threshold:
                continue
            chosen.append(int(node))
            full = _features(
                int(node), current, float(centers[node]), float(cache[node]),
                score, threshold, report_run, nonreport_age, int(times[step]), field,
            )
            group = collect_group or policy
            if group in CONTEXT_GROUPS:
                rows[int(node)] = full[list(FEATURE_INDICES[group])]
        actions[step, chosen] = True
        lease = np.maximum(lease - 1, 0)
        if policy == "fixed_burst1":
            lease[chosen] = 1
        elif policy in CONTEXT_GROUPS:
            assert model is not None and cutoff is not None
            for node in chosen:
                if model.score(rows[node]) >= cutoff:
                    lease[node] = 1
        nonreport_age = np.minimum(nonreport_age + 1, AGE_CAP)
        absent = set(range(field.node_count)) - set(chosen)
        if absent:
            report_run[list(absent)] = 0
        for node in chosen:
            if collect_group is not None:
                records.append(rows[node])
                positions.append((step, node))
            report_run[node] += 1
            nonreport_age[node] = 0
            cache[node] = float(source[step, node])
            last_report[node] = step
    trace = ContextTrace(
        policy,
        actions,
        active,
        threshold,
        None if model is None else model.sha256,
        cutoff,
        _trace_sha(
            policy, actions, active, threshold,
            None if model is None else model.sha256, cutoff,
        ),
    )
    width = len(FEATURE_INDICES.get(collect_group or "", ()))
    matrix = (
        np.asarray(records, dtype=np.float64).reshape((-1, width))
        if width else np.empty((0, 0), dtype=np.float64)
    )
    return trace, matrix, tuple(positions)


def build_event_context_trace(
    values: np.ndarray,
    timestamp_us: np.ndarray,
    field: FieldModel,
    threshold: float,
    *,
    policy: str,
    model: ContextModel | None = None,
    cutoff: float | None = None,
) -> ContextTrace:
    return _event_trace(
        values, timestamp_us, field, threshold, policy, model, cutoff
    )[0]


def build_scheduled_trace(values: np.ndarray, *, policy: str) -> ContextTrace:
    source = np.asarray(values)
    if (
        source.ndim != 2
        or len(source) < 3
        or policy not in ACTION_POLICIES[4:]
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("invalid Indoor scheduled context input")
    count = int(policy[-1])
    oldest = "oldest" in policy
    actions = np.zeros(source.shape, dtype=np.bool_)
    actions[0] = True
    cursor = 0
    last = np.zeros(source.shape[1], dtype=np.int64)
    for step in range(1, len(source)):
        if oldest:
            nodes = sorted(
                range(source.shape[1]), key=lambda node: (-(step - last[node]), node)
            )[:count]
        else:
            nodes = [(cursor + offset) % source.shape[1] for offset in range(count)]
            cursor = (cursor + count) % source.shape[1]
        actions[step, nodes] = True
        last[nodes] = step
    active = actions.copy()
    return ContextTrace(
        policy,
        actions,
        active,
        None,
        None,
        None,
        _trace_sha(policy, actions, active, None, None, None),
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
    state = state + gain @ (observations - state[nodes])
    covariance = covariance - gain @ covariance[nodes, :]
    state[nodes] = observations
    return state, (covariance + covariance.T) / 2


def decode_context_trace(
    truth: np.ndarray,
    field: FieldModel,
    trace: ContextTrace,
    *,
    decoder: str,
    block_steps: int,
) -> ContextDecode:
    source = np.asarray(truth, dtype=np.float64)
    if (
        source.shape != trace.actions.shape
        or decoder not in DECODERS
        or block_steps < 1
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("invalid Indoor context decoder input")
    diagonal = decoder == "diagonal"
    state = source[0].copy()
    covariance = field.initial_covariance.copy()
    if diagonal:
        covariance = np.diag(np.diag(covariance))
    squared = np.empty((len(source) - 1, field.node_count), dtype=np.float64)
    for step in range(1, len(source)):
        state = field.predict_mean(state)
        covariance = field.predict_covariance(covariance, diagonal=diagonal)
        nodes = np.flatnonzero(trace.actions[step])
        if len(nodes):
            state, covariance = _kalman_update(
                state, covariance, nodes, source[step, nodes], field
            )
        squared[step - 1] = (state - source[step]) ** 2
    blocks = [
        {
            "sse": float(squared[start : start + block_steps].sum()),
            "n": int(squared[start : start + block_steps].size),
        }
        for start in range(0, len(squared), block_steps)
    ]
    summary: dict[str, object] = {
        "policy": trace.policy,
        "decoder": decoder,
        "action_sha256": trace.action_sha256,
        "mse": float(squared.mean()),
        "rmse_c": float(math.sqrt(squared.mean())),
        "sse": float(squared.sum()),
        "n": int(squared.size),
        "reports": int(trace.actions[1:].sum()),
        "sensing_node_bins": int(trace.active[1:].sum()),
        "maximum_reports_per_step": int(trace.actions[1:].sum(axis=1).max()),
        "maximum_active_per_step": int(trace.active[1:].sum(axis=1).max()),
        "node_sse": squared.sum(axis=0).tolist(),
        "blocks": blocks,
    }
    return ContextDecode(summary, squared)


__all__ = [
    "ACTION_POLICIES",
    "CONTEXT_GROUPS",
    "DECODERS",
    "FEATURE_NAMES",
    "ContextDecode",
    "ContextModel",
    "ContextTrace",
    "build_event_context_trace",
    "build_scheduled_trace",
    "decode_context_trace",
]
