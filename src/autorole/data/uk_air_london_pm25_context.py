"""Causal next-cut context mechanisms for UK-AIR London PM2.5."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from autorole.data.indoor_spatial_patterns_context_transfer import (
    AGE_CAP,
    CONTEXT_GROUPS,
    FEATURE_INDICES,
    RUN_CAP,
    ContextModel,
)
from autorole.data.indoor_spatial_patterns_reporting import FieldModel


POLICIES = (
    "periodic_event_no_burst",
    "fixed_burst1",
    *CONTEXT_GROUPS,
    "scheduled_periodic1",
    "scheduled_oldest1",
    "scheduled_covariance1",
)
FRONTIER_SCHEDULES = (
    "scheduled_fit_sensing_periodic",
    "scheduled_fit_sensing_covariance",
)
CONTEXT_DERIVED_POLICIES = ("portable_report_all_sensed",)
ALL_POLICIES = (*POLICIES, *FRONTIER_SCHEDULES, *CONTEXT_DERIVED_POLICIES)
DECODERS = ("full", "diagonal")


@dataclass(frozen=True)
class UKAirActionTrace:
    policy: str
    reports: np.ndarray
    sensing_requested: np.ndarray
    threshold: float | None
    context_model_sha256: str | None
    context_cutoff: float | None
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.policy not in ALL_POLICIES
            or self.reports.ndim != 2
            or self.sensing_requested.shape != self.reports.shape
            or self.reports.dtype != np.bool_
            or self.sensing_requested.dtype != np.bool_
            or not np.all(self.sensing_requested[0])
            or np.any(self.reports & ~self.sensing_requested)
            or self.action_sha256 != _trace_sha(
                self.policy,
                self.reports,
                self.sensing_requested,
                self.threshold,
                self.context_model_sha256,
                self.context_cutoff,
            )
        ):
            raise ValueError("invalid UK-AIR action trace")
        is_schedule = self.policy.startswith("scheduled_")
        is_context = self.policy in (*CONTEXT_GROUPS, *CONTEXT_DERIVED_POLICIES)
        if is_schedule != (self.threshold is None) or is_context != (
            self.context_model_sha256 is not None and self.context_cutoff is not None
        ):
            raise ValueError("UK-AIR trace parameters do not match its policy")
        self.reports.setflags(write=False)
        self.sensing_requested.setflags(write=False)


@dataclass(frozen=True)
class UKAirDecode:
    summary: Mapping[str, object]
    post_squared_error: np.ndarray
    pre_squared_error: np.ndarray
    post_predictions: np.ndarray
    pre_predictions: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.post_squared_error.shape != self.pre_squared_error.shape
            or self.post_predictions.shape != self.post_squared_error.shape
            or self.pre_predictions.shape != self.post_squared_error.shape
            or not np.all(np.isfinite(self.post_predictions))
            or not np.all(np.isfinite(self.pre_predictions))
        ):
            raise ValueError("UK-AIR decode error arrays differ")
        for array in (
            self.post_squared_error,
            self.pre_squared_error,
            self.post_predictions,
            self.pre_predictions,
        ):
            array.setflags(write=False)
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))


def _trace_sha(
    policy: str,
    reports: np.ndarray,
    sensing: np.ndarray,
    threshold: float | None,
    model_sha: str | None,
    cutoff: float | None,
) -> str:
    payload = {
        "schema": "autorole.uk_air_london_pm25.context_action.v1",
        "policy": policy,
        "threshold": threshold,
        "context_model_sha256": model_sha,
        "context_cutoff": cutoff,
        "reports": hashlib.sha256(np.packbits(reports, axis=None).tobytes()).hexdigest(),
        "sensing": hashlib.sha256(np.packbits(sensing, axis=None).tobytes()).hexdigest(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _calendar(moment: datetime) -> tuple[float, ...]:
    seconds = moment.hour * 3600 + moment.minute * 60 + moment.second
    day = moment.timetuple().tm_yday - 1
    return (
        math.sin(2 * math.pi * seconds / 86400),
        math.cos(2 * math.pi * seconds / 86400),
        math.sin(2 * math.pi * day / 365.25),
        math.cos(2 * math.pi * day / 365.25),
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
    timestamp: datetime,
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
            *_calendar(timestamp),
        ),
        dtype=np.float64,
    )


def _event_trace(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps: Sequence[datetime],
    field: FieldModel,
    threshold: float,
    policy: str,
    model: ContextModel | None,
    cutoff: float | None,
    *,
    collect_group: str | None = None,
) -> tuple[UKAirActionTrace, np.ndarray, tuple[tuple[int, int], ...]]:
    source, mask = np.asarray(values), np.asarray(observed)
    if (
        source.ndim != 2
        or source.shape != mask.shape
        or source.shape[1] != field.node_count
        or len(timestamps) != len(source)
        or len(source) < 3
        or not math.isfinite(threshold)
        or threshold <= 0
        or policy not in POLICIES[:4]
        or (policy in CONTEXT_GROUPS) != (model is not None and cutoff is not None)
        or (model is not None and model.group != policy)
        or collect_group not in (*CONTEXT_GROUPS, None)
    ):
        raise ValueError("invalid UK-AIR event-trace input")
    reports = np.zeros(source.shape, dtype=np.bool_)
    sensing = np.zeros(source.shape, dtype=np.bool_)
    sensing[0] = True
    reports[0] = mask[0]
    known = mask[0].copy()
    cache = np.where(known, source[0], field.mean).astype(np.float64)
    last_report = np.zeros(field.node_count, dtype=np.int64)
    lease = np.zeros(field.node_count, dtype=np.int64)
    report_run = mask[0].astype(np.int64)
    nonreport_age = np.zeros(field.node_count, dtype=np.int64)
    records: list[np.ndarray] = []
    positions: list[tuple[int, int]] = []
    for step in range(1, len(source)):
        requested = np.zeros(field.node_count, dtype=np.bool_)
        requested[(step - 1) % field.node_count] = True
        requested |= lease > 0
        sensing[step] = requested
        ages = step - last_report
        centers = field.local_center(cache, ages)
        variances = field.local_forecast_variance(ages)
        chosen: list[int] = []
        rows: dict[int, np.ndarray] = {}
        for node in np.flatnonzero(requested & mask[step]):
            score = (
                threshold * 4
                if not known[node]
                else (source[step, node] - centers[node]) ** 2 / variances[node]
            )
            if known[node] and score < threshold:
                continue
            chosen.append(int(node))
            rows[int(node)] = _features(
                int(node), float(source[step, node]), float(centers[node]),
                float(cache[node]), float(score), threshold, report_run,
                nonreport_age, timestamps[step], field,
            )
        reports[step, chosen] = True
        lease = np.maximum(lease - 1, 0)
        if policy == "fixed_burst1":
            lease[chosen] = 1
        elif policy in CONTEXT_GROUPS:
            assert model is not None and cutoff is not None
            for node in chosen:
                group_row = rows[node][list(FEATURE_INDICES[policy])]
                if model.score(group_row) >= cutoff:
                    lease[node] = 1
        nonreport_age = np.minimum(nonreport_age + 1, AGE_CAP)
        report_run[~reports[step]] = 0
        for node in chosen:
            if collect_group is not None:
                records.append(rows[node][list(FEATURE_INDICES[collect_group])])
                positions.append((step, node))
            report_run[node] += 1
            nonreport_age[node] = 0
            cache[node] = source[step, node]
            last_report[node] = step
            known[node] = True
    trace = UKAirActionTrace(
        policy, reports, sensing, threshold,
        None if model is None else model.sha256, cutoff,
        _trace_sha(
            policy, reports, sensing, threshold,
            None if model is None else model.sha256, cutoff,
        ),
    )
    width = len(FEATURE_INDICES.get(collect_group or "", ()))
    features = (
        np.asarray(records, dtype=np.float64).reshape((-1, width))
        if width else np.empty((0, 0), dtype=np.float64)
    )
    return trace, features, tuple(positions)


def build_event_trace(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps: Sequence[datetime],
    field: FieldModel,
    threshold: float,
    *,
    policy: str,
    model: ContextModel | None = None,
    cutoff: float | None = None,
) -> UKAirActionTrace:
    return _event_trace(
        values, observed, timestamps, field, threshold, policy, model, cutoff
    )[0]


def _covariance_update(covariance: np.ndarray, node: int, field: FieldModel) -> np.ndarray:
    column = covariance[:, node]
    result = covariance - np.outer(column, column) / (
        covariance[node, node] + field.measurement_variance[node]
    )
    return (result + result.T) / 2


def build_scheduled_trace(
    observed: np.ndarray, field: FieldModel, *, policy: str
) -> UKAirActionTrace:
    mask = np.asarray(observed, dtype=np.bool_)
    if mask.ndim != 2 or mask.shape[1] != field.node_count or policy not in POLICIES[4:]:
        raise ValueError("invalid UK-AIR scheduled trace input")
    sensing = np.zeros(mask.shape, dtype=np.bool_)
    reports = np.zeros(mask.shape, dtype=np.bool_)
    sensing[0], reports[0] = True, mask[0]
    last = np.zeros(field.node_count, dtype=np.int64)
    covariance = field.initial_covariance.copy()
    for node in np.flatnonzero(reports[0]):
        covariance = _covariance_update(covariance, int(node), field)
    for step in range(1, len(mask)):
        covariance = field.predict_covariance(covariance, diagonal=False)
        if policy == "scheduled_periodic1":
            node = (step - 1) % field.node_count
        elif policy == "scheduled_oldest1":
            node = min(range(field.node_count), key=lambda item: (last[item], item))
        else:
            node = min(
                range(field.node_count),
                key=lambda item: (
                    float(np.trace(_covariance_update(covariance, item, field))), item
                ),
            )
        sensing[step, node] = True
        if mask[step, node]:
            reports[step, node] = True
            last[node] = step
            covariance = _covariance_update(covariance, node, field)
    return UKAirActionTrace(
        policy, reports, sensing, None, None, None,
        _trace_sha(policy, reports, sensing, None, None, None),
    )


def _kalman_update(
    state: np.ndarray, covariance: np.ndarray, nodes: np.ndarray,
    observations: np.ndarray, field: FieldModel,
) -> tuple[np.ndarray, np.ndarray]:
    innovation = covariance[np.ix_(nodes, nodes)] + np.diag(field.measurement_variance[nodes])
    gain = np.linalg.solve(innovation, covariance[nodes, :]).T
    state = state + gain @ (observations - state[nodes])
    covariance = covariance - gain @ covariance[nodes, :]
    state[nodes] = observations
    return state, (covariance + covariance.T) / 2


def decode_trace(
    truth: np.ndarray,
    observed: np.ndarray,
    field: FieldModel,
    trace: UKAirActionTrace,
    *,
    decoder: str,
    block_steps: int = 24,
) -> UKAirDecode:
    source, mask = np.asarray(truth), np.asarray(observed)
    if (
        source.shape != trace.reports.shape
        or mask.shape != source.shape
        or decoder not in DECODERS
        or block_steps < 1
        or np.any(mask & ~np.isfinite(source))
        or np.any(trace.reports & ~mask)
    ):
        raise ValueError("invalid UK-AIR decoder input")
    diagonal = decoder == "diagonal"
    state = field.mean.copy()
    covariance = (
        np.diag(np.diag(field.initial_covariance))
        if diagonal else field.initial_covariance.copy()
    )
    pre = np.full((len(source) - 1, field.node_count), np.nan)
    post = np.full_like(pre, np.nan)
    pre_predictions = np.empty_like(pre)
    post_predictions = np.empty_like(pre)
    for step in range(len(source)):
        if step:
            state = field.predict_mean(state)
            covariance = field.predict_covariance(covariance, diagonal=diagonal)
            pre_predictions[step - 1] = state
            pre[step - 1, mask[step]] = (state[mask[step]] - source[step, mask[step]]) ** 2
        nodes = np.flatnonzero(trace.reports[step])
        if len(nodes):
            state, covariance = _kalman_update(
                state, covariance, nodes, source[step, nodes], field
            )
        if step:
            post_predictions[step - 1] = state
            post[step - 1, mask[step]] = (state[mask[step]] - source[step, mask[step]]) ** 2
    valid = mask[1:]
    report_mask = trace.reports[1:] & valid
    blocks = []
    for start in range(0, len(pre), block_steps):
        stop = min(start + block_steps, len(pre))
        block_valid = valid[start:stop]
        blocks.append({
            "post_sse": float(np.nansum(post[start:stop])),
            "pre_sse": float(np.nansum(pre[start:stop])),
            "n": int(block_valid.sum()),
        })
    n = int(valid.sum())
    post_sse, pre_sse = float(np.nansum(post)), float(np.nansum(pre))
    node_n = valid.sum(axis=0)
    summary: dict[str, object] = {
        "policy": trace.policy,
        "decoder": decoder,
        "action_sha256": trace.action_sha256,
        "post_mse": post_sse / n,
        "post_rmse_ug_m3": math.sqrt(post_sse / n),
        "pre_mse": pre_sse / n,
        "pre_rmse_ug_m3": math.sqrt(pre_sse / n),
        "post_sse": post_sse,
        "pre_sse": pre_sse,
        "n": n,
        "reports": int(trace.reports[1:].sum()),
        "sensing_requested": int(trace.sensing_requested[1:].sum()),
        "sensing_realized": int((trace.sensing_requested[1:] & valid).sum()),
        "report_fraction_of_observed": float(trace.reports[1:].sum() / n),
        "reported_n": int(report_mask.sum()),
        "unreported_n": int((valid & ~report_mask).sum()),
        "reported_post_sse": float(np.nansum(np.where(report_mask, post, np.nan))),
        "unreported_post_sse": float(np.nansum(np.where(valid & ~report_mask, post, np.nan))),
        "node_post_sse": np.nansum(post, axis=0).tolist(),
        "node_pre_sse": np.nansum(pre, axis=0).tolist(),
        "node_n": node_n.tolist(),
        "blocks": blocks,
    }
    return UKAirDecode(summary, post, pre, post_predictions, pre_predictions)


__all__ = [
    "ALL_POLICIES",
    "CONTEXT_DERIVED_POLICIES",
    "DECODERS",
    "FRONTIER_SCHEDULES",
    "POLICIES",
    "UKAirActionTrace",
    "UKAirDecode",
    "build_event_trace",
    "build_scheduled_trace",
    "decode_trace",
]
