"""Hybrid periodic/event active sensing for the Beijing PM2.5 task.

The legal local-burst policies decide the current sensing roster before reading
the current sample.  A report-worthy local sample can keep only that same node
awake beginning at the next hourly cut.  Sentinel wake policies are retained as
diagnostic ceilings because Beijing contains neither a peer radio graph nor a
paid wake-control trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
from itertools import combinations
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import SharedTrigger
from autorole.data.beijing_pm25_active_access import (
    AccessCondition,
    ActiveStep,
    run_active_access_arm,
)
from autorole.data.beijing_pm25_event import interval_indices
from autorole.data.beijing_pm25_state_space import ForecastModel


HYBRID_POLICIES = (
    "local_burst1",
    "local_burst2",
    "sentinel3_next1",
    "sentinel3_samecut1",
)


@dataclass(frozen=True)
class SensingGraph:
    neighborhoods: tuple[tuple[int, ...], ...]
    sentinels: tuple[int, ...]
    correlations: tuple[tuple[float, ...], ...]
    fit_pairs: int
    sha256: str

    def __post_init__(self) -> None:
        nodes = set(range(12))
        if (
            len(self.neighborhoods) != 12
            or len(self.correlations) != 12
            or len(self.sentinels) != 3
            or len(set(self.sentinels)) != 3
            or not set(self.sentinels) <= nodes
            or self.fit_pairs <= 0
        ):
            raise ValueError("invalid Beijing sensing graph")
        for node, neighborhood in enumerate(self.neighborhoods):
            if node not in neighborhood or len(neighborhood) != 6 or not set(neighborhood) <= nodes:
                raise ValueError("sensing neighborhoods must contain self plus five peers")
        if set().union(*(set(self.neighborhoods[node]) for node in self.sentinels)) != nodes:
            raise ValueError("sentinel neighborhoods must cover the full station roster")


@dataclass(frozen=True)
class HybridActionTrace:
    policy: str
    kind: str
    threshold_scale: float
    steps: tuple[ActiveStep, ...]
    action_sha256: str
    graph_sha256: str
    wake_trigger_count: int
    wake_target_count: int
    admission_eligible: bool
    information_timing: str
    wake_control_accounted: bool

    def __post_init__(self) -> None:
        if (
            self.policy not in HYBRID_POLICIES
            or self.kind != "event"
            or not math.isfinite(self.threshold_scale)
            or self.threshold_scale <= 0
            or len(self.steps) < 2
            or self.wake_trigger_count < 0
            or self.wake_target_count < 0
        ):
            raise ValueError("invalid Beijing hybrid action trace")
        local = self.policy.startswith("local_burst")
        if self.admission_eligible != local or self.wake_control_accounted != local:
            raise ValueError("only message-free local-burst actions are admission eligible")


@dataclass(frozen=True)
class HybridThresholdCalibration:
    policy: str
    scale: float
    target_measurements: int
    achieved_measurements: int
    absolute_slack: int
    grid: tuple[float, ...]


def _graph_digest(
    neighborhoods: Sequence[Sequence[int]], sentinels: Sequence[int],
    correlations: np.ndarray, fit_pairs: int,
) -> str:
    payload = {
        "schema": "autorole.beijing_pm25.sensing_graph.v1",
        "neighborhoods": [list(row) for row in neighborhoods],
        "sentinels": list(sentinels),
        "correlations": np.round(correlations, 12).tolist(),
        "fit_pairs": fit_pairs,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def fit_residual_sensing_graph(
    trace: BeijingPM25Trace,
    model: ForecastModel,
    start: datetime,
    stop: datetime,
    *,
    neighborhood_size: int = 6,
    sentinel_count: int = 3,
) -> SensingGraph:
    """Fit a statistical G_sense; it is explicitly not a radio topology."""

    if neighborhood_size != 6 or sentinel_count != 3:
        raise ValueError("the bounded Beijing graph requires three sentinels and six-node covers")
    indices = interval_indices(trace, start, stop)
    residuals = []
    for left, right in zip(indices, indices[1:]):
        if (trace.timestamps[right] - trace.timestamps[left]).total_seconds() != 3600:
            raise ValueError("Beijing sensing-graph fit must be hourly and contiguous")
        common = trace.observed[left] & trace.observed[right]
        row = np.full(12, np.nan)
        row[common] = trace.values[right, common] - (
            trace.values[left, common] * model.diagonal_weights[common]
            + model.diagonal_bias[common]
        )
        residuals.append(row)
    matrix = np.asarray(residuals)
    correlations = np.eye(12)
    minimum_pairs = len(matrix)
    for left in range(12):
        for right in range(left + 1, 12):
            common = np.isfinite(matrix[:, left]) & np.isfinite(matrix[:, right])
            count = int(common.sum())
            if count < 32:
                raise ValueError("too few paired residuals for the Beijing sensing graph")
            value = float(np.corrcoef(matrix[common, left], matrix[common, right])[0, 1])
            if not math.isfinite(value):
                raise ValueError("non-finite Beijing residual correlation")
            correlations[left, right] = correlations[right, left] = abs(value)
            minimum_pairs = min(minimum_pairs, count)
    neighborhoods = tuple(
        tuple(sorted(sorted(
            range(12), key=lambda peer: (-correlations[node, peer], peer),
        )[:neighborhood_size]))
        for node in range(12)
    )
    candidates = []
    for sentinels in combinations(range(12), 3):
        covered = set().union(*(set(neighborhoods[node]) for node in sentinels))
        score = sum(max(correlations[node, sentinel] for sentinel in sentinels) for node in range(12))
        candidates.append((len(covered), score, tuple(-node for node in sentinels), sentinels))
    _, _, _, sentinels = max(candidates)
    digest = _graph_digest(neighborhoods, sentinels, correlations, minimum_pairs)
    frozen_correlations = tuple(tuple(float(value) for value in row) for row in correlations)
    return SensingGraph(neighborhoods, sentinels, frozen_correlations, minimum_pairs, digest)


def _digest(
    policy: str, scale: float, graph: SensingGraph, steps: Sequence[ActiveStep],
) -> str:
    payload = {
        "schema": "autorole.beijing_pm25.hybrid_action.v1",
        "policy": policy,
        "threshold_scale": scale,
        "graph_sha256": graph.sha256,
        "steps": [step.__dict__ for step in steps],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _event_partition(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    current_index: int,
    active: Sequence[int],
    cache: np.ndarray,
    threshold: float,
    *,
    bootstrap: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    observed, current = trace.observed[current_index], trace.values[current_index]
    available = tuple(node for node in active if observed[node])
    statuses = tuple(node for node in active if not observed[node])
    measurements, silent = [], []
    for node in available:
        if bootstrap or not math.isfinite(cache[node]):
            measurements.append(node)
            continue
        center = cache[node] * trigger.weight + trigger.bias
        score = (current[node] - center) ** 2 / trigger.residual_variance
        (measurements if score >= threshold else silent).append(node)
    return tuple(measurements), statuses, tuple(silent)


def freeze_hybrid_actions(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    graph: SensingGraph,
    start: datetime,
    stop: datetime,
    *,
    policy: str,
    threshold_scale: float,
) -> HybridActionTrace:
    """Freeze a hybrid trace while enforcing the declared current-information cut."""

    if policy not in HYBRID_POLICIES or threshold_scale <= 0:
        raise ValueError("invalid Beijing hybrid policy or threshold")
    indices = interval_indices(trace, start, stop)
    threshold = trigger.thresholds[0.25] * threshold_scale
    cache = np.full(12, np.nan)
    lease = np.zeros(12, dtype=np.int64)
    prior_sentinel_alerts: set[int] = set()
    rows: list[ActiveStep] = []
    wake_trigger_count = wake_target_count = 0
    local_dwell = 1 if policy == "local_burst1" else 2
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        if position == 0:
            active = tuple(range(12))
        elif policy.startswith("local_burst"):
            scheduled = {node for node in range(12) if (position + node) % 4 == 0}
            active = tuple(sorted(scheduled | {int(node) for node in np.flatnonzero(lease > 0)}))
        elif policy == "sentinel3_next1":
            wake = set().union(*(
                set(graph.neighborhoods[node]) for node in prior_sentinel_alerts
            )) if prior_sentinel_alerts else set()
            active = tuple(sorted(set(graph.sentinels) | wake))
        else:
            # Sentinels are always awake.  This diagnostic lets their current sample
            # change the same-cut peer roster and is therefore admission-ineligible.
            sentinel_measurements, _, _ = _event_partition(
                trace, trigger, int(current_index), graph.sentinels, cache, threshold,
                bootstrap=position == 0,
            )
            alerts = set(sentinel_measurements) & set(graph.sentinels)
            wake = set().union(*(set(graph.neighborhoods[node]) for node in alerts)) if alerts else set()
            active = tuple(range(12)) if position == 0 else tuple(
                sorted(set(graph.sentinels) | wake)
            )
        measurements, statuses, silent = _event_partition(
            trace, trigger, int(current_index), active, cache, threshold,
            bootstrap=position == 0,
        )
        rows.append(ActiveStep(
            position, int(current_index), int(target_index), active,
            measurements, statuses, silent, False,
        ))
        current = trace.values[current_index]
        if measurements:
            selected = np.asarray(measurements, dtype=np.int64)
            cache[selected] = current[selected]
        if policy.startswith("local_burst"):
            lease = np.maximum(lease - 1, 0)
            for node in measurements:
                lease[node] = max(lease[node], local_dwell)
        else:
            sentinel_alerts = set(measurements) & set(graph.sentinels)
            wake_trigger_count += len(sentinel_alerts)
            wake_target_count += len(set().union(*(
                set(graph.neighborhoods[node]) - set(graph.sentinels)
                for node in sentinel_alerts
            ))) if sentinel_alerts else 0
            prior_sentinel_alerts = sentinel_alerts
    frozen = tuple(rows)
    local = policy.startswith("local_burst")
    timing = "next_cut_local_state" if local else (
        "next_cut_unpaid_wake_control" if policy == "sentinel3_next1"
        else "same_cut_unpaid_wake_control"
    )
    return HybridActionTrace(
        policy, "event", float(threshold_scale), frozen,
        _digest(policy, float(threshold_scale), graph, frozen), graph.sha256,
        wake_trigger_count, wake_target_count, local, timing, local,
    )


def fit_hybrid_threshold(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    graph: SensingGraph,
    start: datetime,
    stop: datetime,
    *,
    policy: str,
    target_measurements: int,
    grid: Sequence[float],
) -> HybridThresholdCalibration:
    values = tuple(sorted(set(float(value) for value in grid)))
    if not values or values[0] <= 0 or not all(math.isfinite(value) for value in values):
        raise ValueError("hybrid threshold grid must be finite and positive")
    choices = []
    for scale in values:
        trace_row = freeze_hybrid_actions(
            trace, trigger, graph, start, stop, policy=policy, threshold_scale=scale,
        )
        count = sum(len(step.measurements) for step in trace_row.steps)
        choices.append((abs(count - target_measurements), count > target_measurements, scale, count))
    slack, _, scale, achieved = min(choices)
    return HybridThresholdCalibration(
        policy, scale, target_measurements, achieved, slack, values,
    )


def run_hybrid_arm(
    trace: BeijingPM25Trace,
    model: ForecastModel,
    trigger: SharedTrigger,
    actions: HybridActionTrace,
    condition: AccessCondition,
    *,
    transport_seed: int,
    outcome_namespace: str,
) -> tuple[dict[str, object], list[float]]:
    row, days = run_active_access_arm(
        trace, model, trigger, actions, condition, "naive_silence",
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
    )
    row.update({
        "hybrid_policy": actions.policy,
        "sensing_graph_sha256": actions.graph_sha256,
        "wake_trigger_count": actions.wake_trigger_count,
        "wake_target_count": actions.wake_target_count,
        "information_timing": actions.information_timing,
        "wake_control_accounted": actions.wake_control_accounted,
        "admission_eligible": bool(row["admission_eligible"]) and actions.admission_eligible,
    })
    return row, days


__all__ = [
    "HYBRID_POLICIES", "HybridActionTrace", "HybridThresholdCalibration", "SensingGraph",
    "fit_hybrid_threshold", "fit_residual_sensing_graph", "freeze_hybrid_actions",
    "run_hybrid_arm",
]
