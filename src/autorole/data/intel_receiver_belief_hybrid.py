"""Fit-only hybrid of H12 local event reporting and receiver-risk belief."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Sequence

import numpy as np

from autorole.data.intel_event_attribution import ActionStep, ActionTrace, build_action_trace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import MaterialTolerance
from autorole.data.intel_receiver_belief import (
    BeliefAttempt,
    apply_unobserved_attempt,
    expected_receiver_age,
    initial_receiver_belief,
    receiver_material_score,
    trace_expected_work,
)


@dataclass(frozen=True)
class HybridReceiverCalibration:
    threshold: float
    base_heartbeat_max_age: int | None
    maximum_hypotheses: int
    target_network_reports: int
    achieved_network_reports: int
    target_expected_work: float
    achieved_expected_work: float
    safety_override_reports: int
    candidate_thresholds: int
    unique_action_traces: int
    fit_steps: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.threshold) or self.threshold < 0.0
            or (
                self.base_heartbeat_max_age is not None
                and (
                    type(self.base_heartbeat_max_age) is not int
                    or self.base_heartbeat_max_age < 2
                )
            )
            or self.maximum_hypotheses < 2
            or self.target_network_reports <= 0
            or not 0 < self.achieved_network_reports <= self.target_network_reports
            or self.target_expected_work <= 0.0
            or not 0.0 <= self.achieved_expected_work <= self.target_expected_work + 1e-9
            or not 0 <= self.safety_override_reports <= self.achieved_network_reports
            or self.candidate_thresholds < 3 or self.unique_action_traces < 1
            or self.fit_steps < 2 or len(self.action_sha256) != 64
        ):
            raise ValueError("Intel hybrid receiver calibration is invalid")


def _ordered(indices: Iterable[int], length: int) -> np.ndarray:
    rows = np.asarray(tuple(indices), dtype=np.int64)
    if (
        len(rows) < 3 or rows[0] < 0 or rows[-1] >= length
        or np.any(rows[1:] != rows[:-1] + 1)
    ):
        raise ValueError("Intel hybrid receiver interval must be contiguous")
    return rows


def _inputs(
    normalized: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    multipliers: Sequence[float],
    probabilities: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(normalized, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    price = np.asarray(tuple(multipliers), dtype=np.float64)
    delivery = np.asarray(tuple(probabilities), dtype=np.float64)
    if (
        values.ndim != 2 or mask.shape != values.shape
        or values.shape[1] != model.node_count
        or price.shape != (model.node_count,)
        or delivery.shape != (model.node_count,)
        or np.any(~np.isfinite(values[mask]))
        or np.any(~np.isfinite(price)) or np.any(price <= 0.0)
        or np.any(~np.isfinite(delivery))
        or np.any((delivery <= 0.0) | (delivery > 1.0))
    ):
        raise ValueError("Intel hybrid receiver inputs are invalid")
    return values, mask, price, delivery


def build_hybrid_receiver_action(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    *,
    event_threshold_multipliers: Sequence[float],
    delivery_probabilities: Sequence[float],
    threshold: float,
    maximum_hypotheses: int,
    base_heartbeat_max_age: int | None,
    local_sink_index: int,
) -> tuple[ActionTrace, int]:
    """Union a frozen local event base with a probabilistic risk override."""

    values, mask, price, delivery = _inputs(
        normalized, observed, model, event_threshold_multipliers,
        delivery_probabilities,
    )
    if (
        not isinstance(calibration, TriggerCalibration)
        or not isinstance(tolerance, MaterialTolerance)
        or not math.isfinite(threshold) or threshold < 0.0
        or type(maximum_hypotheses) is not int or maximum_hypotheses < 2
        or type(local_sink_index) is not int
        or not 0 <= local_sink_index < model.node_count
        or (
            base_heartbeat_max_age is not None
            and (
                type(base_heartbeat_max_age) is not int
                or base_heartbeat_max_age < 2
            )
        )
    ):
        raise ValueError("Intel hybrid receiver parameters are invalid")
    ordered = _ordered(indices, len(values))
    beliefs = [
        initial_receiver_belief("bounded_mixture", maximum_hypotheses)
        for _ in range(model.node_count)
    ]
    cache = np.full(model.node_count, np.nan, dtype=np.float64)
    last_attempt = np.full(model.node_count, -1, dtype=np.int64)
    steps = []
    digest = hashlib.sha256()
    reports = sensing = missing = first_reports = overrides = 0
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        missing += int((~current_mask).sum())
        if ordinal == 0:
            selected_mask = current_mask.copy()
            first_reports = int(selected_mask.sum())
        else:
            age = ordinal - last_attempt
            known = current_mask & np.isfinite(cache)
            center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
            event_score = np.full(model.node_count, np.inf)
            event_score[known] = (
                (values[current_step, known] - center[known]) ** 2
                / model.local_residual_variance
            )
            base = current_mask & (
                (~known)
                | (event_score >= calibration.thresholds[0.20] * price)
                | (
                    known & (age >= base_heartbeat_max_age)
                    if base_heartbeat_max_age is not None
                    else np.zeros(model.node_count, dtype=bool)
                )
            )
            risk_score = np.asarray([
                receiver_material_score(
                    beliefs[node], current_normalized=float(values[current_step, node]),
                    current_ordinal=ordinal, model=model,
                    tolerance_c=tolerance.value_c,
                ) if current_mask[node] else -1.0
                for node in range(model.node_count)
            ])
            override = current_mask & ~base & (risk_score > threshold)
            override[local_sink_index] = False
            overrides += int(override.sum())
            selected_mask = base | override
        selected_mask[local_sink_index] = current_mask[local_sink_index]
        selected = tuple(map(int, np.flatnonzero(selected_mask)))
        selected_array = np.asarray(selected, dtype=np.int64)
        for node in selected:
            beliefs[node] = apply_unobserved_attempt(
                beliefs[node], BeliefAttempt(
                    ordinal, float(values[current_step, node]), float(delivery[node])
                )
            )
        cache[selected_array] = values[current_step, selected_array]
        last_attempt[selected_array] = ordinal
        reports += len(selected)
        steps.append(ActionStep(
            ordinal, int(current_step), int(target_step), selected, (), (), ()
        ))
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
    return ActionTrace(
        "event_r20", tuple(steps), reports, reports - first_reports,
        sensing, missing, 0, digest.hexdigest(),
    ), overrides


def _probe_scores(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    *,
    event_threshold_multipliers: Sequence[float],
    delivery_probabilities: Sequence[float],
    maximum_hypotheses: int,
    base_heartbeat_max_age: int | None,
    local_sink_index: int,
) -> np.ndarray:
    values, mask, price, delivery = _inputs(
        normalized, observed, model, event_threshold_multipliers,
        delivery_probabilities,
    )
    ordered = _ordered(indices, len(values))
    beliefs = [
        initial_receiver_belief("bounded_mixture", maximum_hypotheses)
        for _ in range(model.node_count)
    ]
    cache = np.full(model.node_count, np.nan, dtype=np.float64)
    last_attempt = np.full(model.node_count, -1, dtype=np.int64)
    output = []
    for ordinal, current_step in enumerate(ordered[:-1]):
        current_mask = mask[current_step]
        if ordinal == 0:
            selected = current_mask
        else:
            age = ordinal - last_attempt
            known = current_mask & np.isfinite(cache)
            center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
            event_score = np.full(model.node_count, np.inf)
            event_score[known] = (
                (values[current_step, known] - center[known]) ** 2
                / model.local_residual_variance
            )
            selected = current_mask & (
                (~known)
                | (event_score >= calibration.thresholds[0.20] * price)
                | (
                    known & (age >= base_heartbeat_max_age)
                    if base_heartbeat_max_age is not None
                    else np.zeros(model.node_count, dtype=bool)
                )
            )
            for node in np.flatnonzero(current_mask & ~selected):
                output.append(receiver_material_score(
                    beliefs[int(node)],
                    current_normalized=float(values[current_step, node]),
                    current_ordinal=ordinal, model=model,
                    tolerance_c=tolerance.value_c,
                ))
        selected[local_sink_index] = current_mask[local_sink_index]
        nodes = np.flatnonzero(selected)
        for node in nodes:
            beliefs[int(node)] = apply_unobserved_attempt(
                beliefs[int(node)], BeliefAttempt(
                    ordinal, float(values[current_step, node]), float(delivery[node])
                )
            )
        cache[nodes] = values[current_step, nodes]
        last_attempt[nodes] = ordinal
    positive = np.asarray([value for value in output if value > 0.0], dtype=np.float64)
    if not len(positive) or np.any(~np.isfinite(positive)):
        raise ValueError("Intel hybrid receiver fit has no positive override score")
    return positive


def fit_hybrid_receiver_calibration(
    normalized: np.ndarray,
    observed: np.ndarray,
    fit_indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    static_nodes: Sequence[int],
    *,
    event_threshold_multipliers: Sequence[float],
    delivery_probabilities: Sequence[float],
    expected_work_weights: Sequence[float],
    maximum_hypotheses: int,
    base_heartbeat_max_age: int | None,
    threshold_grid_quantiles: int,
    local_sink_index: int,
) -> HybridReceiverCalibration:
    """Spend only the periodic fit budget; no task loss enters selection."""

    if (
        threshold_grid_quantiles < 33
        or type(local_sink_index) is not int
        or not 0 <= local_sink_index < model.node_count
    ):
        raise ValueError("Intel hybrid receiver threshold grid is too small")
    ordered = _ordered(fit_indices, len(normalized))
    periodic = build_action_trace(
        normalized, observed, ordered, model, calibration, static_nodes,
        "periodic_k4", budget_count=4,
    )
    target_network_reports = sum(
        len(tuple(node for node in step.selected if node != local_sink_index))
        for step in periodic.steps
    )
    target_work = trace_expected_work(periodic, expected_work_weights)
    scores = _probe_scores(
        normalized, observed, ordered, model, calibration, tolerance,
        event_threshold_multipliers=event_threshold_multipliers,
        delivery_probabilities=delivery_probabilities,
        maximum_hypotheses=maximum_hypotheses,
        base_heartbeat_max_age=base_heartbeat_max_age,
        local_sink_index=local_sink_index,
    )
    thresholds = sorted(set([
        0.0,
        *map(float, np.quantile(
            scores, np.linspace(0.0, 1.0, threshold_grid_quantiles)
        )),
        *map(float, np.geomspace(
            max(float(scores.min()), 1.0e-12), float(scores.max()),
            threshold_grid_quantiles,
        )),
        float(np.nextafter(scores.max(), np.inf)),
    ]))
    evaluated = {}
    for threshold in thresholds:
        action, overrides = build_hybrid_receiver_action(
            normalized, observed, ordered, model, calibration, tolerance,
            event_threshold_multipliers=event_threshold_multipliers,
            delivery_probabilities=delivery_probabilities,
            threshold=threshold,
            maximum_hypotheses=maximum_hypotheses,
            base_heartbeat_max_age=base_heartbeat_max_age,
            local_sink_index=local_sink_index,
        )
        work = trace_expected_work(action, expected_work_weights)
        evaluated.setdefault(action.action_sha256, (action, overrides, work, threshold))
    feasible = [
        row for row in evaluated.values()
        if sum(
            len(tuple(node for node in step.selected if node != local_sink_index))
            for step in row[0].steps
        ) <= target_network_reports
        and row[2] <= target_work + 1e-9
    ]
    if not feasible:
        raise RuntimeError("Intel hybrid receiver fit has no budget-feasible trace")
    action, overrides, achieved, threshold = min(feasible, key=lambda row: (
        target_work - row[2],
        target_network_reports - sum(
            len(tuple(node for node in step.selected if node != local_sink_index))
            for step in row[0].steps
        ),
        row[3],
    ))
    return HybridReceiverCalibration(
        threshold, base_heartbeat_max_age, maximum_hypotheses,
        target_network_reports,
        sum(
            len(tuple(node for node in step.selected if node != local_sink_index))
            for step in action.steps
        ),
        target_work, achieved, overrides,
        len(thresholds), len(evaluated), len(ordered) - 1, action.action_sha256,
    )


__all__ = [
    "HybridReceiverCalibration", "build_hybrid_receiver_action",
    "fit_hybrid_receiver_calibration",
]
