"""Causal local material-risk safety overrides for Intel event reporting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Sequence

import numpy as np

from autorole.data.intel_directed_link import DirectedDataTree
from autorole.data.intel_event_attribution import ActionStep, ActionTrace, build_action_trace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import MaterialTolerance
from autorole.data.intel_material_risk_safety_config import RISK_MODES


@dataclass(frozen=True)
class MaterialRiskAction:
    trace: ActionTrace
    mode: str
    threshold: float
    safety_override_reports: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.trace, ActionTrace)
            or self.mode not in RISK_MODES
            or not np.isfinite(self.threshold)
            or self.threshold < 0.0
            or self.safety_override_reports < 0
            or self.safety_override_reports > self.trace.reports
        ):
            raise ValueError("Intel material-risk action is invalid")


@dataclass(frozen=True)
class MaterialRiskCalibration:
    mode: str
    threshold: float
    tolerance_c: float
    target_reports: int
    achieved_reports: int
    target_static_path_work: float
    achieved_static_path_work: float
    safety_override_reports: int
    candidate_thresholds: int
    unique_action_traces: int
    fit_steps: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.mode not in RISK_MODES
            or not np.isfinite(self.threshold)
            or self.threshold < 0.0
            or self.tolerance_c <= 0.0
            or self.target_reports <= 0
            or not 0 < self.achieved_reports <= self.target_reports
            or not 0.0 < self.achieved_static_path_work <= self.target_static_path_work + 1e-9
            or self.safety_override_reports < 0
            or self.candidate_thresholds < 2
            or self.unique_action_traces < 1
            or self.fit_steps < 2
            or len(self.action_sha256) != 64
        ):
            raise ValueError("Intel material-risk calibration is invalid")


def static_path_work_weights(
    tree: DirectedDataTree, node_ids: Sequence[str]
) -> np.ndarray:
    """Return public, outcome-independent bidirectional ETX weights."""

    nodes = tuple(map(str, node_ids))
    if (
        not isinstance(tree, DirectedDataTree)
        or len(nodes) != len(set(nodes))
        or set(nodes) != set(tree.matrix.node_ids)
    ):
        raise ValueError("Intel material-risk path-work input is invalid")
    nonroot = [tree.path_for(node).bidirectional_etx for node in nodes if node != tree.root]
    median = float(np.median(nonroot))
    if not np.isfinite(median) or median <= 0.0:
        raise ValueError("Intel material-risk path-work median is invalid")
    weights = np.asarray([
        1.0 if node == tree.root else max(1.0, tree.path_for(node).bidirectional_etx / median)
        for node in nodes
    ], dtype=np.float64)
    if np.any(~np.isfinite(weights)) or np.any(weights < 1.0):
        raise ValueError("Intel material-risk path-work weights are invalid")
    return weights


def trace_static_path_work(trace: ActionTrace, weights: Sequence[float]) -> float:
    vector = np.asarray(tuple(weights), dtype=np.float64)
    if (
        not isinstance(trace, ActionTrace)
        or vector.ndim != 1
        or np.any(~np.isfinite(vector))
        or np.any(vector <= 0.0)
        or any(node >= len(vector) for step in trace.steps for node in step.selected)
    ):
        raise ValueError("Intel material-risk trace-work input is invalid")
    return float(sum(vector[list(step.selected)].sum() for step in trace.steps))


def _indices(indices: Iterable[int], length: int) -> np.ndarray:
    ordered = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    if (
        len(ordered) < 3
        or ordered[0] < 0
        or ordered[-1] >= length
        or np.any(ordered[1:] != ordered[:-1] + 1)
    ):
        raise ValueError("Intel material-risk interval must be contiguous")
    return ordered


def _risk(
    values: np.ndarray,
    center: np.ndarray,
    age: np.ndarray,
    model: IntelEventModel,
    tolerance_c: float,
    mode: str,
    path_weights: np.ndarray,
) -> np.ndarray:
    excess = np.maximum(
        np.abs(model.native(values) - model.native(center)) - tolerance_c, 0.0
    )
    if mode == "magnitude":
        return excess
    risk = excess * np.maximum(age, 1)
    if mode == "age":
        return risk
    if mode == "age_path_work":
        return risk / path_weights
    raise ValueError("Intel material-risk mode is invalid")


def _validate_inputs(
    normalized: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    joint_price: Sequence[float],
    path_weights: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(normalized, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    price = np.asarray(tuple(joint_price), dtype=np.float64)
    work = np.asarray(tuple(path_weights), dtype=np.float64)
    if (
        values.ndim != 2
        or mask.shape != values.shape
        or values.shape[1] != model.node_count
        or not isinstance(calibration, TriggerCalibration)
        or not isinstance(tolerance, MaterialTolerance)
        or price.shape != (model.node_count,)
        or work.shape != (model.node_count,)
        or np.any(~np.isfinite(values[mask]))
        or np.any(~np.isfinite(price))
        or np.any(~np.isfinite(work))
        or np.any(price <= 0.0)
        or np.any(work <= 0.0)
    ):
        raise ValueError("Intel material-risk policy input is invalid")
    return values, mask, price, work


def build_material_risk_action(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    *,
    joint_price: Sequence[float],
    path_weights: Sequence[float],
    mode: str,
    threshold: float,
) -> MaterialRiskAction:
    """Build an event-r20 trace with one independent local safety override."""

    values, mask, price, work = _validate_inputs(
        normalized, observed, model, calibration, tolerance, joint_price, path_weights
    )
    if mode not in RISK_MODES or not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("Intel material-risk action parameters are invalid")
    ordered = _indices(indices, len(values))
    cache = np.full(model.node_count, np.nan)
    last_attempt = np.full(model.node_count, -1, dtype=np.int64)
    base_threshold = float(calibration.thresholds[0.20])
    digest = hashlib.sha256()
    steps: list[ActionStep] = []
    reports = sensing = statuses = safety_reports = first_reports = 0
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        statuses += int((~current_mask).sum())
        if ordinal == 0:
            selected_mask = current_mask.copy()
            first_reports = int(selected_mask.sum())
            known = np.zeros(model.node_count, dtype=bool)
            center = np.zeros(model.node_count, dtype=np.float64)
        else:
            age = ordinal - last_attempt
            known = current_mask & np.isfinite(cache)
            center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
            event_score = np.full(model.node_count, np.inf)
            event_score[known] = (
                (values[current_step, known] - center[known]) ** 2
                / model.local_residual_variance
            )
            base = current_mask & ((~known) | (event_score >= base_threshold * price))
            risk = np.zeros(model.node_count, dtype=np.float64)
            risk[known] = _risk(
                values[current_step, known], center[known], age[known], model,
                tolerance.value_c, mode, work[known],
            )
            safety = known & ~base & (risk > threshold)
            safety_reports += int(safety.sum())
            selected_mask = base | safety
        selected = tuple(map(int, np.flatnonzero(selected_mask)))
        selected_array = np.asarray(selected, dtype=np.int64)
        silent = tuple(map(int, np.flatnonzero(known & ~selected_mask)))
        if silent:
            silent_array = np.asarray(silent, dtype=np.int64)
            silent_age = ordinal - last_attempt[silent_array]
            centers = tuple(map(float, model.local_center(cache[silent_array], silent_age)))
            bound = base_threshold * model.local_residual_variance / 3.0
            noise = tuple(map(float, model.measurement_variance[silent_array] + bound))
        else:
            centers, noise = (), ()
        cache[selected_array] = values[current_step, selected_array]
        last_attempt[selected_array] = ordinal
        reports += len(selected)
        steps.append(ActionStep(
            ordinal=ordinal, current_step=int(current_step), target_step=int(target_step),
            selected=selected, silent=silent, silent_centers=centers,
            silent_noise=noise,
        ))
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
    return MaterialRiskAction(
        ActionTrace(
            selector="event_r20", steps=tuple(steps), reports=reports,
            steady_reports=reports - first_reports, sensing_ops=sensing,
            missing_status_frames=statuses, availability_probe_frames=0,
            action_sha256=digest.hexdigest(),
        ),
        mode, float(threshold), safety_reports,
    )


def _probe_scores(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    joint_price: Sequence[float],
    path_weights: Sequence[float],
    mode: str,
) -> np.ndarray:
    values, mask, price, work = _validate_inputs(
        normalized, observed, model, calibration, tolerance, joint_price, path_weights
    )
    ordered = _indices(indices, len(values))
    cache = np.full(model.node_count, np.nan)
    last_attempt = np.full(model.node_count, -1, dtype=np.int64)
    threshold = float(calibration.thresholds[0.20])
    output: list[float] = []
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
            selected = current_mask & ((~known) | (event_score >= threshold * price))
            candidates = known & ~selected
            if candidates.any():
                output.extend(map(float, _risk(
                    values[current_step, candidates], center[candidates], age[candidates],
                    model, tolerance.value_c, mode, work[candidates],
                )))
        nodes = np.flatnonzero(selected)
        cache[nodes] = values[current_step, nodes]
        last_attempt[nodes] = ordinal
    positive = np.asarray([value for value in output if value > 0.0], dtype=np.float64)
    if not len(positive) or np.any(~np.isfinite(positive)):
        raise ValueError("Intel material-risk fit has no positive safety opportunities")
    return positive


def fit_material_risk_calibration(
    normalized: np.ndarray,
    observed: np.ndarray,
    fit_indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    static_nodes: Sequence[int],
    *,
    joint_price: Sequence[float],
    path_weights: Sequence[float],
    mode: str,
    threshold_grid_quantiles: int,
) -> MaterialRiskCalibration:
    """Fit a safety threshold to periodic reports and static path work, never task loss."""

    if type(threshold_grid_quantiles) is not int or threshold_grid_quantiles < 17:
        raise ValueError("Intel material-risk threshold grid is invalid")
    ordered = _indices(fit_indices, len(normalized))
    periodic = build_action_trace(
        normalized, observed, ordered, model, calibration, static_nodes,
        "periodic_k4", budget_count=4,
    )
    target_work = trace_static_path_work(periodic, path_weights)
    scores = _probe_scores(
        normalized, observed, ordered, model, calibration, tolerance,
        joint_price, path_weights, mode,
    )
    thresholds = sorted(set(map(float, np.quantile(
        scores, np.linspace(0.0, 1.0, threshold_grid_quantiles)
    ))))
    thresholds = sorted(set([0.0, *thresholds, float(np.nextafter(scores.max(), np.inf))]))
    evaluated: dict[str, tuple[MaterialRiskAction, float]] = {}
    for threshold in thresholds:
        action = build_material_risk_action(
            normalized, observed, ordered, model, calibration, tolerance,
            joint_price=joint_price, path_weights=path_weights, mode=mode,
            threshold=threshold,
        )
        work = trace_static_path_work(action.trace, path_weights)
        evaluated.setdefault(action.trace.action_sha256, (action, work))
    feasible = [
        row for row in evaluated.values()
        if row[0].trace.reports <= periodic.reports and row[1] <= target_work + 1e-9
    ]
    if not feasible:
        raise RuntimeError("Intel material-risk fit has no budget-feasible action trace")
    action, achieved_work = min(feasible, key=lambda row: (
        target_work - row[1], periodic.reports - row[0].trace.reports,
        row[0].threshold,
    ))
    return MaterialRiskCalibration(
        mode=mode, threshold=action.threshold, tolerance_c=tolerance.value_c,
        target_reports=periodic.reports, achieved_reports=action.trace.reports,
        target_static_path_work=target_work,
        achieved_static_path_work=achieved_work,
        safety_override_reports=action.safety_override_reports,
        candidate_thresholds=len(thresholds), unique_action_traces=len(evaluated),
        fit_steps=len(ordered) - 1, action_sha256=action.trace.action_sha256,
    )


__all__ = [
    "MaterialRiskAction", "MaterialRiskCalibration", "build_material_risk_action",
    "fit_material_risk_calibration", "static_path_work_weights",
    "trace_static_path_work",
]
