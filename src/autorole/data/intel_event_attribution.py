"""Selector/decoder attribution for corrected Intel wall-clock event tasks.

The action trace is frozen before any decoder is evaluated.  This keeps a decoder
comparison from silently changing the selected reporters, and makes the selector,
spatial covariance, and informative-silence effects separately measurable.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping, Sequence

import numpy as np

from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel, greedy_covariance_nodes, kalman_update


REFERENCE_SELECTORS = (
    "periodic_k4",
    "static_information_k4",
    "static_diagonal_information_k4",
    "covariance_available_k4",
    "age_available_k4",
)
EVENT_SELECTORS = ("event_r10", "event_r16", "event_r20")
SELECTORS = REFERENCE_SELECTORS + EVENT_SELECTORS
REFERENCE_DECODERS = ("full_received", "diagonal_received")
EVENT_DECODERS = (
    "full_received",
    "diagonal_received",
    "full_silence",
    "diagonal_silence",
)


@dataclass(frozen=True)
class ActionStep:
    ordinal: int
    current_step: int
    target_step: int
    selected: tuple[int, ...]
    silent: tuple[int, ...]
    silent_centers: tuple[float, ...]
    silent_noise: tuple[float, ...]

    def __post_init__(self) -> None:
        if (
            self.ordinal < 0
            or self.current_step < 0
            or self.target_step != self.current_step + 1
            or tuple(sorted(set(self.selected))) != self.selected
            or tuple(sorted(set(self.silent))) != self.silent
            or set(self.selected) & set(self.silent)
            or len(self.silent_centers) != len(self.silent)
            or len(self.silent_noise) != len(self.silent)
            or any(not np.isfinite(value) for value in self.silent_centers)
            or any(value <= 0 or not np.isfinite(value) for value in self.silent_noise)
        ):
            raise ValueError("Intel attribution action step is invalid")


@dataclass(frozen=True)
class ActionTrace:
    selector: str
    steps: tuple[ActionStep, ...]
    reports: int
    steady_reports: int
    sensing_ops: int
    missing_status_frames: int
    availability_probe_frames: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.selector not in SELECTORS
            or len(self.steps) < 2
            or any(value < 0 for value in (
                self.reports,
                self.steady_reports,
                self.sensing_ops,
                self.missing_status_frames,
                self.availability_probe_frames,
            ))
            or len(self.action_sha256) != 64
            or any(step.ordinal != index for index, step in enumerate(self.steps))
        ):
            raise ValueError("Intel attribution action trace is invalid")


@dataclass(frozen=True)
class DecodedTrace:
    selector: str
    decoder: str
    summary: Mapping[str, object]
    predictions: np.ndarray
    target_steps: np.ndarray
    selected: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.selector not in SELECTORS
            or self.decoder not in EVENT_DECODERS
            or self.predictions.ndim != 2
            or self.selected.shape != self.predictions.shape
            or self.target_steps.shape != (len(self.predictions),)
            or not np.all(np.isfinite(self.predictions))
        ):
            raise ValueError("Intel decoded attribution trace is invalid")


def _ordered_indices(indices: Iterable[int], length: int) -> np.ndarray:
    ordered = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    if (
        len(ordered) < 3
        or ordered[0] < 0
        or ordered[-1] >= length
        or np.any(ordered[1:] != ordered[:-1] + 1)
    ):
        raise ValueError("Intel attribution interval must be one contiguous slice")
    return ordered


def _event_rate(selector: str) -> float:
    if selector not in EVENT_SELECTORS:
        raise ValueError("Intel event selector is invalid")
    return int(selector.removeprefix("event_r")) / 100.0


def build_action_trace(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    static_nodes: Sequence[int],
    selector: str,
    *,
    budget_count: int = 4,
    heartbeat_max_age: int | None = None,
    event_threshold_multipliers: Sequence[float] | None = None,
) -> ActionTrace:
    """Freeze one causal reporter trace independently of the scored decoder."""

    values = np.asarray(normalized, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    multipliers = (
        np.ones(model.node_count, dtype=np.float64)
        if event_threshold_multipliers is None
        else np.asarray(tuple(event_threshold_multipliers), dtype=np.float64)
    )
    if (
        selector not in SELECTORS
        or values.ndim != 2
        or mask.shape != values.shape
        or values.shape[1] != model.node_count
        or len(static_nodes) != budget_count
        or budget_count <= 0
        or (
            heartbeat_max_age is not None
            and (
                selector not in EVENT_SELECTORS
                or type(heartbeat_max_age) is not int
                or heartbeat_max_age <= 0
            )
        )
        or multipliers.shape != (model.node_count,)
        or np.any(~np.isfinite(multipliers))
        or np.any(multipliers <= 0)
        or (
            event_threshold_multipliers is not None
            and selector not in EVENT_SELECTORS
        )
    ):
        raise ValueError("Intel attribution action input is invalid")
    ordered = _ordered_indices(indices, len(values))
    cache = np.full(model.node_count, np.nan)
    last_report = np.full(model.node_count, -1, dtype=np.int64)
    selector_covariance = model.initial_covariance.copy()
    digest = hashlib.sha256()
    steps: list[ActionStep] = []
    reports = statuses = probes = sensing = 0
    first_reports = 0
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        if ordinal:
            selector_covariance = model.predict_covariance(selector_covariance)
        silent_nodes: tuple[int, ...] = ()
        centers: tuple[float, ...] = ()
        noise: tuple[float, ...] = ()
        if ordinal == 0:
            nodes = tuple(map(int, np.flatnonzero(current_mask)))
            first_reports = len(nodes)
            statuses += int((~current_mask).sum())
        elif selector == "periodic_k4":
            intended = tuple(
                node for node in range(model.node_count)
                if (ordinal + node) % max(model.node_count // budget_count, 1) == 0
            )[:budget_count]
            nodes = tuple(node for node in intended if current_mask[node])
            statuses += len(intended) - len(nodes)
        elif selector in {"static_information_k4", "static_diagonal_information_k4"}:
            nodes = tuple(node for node in static_nodes if current_mask[node])
            statuses += budget_count - len(nodes)
        elif selector == "covariance_available_k4":
            eligible = np.flatnonzero(current_mask)
            count = min(budget_count, len(eligible))
            nodes = (
                greedy_covariance_nodes(
                    selector_covariance, model.measurement_variance, eligible, count
                )
                if count else ()
            )
            probes += model.node_count
        elif selector == "age_available_k4":
            eligible = np.flatnonzero(current_mask)
            nodes = tuple(sorted(
                sorted(
                    map(int, eligible),
                    key=lambda node: (last_report[node], node),
                )[: min(budget_count, len(eligible))]
            ))
            probes += model.node_count
        else:
            rate = _event_rate(selector)
            age = ordinal - last_report
            known = current_mask & np.isfinite(cache)
            center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
            score = np.full(model.node_count, np.inf)
            score[known] = (
                (values[current_step, known] - center[known]) ** 2
                / model.local_residual_variance
            )
            selected_mask = current_mask & (
                (~known)
                | (score >= calibration.thresholds[rate] * multipliers)
                | (
                    known & (age >= heartbeat_max_age)
                    if heartbeat_max_age is not None
                    else np.zeros(model.node_count, dtype=bool)
                )
            )
            nodes = tuple(map(int, np.flatnonzero(selected_mask)))
            silent_nodes = tuple(map(int, np.flatnonzero(known & ~selected_mask)))
            if silent_nodes:
                silent_array = np.asarray(silent_nodes, dtype=np.int64)
                ages = ordinal - last_report[silent_array]
                centers = tuple(map(float, model.local_center(cache[silent_array], ages)))
                bound_variance = (
                    calibration.thresholds[rate] * model.local_residual_variance / 3.0
                )
                noise = tuple(map(float, model.measurement_variance[silent_array] + bound_variance))
            statuses += int((~current_mask).sum())
        nodes = tuple(sorted(map(int, nodes)))
        node_array = np.asarray(nodes, dtype=np.int64)
        if len(node_array):
            zero = np.zeros(len(node_array), dtype=np.float64)
            _, selector_covariance = kalman_update(
                np.zeros(model.node_count),
                selector_covariance,
                node_array,
                zero,
                model.measurement_variance[node_array],
            )
        cache[node_array] = values[current_step, node_array]
        last_report[node_array] = ordinal
        reports += len(nodes)
        step = ActionStep(
            ordinal=ordinal,
            current_step=int(current_step),
            target_step=int(target_step),
            selected=nodes,
            silent=silent_nodes,
            silent_centers=centers,
            silent_noise=noise,
        )
        steps.append(step)
        digest.update(json.dumps(nodes, separators=(",", ":")).encode())
    return ActionTrace(
        selector=selector,
        steps=tuple(steps),
        reports=reports,
        steady_reports=reports - first_reports,
        sensing_ops=sensing,
        missing_status_frames=statuses,
        availability_probe_frames=probes,
        action_sha256=digest.hexdigest(),
    )


def _metric_sse(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, int]:
    return float(np.sum((prediction[mask] - target[mask]) ** 2)), int(mask.sum())


def decode_action_trace(
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    trace: ActionTrace,
    decoder: str,
    *,
    block_steps: int,
) -> DecodedTrace:
    """Evaluate one frozen action trace with one decoder and silence semantics."""

    raw = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    if (
        raw.ndim != 2
        or mask.shape != raw.shape
        or raw.shape[1] != model.node_count
        or decoder not in EVENT_DECODERS
        or (trace.selector in REFERENCE_SELECTORS and decoder not in REFERENCE_DECODERS)
        or block_steps <= 0
    ):
        raise ValueError("Intel attribution decoder input is invalid")
    normalized = model.normalize(raw, mask)
    state = np.zeros(model.node_count, dtype=np.float64)
    covariance = model.initial_covariance.copy()
    predictions = np.empty((len(trace.steps), model.node_count), dtype=np.float64)
    target_steps = np.empty(len(trace.steps), dtype=np.int64)
    selected_matrix = np.zeros_like(predictions, dtype=bool)
    sums = {name: [0.0, 0] for name in (
        "full", "unreported", "current_observed", "local_anomaly", "native"
    )}
    per_node_sse = np.zeros(model.node_count, dtype=np.float64)
    per_node_n = np.zeros(model.node_count, dtype=np.int64)
    blocks = np.zeros((int(np.ceil(len(trace.steps) / block_steps)), 2), dtype=np.float64)
    use_diagonal = decoder.startswith("diagonal")
    use_silence = decoder.endswith("silence")
    for offset, step in enumerate(trace.steps):
        if offset:
            state = model.predict(state)
            covariance = model.predict_covariance(covariance)
        if use_diagonal:
            covariance = np.diag(np.diag(covariance))
        nodes = np.asarray(step.selected, dtype=np.int64)
        observations = normalized[step.current_step, nodes]
        noise = model.measurement_variance[nodes]
        if use_silence and step.silent:
            silent = np.asarray(step.silent, dtype=np.int64)
            nodes = np.concatenate((nodes, silent))
            observations = np.concatenate((observations, np.asarray(step.silent_centers)))
            noise = np.concatenate((noise, np.asarray(step.silent_noise)))
        state, covariance = kalman_update(state, covariance, nodes, observations, noise)
        prediction = model.predict(state)
        target = normalized[step.target_step]
        target_mask = mask[step.target_step]
        current_common = target_mask & mask[step.current_step]
        selected_mask = np.zeros(model.node_count, dtype=bool)
        selected_mask[list(step.selected)] = True
        predictions[offset] = prediction
        target_steps[offset] = step.target_step
        selected_matrix[offset] = selected_mask
        for name, subset in (
            ("full", target_mask),
            ("unreported", target_mask & ~selected_mask),
            ("current_observed", current_common),
        ):
            sse, count = _metric_sse(prediction, target, subset)
            sums[name][0] += sse
            sums[name][1] += count
        if target_mask.any():
            centered_prediction = prediction - float(np.mean(prediction[target_mask]))
            centered_target = target - float(np.mean(target[target_mask]))
            sse, count = _metric_sse(centered_prediction, centered_target, target_mask)
            sums["local_anomaly"][0] += sse
            sums["local_anomaly"][1] += count
        native_prediction = model.native(prediction)
        native_sse, native_n = _metric_sse(
            native_prediction, raw[step.target_step], target_mask
        )
        sums["native"][0] += native_sse
        sums["native"][1] += native_n
        errors = (prediction - target) ** 2
        per_node_sse[target_mask] += errors[target_mask]
        per_node_n[target_mask] += 1
        full_sse, full_n = _metric_sse(prediction, target, target_mask)
        blocks[offset // block_steps] += (full_sse, full_n)
    if any(count <= 0 for _, count in sums.values()):
        raise ValueError("Intel attribution metric denominator is empty")
    summary: dict[str, object] = {
        "selector": trace.selector,
        "decoder": decoder,
        "full_mse": sums["full"][0] / sums["full"][1],
        "unreported_mse": sums["unreported"][0] / sums["unreported"][1],
        "current_observed_mse": sums["current_observed"][0] / sums["current_observed"][1],
        "local_anomaly_mse": sums["local_anomaly"][0] / sums["local_anomaly"][1],
        "native_rmse": float(np.sqrt(sums["native"][0] / sums["native"][1])),
        "denominators": {name: int(value[1]) for name, value in sums.items()},
        "reports": trace.reports,
        "steady_reports": trace.steady_reports,
        "sensing_ops": trace.sensing_ops,
        "missing_status_frames": trace.missing_status_frames,
        "availability_probe_frames": trace.availability_probe_frames,
        "action_sha256": trace.action_sha256,
        "per_node": [
            {
                "node": node,
                "mse": float(per_node_sse[node] / per_node_n[node]),
                "n": int(per_node_n[node]),
            }
            for node in range(model.node_count) if per_node_n[node]
        ],
        "blocks": [
            {"sse": float(sse), "n": int(count)}
            for sse, count in blocks if count > 0
        ],
    }
    return DecodedTrace(
        selector=trace.selector,
        decoder=decoder,
        summary=summary,
        predictions=predictions,
        target_steps=target_steps,
        selected=selected_matrix,
    )


def common_mask_comparison(
    candidate: DecodedTrace,
    reference: DecodedTrace,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
) -> dict[str, object]:
    """Compare both predictions on identical candidate/reference/intersection masks."""

    if (
        not np.array_equal(candidate.target_steps, reference.target_steps)
        or candidate.predictions.shape != reference.predictions.shape
    ):
        raise ValueError("Intel attribution traces are not aligned")
    normalized = model.normalize(np.asarray(raw_values), np.asarray(observed, dtype=bool))
    totals: dict[str, list[float]] = {
        name: [0.0, 0.0, 0] for name in (
            "candidate_unreported", "reference_unreported", "intersection_unreported"
        )
    }
    for offset, target_step in enumerate(candidate.target_steps):
        target_mask = np.asarray(observed[target_step], dtype=bool)
        masks = {
            "candidate_unreported": target_mask & ~candidate.selected[offset],
            "reference_unreported": target_mask & ~reference.selected[offset],
            "intersection_unreported": (
                target_mask & ~candidate.selected[offset] & ~reference.selected[offset]
            ),
        }
        target = normalized[target_step]
        for name, subset in masks.items():
            candidate_sse, count = _metric_sse(candidate.predictions[offset], target, subset)
            reference_sse, other_count = _metric_sse(reference.predictions[offset], target, subset)
            if count != other_count:
                raise AssertionError("Intel common-mask denominator changed")
            totals[name][0] += candidate_sse
            totals[name][1] += reference_sse
            totals[name][2] += count
    result: dict[str, object] = {}
    for name, (candidate_sse, reference_sse, count) in totals.items():
        if count <= 0 or reference_sse <= 0:
            raise ValueError("Intel common-mask denominator is empty")
        result[name] = {
            "n": int(count),
            "candidate_mse": candidate_sse / count,
            "reference_mse": reference_sse / count,
            "relative_gain": 1.0 - candidate_sse / reference_sse,
        }
    return result


def phasewise_node_circular_shift(
    values: np.ndarray,
    observed: np.ndarray,
    phase_indices: Sequence[Sequence[int]],
    *,
    steps_per_day: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Break synchronous cross-node dependence without crossing declared phase boundaries."""

    shifted_values = np.asarray(values).copy()
    shifted_observed = np.asarray(observed).copy()
    if shifted_values.ndim != 2 or shifted_observed.shape != shifted_values.shape:
        raise ValueError("Intel phasewise shift input is invalid")
    if steps_per_day < shifted_values.shape[1] + 1:
        raise ValueError("Intel phasewise shift period is too short")
    offsets = tuple((37 * node) % steps_per_day for node in range(shifted_values.shape[1]))
    for raw_indices in phase_indices:
        indices = np.asarray(raw_indices, dtype=np.int64)
        if len(indices) < steps_per_day or np.any(indices[1:] != indices[:-1] + 1):
            raise ValueError("Intel phasewise shift interval is invalid")
        original_values = shifted_values[indices].copy()
        original_observed = shifted_observed[indices].copy()
        for node, offset in enumerate(offsets):
            shifted_values[indices, node] = np.roll(original_values[:, node], offset)
            shifted_observed[indices, node] = np.roll(original_observed[:, node], offset)
    return shifted_values, shifted_observed, offsets


__all__ = [
    "ActionStep",
    "ActionTrace",
    "DecodedTrace",
    "EVENT_DECODERS",
    "EVENT_SELECTORS",
    "REFERENCE_DECODERS",
    "REFERENCE_SELECTORS",
    "SELECTORS",
    "build_action_trace",
    "common_mask_comparison",
    "decode_action_trace",
    "phasewise_node_circular_shift",
]
