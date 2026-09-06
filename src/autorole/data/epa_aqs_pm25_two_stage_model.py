"""Two-stage active-sensing actions for EPA AQS task diagnosis."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_opportunity_model import AQSForecastModel


ACTIVE_POLICIES = ("periodic", "oldest", "covariance")
FAST_POLICIES = ("local", "receiver_conditional")
SELECTORS = tuple(
    f"{active}_active4_{fast}_k2"
    for active in ACTIVE_POLICIES for fast in FAST_POLICIES
)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class AQSTwoStageAction:
    deployment: str
    year: int
    model_sha256: str
    selector: str
    active_policy: str
    fast_policy: str
    decision_indices: tuple[int, ...]
    reset_before: tuple[bool, ...]
    active: tuple[tuple[int, ...], ...]
    selected: tuple[tuple[int, ...], ...]
    sensing_ops: int
    reports: int
    uses_only_active_current_values: bool
    global_fast_arbitration: bool
    privileged: bool
    admission_eligible: bool
    action_sha256: str

    def __post_init__(self) -> None:
        length = len(self.decision_indices)
        if (
            self.selector not in SELECTORS
            or self.active_policy not in ACTIVE_POLICIES
            or self.fast_policy not in FAST_POLICIES
            or self.selector != f"{self.active_policy}_active4_{self.fast_policy}_k2"
            or length < 24
            or len(self.reset_before) != length
            or len(self.active) != length
            or len(self.selected) != length
            or not self.reset_before[0]
            or any(len(row) != 4 or len(set(row)) != 4 for row in self.active)
            or any(len(row) != 2 or len(set(row)) != 2 for row in self.selected)
            or any(not set(chosen) <= set(active) for active, chosen in zip(self.active, self.selected))
            or self.sensing_ops != 4 * length
            or self.reports != 2 * length
            or self.uses_only_active_current_values is not True
            or self.global_fast_arbitration is not True
            or self.privileged is not True
            or self.admission_eligible is not False
            or len(self.action_sha256) != 64
        ):
            raise ValueError("invalid EPA AQS two-stage action")


@dataclass(frozen=True)
class AQSTwoStageReplay:
    action: AQSTwoStageAction
    target_indices: np.ndarray
    predictions: np.ndarray
    squared_error: np.ndarray
    absolute_error: np.ndarray

    def __post_init__(self) -> None:
        shape = (len(self.action.decision_indices),)
        if (
            self.target_indices.shape != shape
            or self.predictions.shape != self.squared_error.shape
            or self.predictions.shape != self.absolute_error.shape
            or self.predictions.shape[0] != shape[0]
            or self.predictions.shape[1] < 4
            or not all(np.isfinite(row).all() for row in (
                self.predictions, self.squared_error, self.absolute_error
            ))
            or any(row.flags.writeable for row in (
                self.target_indices, self.predictions, self.squared_error, self.absolute_error
            ))
        ):
            raise ValueError("invalid EPA AQS two-stage replay")


def _segments(trace: EPAAQSFieldTrace) -> tuple[tuple[int, ...], ...]:
    complete = trace.observed.all(axis=1)
    segments: list[tuple[int, ...]] = []
    start: int | None = None
    for index, available in enumerate(complete):
        if available and start is None:
            start = index
        if start is not None and (not available or index == len(complete) - 1):
            stop = index if not available else index + 1
            if stop - start >= 3:
                segments.append(tuple(range(start + 1, stop - 1)))
            start = None
    if not segments:
        raise ValueError("EPA AQS two-stage trace has no complete segment")
    return tuple(segments)


def _update(
    mean: np.ndarray, covariance: np.ndarray, current: np.ndarray,
    nodes: Sequence[int], measurement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(tuple(nodes), dtype=np.int64)
    innovation = covariance[np.ix_(selected, selected)] + np.diag(measurement[selected])
    gain = covariance[:, selected] @ np.linalg.inv(innovation)
    posterior = covariance - gain @ covariance[selected, :]
    posterior = (posterior + posterior.T) / 2
    if not np.isfinite(posterior).all() or np.min(np.linalg.eigvalsh(posterior)) < -1e-8:
        raise ValueError("EPA AQS two-stage posterior covariance lost validity")
    return mean + gain @ (current[selected] - mean[selected]), posterior


def _covariance_choice(
    covariance: np.ndarray, model: AQSForecastModel, count: int,
) -> tuple[int, ...]:
    remaining, chosen, current = list(range(len(model.node_ids))), [], covariance.copy()
    zeros = np.zeros(len(model.node_ids))
    for _ in range(count):
        options = []
        for node in remaining:
            _, posterior = _update(
                zeros, current, zeros, (node,), model.measurement_variance
            )
            loss = float(np.trace(model.full_weights.T @ posterior @ model.full_weights))
            options.append((loss, node, posterior))
        _, node, current = min(options, key=lambda row: (row[0], row[1]))
        chosen.append(node)
        remaining.remove(node)
    return tuple(sorted(chosen))


def _active_nodes(
    policy: str, index: int, count: int, age: np.ndarray,
    covariance: np.ndarray, model: AQSForecastModel,
) -> tuple[int, ...]:
    if policy == "periodic":
        return tuple(sorted((4 * index + offset) % count for offset in range(4)))
    if policy == "oldest":
        return tuple(sorted(np.argsort(-age, kind="stable")[:4].tolist()))
    if policy == "covariance":
        return _covariance_choice(covariance, model, 4)
    raise ValueError(f"unknown EPA AQS active policy: {policy}")


def _local_center(
    value: float, age: int, weight: float, bias: float,
) -> float:
    if age < 1:
        raise ValueError("EPA AQS local sensing age must be positive")
    result = value
    for _ in range(age):
        result = result * weight + bias
    return float(result)


def _local_fast_choice(
    active: Sequence[int], current: np.ndarray, local_values: np.ndarray,
    local_age: np.ndarray, model: AQSForecastModel,
) -> tuple[int, int]:
    weighted_influence = np.sum(model.full_weights**2, axis=1)
    scores = []
    for node in active:
        center = _local_center(
            float(local_values[node]), int(local_age[node]),
            float(model.diagonal_weights[node]), float(model.diagonal_bias[node]),
        )
        score = (
            (float(current[node]) - center) ** 2
            / float(model.local_residual_variance[node])
            * float(weighted_influence[node])
        )
        scores.append((score, -node, node))
    return tuple(sorted(row[2] for row in sorted(scores, reverse=True)[:2]))  # type: ignore[return-value]


def _receiver_fast_choice(
    active: Sequence[int], current: np.ndarray, mean: np.ndarray,
    covariance: np.ndarray, model: AQSForecastModel,
) -> tuple[int, int]:
    full_state, _ = _update(
        mean, covariance, current, active, model.measurement_variance
    )
    reference = full_state @ model.full_weights + model.full_bias
    available, chosen = list(active), []
    work_mean, work_covariance = mean.copy(), covariance.copy()
    for _ in range(2):
        options = []
        for node in available:
            posterior, next_covariance = _update(
                work_mean, work_covariance, current, (node,), model.measurement_variance
            )
            prediction = posterior @ model.full_weights + model.full_bias
            options.append((
                float(np.mean((prediction - reference) ** 2)), node,
                posterior, next_covariance,
            ))
        _, node, work_mean, work_covariance = min(options, key=lambda row: (row[0], row[1]))
        chosen.append(node)
        available.remove(node)
    return tuple(sorted(chosen))  # type: ignore[return-value]


def _identity(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, selector: str,
    indices: Sequence[int], resets: Sequence[bool], active: Sequence[Sequence[int]],
    selected: Sequence[Sequence[int]],
) -> str:
    document = {
        "deployment": trace.deployment, "year": trace.year, "model": model.sha256,
        "selector": selector, "indices": list(indices), "resets": list(resets),
        "active": [list(row) for row in active],
        "selected": [list(row) for row in selected],
    }
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_two_stage_action(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, selector: str,
) -> AQSTwoStageAction:
    if (
        selector not in SELECTORS
        or trace.deployment != model.deployment
        or trace.node_ids != model.node_ids
        or len(model.node_ids) < 4
    ):
        raise ValueError("invalid EPA AQS two-stage action input")
    active_policy, fast_policy = selector.split("_active4_", 1)
    fast_policy = fast_policy.removesuffix("_k2")
    normalized = (trace.values - model.mean) / model.scale
    indices, resets, active_rows, selected_rows = [], [], [], []
    count = len(model.node_ids)
    for segment in _segments(trace):
        state = normalized[segment[0] - 1].copy()
        covariance = np.diag(model.measurement_variance)
        receiver_age = np.ones(count, dtype=np.int64)
        local_values = state.copy()
        local_age = np.ones(count, dtype=np.int64)
        for offset, index in enumerate(segment):
            prior = state @ model.full_weights + model.full_bias
            prior_covariance = (
                model.full_weights.T @ covariance @ model.full_weights
                + model.full_process_covariance
            )
            active = _active_nodes(
                active_policy, index, count, receiver_age, prior_covariance, model
            )
            current = normalized[index]
            if fast_policy == "local":
                selected = _local_fast_choice(
                    active, current, local_values, local_age, model
                )
            elif fast_policy == "receiver_conditional":
                selected = _receiver_fast_choice(
                    active, current, prior, prior_covariance, model
                )
            else:
                raise ValueError(f"unknown EPA AQS fast policy: {fast_policy}")
            state, covariance = _update(
                prior, prior_covariance, current, selected, model.measurement_variance
            )
            receiver_age += 1
            receiver_age[list(selected)] = 1
            local_age += 1
            local_values[list(active)] = current[list(active)]
            local_age[list(active)] = 1
            indices.append(index)
            resets.append(offset == 0)
            active_rows.append(active)
            selected_rows.append(selected)
    active_tuple = tuple(active_rows)
    selected_tuple = tuple(selected_rows)
    return AQSTwoStageAction(
        trace.deployment, trace.year, model.sha256, selector,
        active_policy, fast_policy, tuple(indices), tuple(resets),
        active_tuple, selected_tuple, 4 * len(indices), 2 * len(indices),
        True, True, True, False,
        _identity(trace, model, selector, indices, resets, active_tuple, selected_tuple),
    )


def replay_two_stage_action(
    trace: EPAAQSFieldTrace, model: AQSForecastModel, action: AQSTwoStageAction,
) -> AQSTwoStageReplay:
    if (
        trace.deployment != action.deployment or trace.year != action.year
        or trace.node_ids != model.node_ids or action.model_sha256 != model.sha256
    ):
        raise ValueError("EPA AQS two-stage replay identity changed")
    normalized = (trace.values - model.mean) / model.scale
    predictions, truths = [], []
    state = covariance = None
    for index, reset, selected in zip(
        action.decision_indices, action.reset_before, action.selected
    ):
        if reset:
            state = normalized[index - 1].copy()
            covariance = np.diag(model.measurement_variance)
        if state is None or covariance is None:
            raise AssertionError("EPA AQS two-stage replay begins without reset")
        prior = state @ model.full_weights + model.full_bias
        prior_covariance = (
            model.full_weights.T @ covariance @ model.full_weights
            + model.full_process_covariance
        )
        state, covariance = _update(
            prior, prior_covariance, normalized[index], selected,
            model.measurement_variance,
        )
        predictions.append((state @ model.full_weights + model.full_bias) * model.scale + model.mean)
        truths.append(trace.values[index + 1])
    output, truth = np.stack(predictions), np.stack(truths)
    squared = (output - truth) ** 2
    return AQSTwoStageReplay(
        action, _readonly(np.asarray(action.decision_indices) + 1),
        _readonly(output), _readonly(squared), _readonly(np.sqrt(squared)),
    )


__all__ = [
    "ACTIVE_POLICIES", "AQSTwoStageAction", "AQSTwoStageReplay", "FAST_POLICIES",
    "SELECTORS", "build_two_stage_action", "replay_two_stage_action",
]
