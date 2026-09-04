"""Causal integer-credit reporting for Indoor Spatial Patterns fields."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np

from autorole.data.indoor_spatial_patterns_reporting import (
    ActionTrace,
    DecodeResult,
    FieldModel,
    decode_action_trace,
)


BUDGETED_SELECTORS = ("model_innovation", "model_innovation_heartbeat")


@dataclass(frozen=True)
class BudgetedActionTrace:
    """An action trace plus the public opportunity and legal no-send masks."""

    trace: ActionTrace
    opportunity: np.ndarray
    informative_silence: np.ndarray
    capacity_reports: int
    credit_period_steps: int
    trace_sha256: str

    def __post_init__(self) -> None:
        actions = self.trace.actions
        digest = hashlib.sha256()
        digest.update(np.packbits(actions, axis=None).tobytes())
        digest.update(np.packbits(self.opportunity, axis=None).tobytes())
        digest.update(np.packbits(self.informative_silence, axis=None).tobytes())
        digest.update(self.capacity_reports.to_bytes(2, "big"))
        digest.update(self.credit_period_steps.to_bytes(2, "big"))
        if (
            self.trace.selector not in BUDGETED_SELECTORS
            or self.capacity_reports < 1
            or self.credit_period_steps < 2
            or self.opportunity.shape != actions.shape
            or self.informative_silence.shape != actions.shape
            or self.opportunity.dtype != np.bool_
            or self.informative_silence.dtype != np.bool_
            or np.any(actions & ~self.opportunity)
            or np.any(self.informative_silence != (self.opportunity & ~actions))
            or self.trace_sha256 != digest.hexdigest()
        ):
            raise ValueError("Indoor budgeted action trace is invalid")
        self.opportunity.setflags(write=False)
        self.informative_silence.setflags(write=False)


def _center_scale(
    selector: str,
    model: FieldModel,
    last_value: np.ndarray,
    age: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if selector not in BUDGETED_SELECTORS:
        raise ValueError("Indoor budgeted selector is invalid")
    return model.local_center(last_value, age), model.local_forecast_variance(age)


def replay_credit_opportunities(
    actions: np.ndarray,
    *,
    capacity_reports: int,
    credit_period_steps: int = 5,
) -> np.ndarray:
    """Reconstruct opportunities using only the public past action trace."""

    source = np.asarray(actions)
    if (
        source.ndim != 2
        or source.dtype != np.bool_
        or len(source) < 2
        or capacity_reports < 1
        or credit_period_steps < 2
        or not np.all(source[0])
    ):
        raise ValueError("Indoor credit replay input is invalid")
    credit = np.zeros(source.shape[1], dtype=np.int64)
    ceiling = capacity_reports * credit_period_steps
    result = np.zeros_like(source)
    result[0] = True
    for step in range(1, len(source)):
        credit = np.minimum(credit + 1, ceiling)
        result[step] = credit >= credit_period_steps
        if np.any(source[step] & ~result[step]):
            raise ValueError("Indoor action spends unavailable report credit")
        credit[source[step]] -= credit_period_steps
    return result


def build_budgeted_action_trace(
    values: np.ndarray,
    model: FieldModel,
    selector: str,
    *,
    threshold: float,
    capacity_reports: int,
    credit_period_steps: int = 5,
    maximum_silence_steps: int | None = None,
) -> BudgetedActionTrace:
    """Apply a local event trigger subject to deterministic report credit."""

    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or source.shape[1] != model.node_count
        or not np.all(np.isfinite(source))
        or selector not in BUDGETED_SELECTORS
        or not math.isfinite(threshold)
        or threshold < 0
        or capacity_reports < 1
        or credit_period_steps < 2
        or (
            selector == "model_innovation_heartbeat"
            and (maximum_silence_steps is None or maximum_silence_steps < 2)
        )
        or (selector == "model_innovation" and maximum_silence_steps is not None)
    ):
        raise ValueError("Indoor budgeted trigger input is invalid")
    actions = np.zeros(source.shape, dtype=np.bool_)
    actions[0] = True
    opportunity = np.zeros_like(actions)
    opportunity[0] = True
    credit = np.zeros(model.node_count, dtype=np.int64)
    ceiling = capacity_reports * credit_period_steps
    last_value = source[0].copy()
    last_step = np.zeros(model.node_count, dtype=np.int64)
    for step in range(1, len(source)):
        credit = np.minimum(credit + 1, ceiling)
        eligible = credit >= credit_period_steps
        opportunity[step] = eligible
        age = step - last_step
        center, variance = _center_scale(selector, model, last_value, age)
        desired = (source[step] - center) ** 2 / variance >= threshold
        if maximum_silence_steps is not None:
            desired |= age >= maximum_silence_steps
        selected = eligible & desired
        actions[step] = selected
        credit[selected] -= credit_period_steps
        last_value[selected] = source[step, selected]
        last_step[selected] = step
    reconstructed = replay_credit_opportunities(
        actions,
        capacity_reports=capacity_reports,
        credit_period_steps=credit_period_steps,
    )
    if not np.array_equal(opportunity, reconstructed):
        raise RuntimeError("Indoor credit opportunity replay diverged")
    action_sha = hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest()
    trace = ActionTrace(
        selector,
        actions,
        threshold,
        maximum_silence_steps,
        (),
        action_sha,
    )
    informative = opportunity & ~actions
    digest = hashlib.sha256()
    digest.update(np.packbits(actions, axis=None).tobytes())
    digest.update(np.packbits(opportunity, axis=None).tobytes())
    digest.update(np.packbits(informative, axis=None).tobytes())
    digest.update(capacity_reports.to_bytes(2, "big"))
    digest.update(credit_period_steps.to_bytes(2, "big"))
    return BudgetedActionTrace(
        trace,
        opportunity,
        informative,
        capacity_reports,
        credit_period_steps,
        digest.hexdigest(),
    )


def decode_budgeted_action_trace(
    values: np.ndarray,
    model: FieldModel,
    budgeted: BudgetedActionTrace,
    decoder: str,
    *,
    block_steps: int,
    retain_squared_error: bool = False,
) -> DecodeResult:
    return decode_action_trace(
        values,
        model,
        budgeted.trace,
        decoder,
        block_steps=block_steps,
        retain_squared_error=retain_squared_error,
        informative_silence=budgeted.informative_silence,
        scheduled_opportunities=budgeted.opportunity,
    )


__all__ = [
    "BUDGETED_SELECTORS",
    "BudgetedActionTrace",
    "build_budgeted_action_trace",
    "decode_budgeted_action_trace",
    "replay_credit_opportunities",
]
