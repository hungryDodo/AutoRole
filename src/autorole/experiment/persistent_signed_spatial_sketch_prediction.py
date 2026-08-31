"""Fixed scientific prediction rows for the spatial-sketch step-end cut."""

from __future__ import annotations

from dataclasses import dataclass
import math

from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    STEP_DURATION_US,
    STEP_END_ISSUE_CUT,
    StepEndSinkInput,
)


COMPUTE_HOLD = "node0_exact_decoder_compute_unavailable_external_hold"
INVALID_INPUT_HOLD = "no_decodable_current_spatial_input_external_hold"


def _sha(value: str, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    try:
        canonical = bytes.fromhex(value).hex()
    except ValueError as error:
        raise ValueError(f"{name} must be a lowercase SHA-256") from error
    if canonical != value:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _values(values: tuple[int, ...], node_count: int) -> tuple[int, ...]:
    result = tuple(values)
    if len(result) != node_count or any(
        type(value) is not int or not -127 <= value <= 127 for value in result
    ):
        raise ValueError("prediction must contain one signed Q7 value per node")
    return result


@dataclass(frozen=True)
class SpatialStepEndPrediction:
    target_step: int
    consumer_node: int
    consumer_compute_realized: bool
    decoder_input_valid: bool
    issued: bool
    issued_cut: str | None
    hold_reason: str | None
    application_age_steps: int
    decoder_reset: bool
    transport_deadline_us: int
    prediction_time_us: int
    tree_sha256: str
    decoder_sha256: str
    contributor_count: int
    maximum_contribution_age: int
    saturated_input: bool
    values_q7: tuple[int, ...]

    def __post_init__(self) -> None:
        integer_fields = (
            "target_step", "application_age_steps", "transport_deadline_us",
            "prediction_time_us", "contributor_count", "maximum_contribution_age",
        )
        if any(type(getattr(self, name)) is not int or getattr(self, name) < 0 for name in integer_fields):
            raise ValueError("prediction counters must be non-negative integers")
        if self.consumer_node != 0:
            raise ValueError("the fixed prediction consumer is node 0")
        for name in (
            "consumer_compute_realized", "decoder_input_valid", "issued",
            "decoder_reset", "saturated_input",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.issued != (self.consumer_compute_realized and self.decoder_input_valid):
            raise ValueError("issue requires both exact compute and a valid decoder input")
        if self.issued:
            if self.issued_cut != STEP_END_ISSUE_CUT or self.hold_reason is not None:
                raise ValueError("issued prediction must use the exact step-end cut")
            if self.contributor_count < 1 or self.saturated_input:
                raise ValueError("issued prediction requires non-saturated contributors")
            if self.application_age_steps != self.maximum_contribution_age:
                raise ValueError("issued application age must equal contribution age")
        else:
            expected = COMPUTE_HOLD if not self.consumer_compute_realized else INVALID_INPUT_HOLD
            if self.issued_cut is not None or self.hold_reason != expected:
                raise ValueError("held prediction reason differs from its failed condition")
            if self.application_age_steps < 1:
                raise ValueError("held prediction age must be positive")
        deadline = self.target_step * STEP_DURATION_US + 95_000
        if self.transport_deadline_us != deadline or self.prediction_time_us != deadline + 5_000:
            raise ValueError("prediction does not preserve the 95 ms + 5 ms step-end cut")
        _sha(self.tree_sha256, "tree_sha256")
        _sha(self.decoder_sha256, "decoder_sha256")
        object.__setattr__(self, "values_q7", _values(self.values_q7, 20))


@dataclass(frozen=True)
class SpatialPredictionAvailability:
    target_steps: int
    issued_steps: int
    failed_target_steps: int
    unavailable_target_steps: tuple[int, ...]
    application_age_steps: tuple[int, ...]
    p99_application_age_steps: int
    failure_rate: float

    def __post_init__(self) -> None:
        unavailable = tuple(self.unavailable_target_steps)
        ages = tuple(self.application_age_steps)
        if (
            self.target_steps != 64
            or self.issued_steps + self.failed_target_steps != self.target_steps
            or len(unavailable) != self.failed_target_steps
            or tuple(sorted(set(unavailable))) != unavailable
            or len(ages) != self.target_steps
            or any(type(age) is not int or age < 0 for age in ages)
        ):
            raise ValueError("prediction availability must cover the exact 64-step roster")
        rank = sorted(ages)[max(0, math.ceil(0.99 * len(ages)) - 1)]
        expected = self.failed_target_steps / self.target_steps
        if (
            self.p99_application_age_steps != rank
            or not math.isfinite(self.failure_rate)
            or self.failure_rate != expected
        ):
            raise ValueError("prediction availability summary is inconsistent")
        object.__setattr__(self, "unavailable_target_steps", unavailable)
        object.__setattr__(self, "application_age_steps", ages)


class ScientificPredictionRegistry:
    """Append-only fixed decoder output; no caller-supplied callback is accepted."""

    __slots__ = (
        "node_count", "steps", "tree_sha256", "decoder_sha256", "_rows",
        "_values", "_age",
    )

    def __init__(
        self, node_count: int, steps: int, *, tree_sha256: str, decoder_sha256: str
    ) -> None:
        if node_count != 20 or steps != 64:
            raise ValueError("scientific spatial prediction is frozen to N=20,T=64")
        self.node_count = node_count
        self.steps = steps
        self.tree_sha256 = _sha(tree_sha256, "tree_sha256")
        self.decoder_sha256 = _sha(decoder_sha256, "decoder_sha256")
        self._rows: list[SpatialStepEndPrediction] = []
        self._values = (0,) * node_count
        self._age = 0

    def append(
        self,
        sink_input: StepEndSinkInput,
        *,
        decoded_values_q7: tuple[int, ...] | None,
        contributor_count: int,
        maximum_contribution_age: int,
        saturated_input: bool,
    ) -> SpatialStepEndPrediction:
        if not isinstance(sink_input, StepEndSinkInput):
            raise TypeError("scientific registry accepts only the narrow step-end DTO")
        step = len(self._rows)
        if sink_input.step != step or step >= self.steps:
            raise ValueError("scientific predictions must be consecutive from step zero")
        if sink_input.public_tree_sha256 != self.tree_sha256:
            raise ValueError("step-end input tree differs from the fixed registry")
        if sink_input.public_basis_sha256 != self.decoder_sha256:
            raise ValueError("step-end input decoder differs from the fixed registry")
        if sink_input.local_reset:
            prior_values = (0,) * self.node_count
            prior_age = 0
        else:
            prior_values = self._values
            prior_age = self._age
        valid = decoded_values_q7 is not None and not saturated_input
        issued = sink_input.consumer_compute_realized and valid
        if issued:
            values = _values(decoded_values_q7, self.node_count)  # type: ignore[arg-type]
            age = maximum_contribution_age
            issued_cut = STEP_END_ISSUE_CUT
            hold_reason = None
        else:
            values = prior_values
            age = prior_age + 1
            issued_cut = None
            hold_reason = (
                COMPUTE_HOLD
                if not sink_input.consumer_compute_realized
                else INVALID_INPUT_HOLD
            )
        row = SpatialStepEndPrediction(
            target_step=step,
            consumer_node=0,
            consumer_compute_realized=sink_input.consumer_compute_realized,
            decoder_input_valid=valid,
            issued=issued,
            issued_cut=issued_cut,
            hold_reason=hold_reason,
            application_age_steps=age,
            decoder_reset=sink_input.local_reset,
            transport_deadline_us=sink_input.transport_deadline_us,
            prediction_time_us=sink_input.prediction_time_us,
            tree_sha256=self.tree_sha256,
            decoder_sha256=self.decoder_sha256,
            contributor_count=contributor_count,
            maximum_contribution_age=maximum_contribution_age,
            saturated_input=saturated_input,
            values_q7=values,
        )
        self._rows.append(row)
        self._values = values
        self._age = age
        return row

    def complete(self) -> tuple[SpatialStepEndPrediction, ...]:
        rows = tuple(self._rows)
        if len(rows) != self.steps:
            raise RuntimeError("scientific prediction roster is incomplete")
        return rows


def summarize_spatial_prediction_availability(
    rows: tuple[SpatialStepEndPrediction, ...],
) -> SpatialPredictionAvailability:
    if len(rows) != 64 or tuple(row.target_step for row in rows) != tuple(range(64)):
        raise ValueError("prediction summary requires the exact consecutive roster")
    unavailable = tuple(row.target_step for row in rows if not row.issued)
    ages = tuple(row.application_age_steps for row in rows)
    return SpatialPredictionAvailability(
        target_steps=64,
        issued_steps=64 - len(unavailable),
        failed_target_steps=len(unavailable),
        unavailable_target_steps=unavailable,
        application_age_steps=ages,
        p99_application_age_steps=sorted(ages)[math.ceil(0.99 * len(ages)) - 1],
        failure_rate=len(unavailable) / 64,
    )


__all__ = [
    "COMPUTE_HOLD",
    "INVALID_INPUT_HOLD",
    "ScientificPredictionRegistry",
    "SpatialPredictionAvailability",
    "SpatialStepEndPrediction",
    "summarize_spatial_prediction_availability",
]
