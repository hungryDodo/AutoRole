"""Atomic fixed-sink prediction registry for signed reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
import math

from autorole.experiment.persistent_signed_headroom_contract import FROZEN_STEPS


ISSUED_CUT = "node0_post_sense_before_fast_decision"
UNAVAILABLE_HOLD = "external_consumer_unavailable_hold_before_fast_decision"
PREDICTION_PROTOCOL = (
    "node0_post_sense_issue_else_external_unavailable_hold_before_fast_decision"
)


@dataclass(frozen=True)
class FrozenSinkPrediction:
    """One target row, either issued by node 0 or externally held while absent."""

    target_step: int
    consumer_node: int
    consumer_available: bool
    issued: bool
    issued_cut: str | None
    hold_reason: str | None
    application_age_steps: int
    values_q7: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.target_step) is not int or self.target_step < 0:
            raise ValueError("target_step must be non-negative")
        if self.consumer_node != 0:
            raise ValueError("the only primary prediction consumer is node 0")
        if type(self.consumer_available) is not bool or type(self.issued) is not bool:
            raise ValueError("prediction availability flags must be booleans")
        if type(self.application_age_steps) is not int or self.application_age_steps < 0:
            raise ValueError("application_age_steps must be non-negative")
        if self.consumer_available:
            if (
                not self.issued
                or self.issued_cut != ISSUED_CUT
                or self.hold_reason is not None
                or self.application_age_steps != 0
            ):
                raise ValueError("an available consumer must issue exactly at its causal cut")
        elif (
            self.issued
            or self.issued_cut is not None
            or self.hold_reason != UNAVAILABLE_HOLD
            or self.application_age_steps < 1
        ):
            raise ValueError("an unavailable consumer must use the external hold protocol")
        values = tuple(self.values_q7)
        if not values or any(
            type(value) is not int or not -127 <= value <= 127 for value in values
        ):
            raise ValueError("values_q7 must be finite signed Q7 integers")
        object.__setattr__(self, "values_q7", values)


@dataclass(frozen=True)
class PredictionAvailability:
    """All-target issue failures and held-application age at the fixed sink."""

    target_steps: int
    issued_steps: int
    failed_target_steps: int
    unavailable_target_steps: tuple[int, ...]
    application_age_steps: tuple[int, ...]
    p99_application_age_steps: int
    failure_rate: float

    def __post_init__(self) -> None:
        _validate_availability(self, exact_steps=FROZEN_STEPS)


@dataclass(frozen=True)
class EngineeringPredictionAvailability(PredictionAvailability):
    """Shape-generic counterpart that is structurally admission-ineligible."""

    def __post_init__(self) -> None:
        _validate_availability(self, exact_steps=None)


def _validate_availability(
    value: PredictionAvailability, *, exact_steps: int | None
) -> None:
    unavailable = tuple(value.unavailable_target_steps)
    ages = tuple(value.application_age_steps)
    if (
        type(value.target_steps) is not int
        or value.target_steps < 1
        or (exact_steps is not None and value.target_steps != exact_steps)
        or type(value.issued_steps) is not int
        or type(value.failed_target_steps) is not int
        or value.issued_steps + value.failed_target_steps != value.target_steps
        or len(unavailable) != value.failed_target_steps
        or tuple(sorted(set(unavailable))) != unavailable
        or any(not 0 <= step < value.target_steps for step in unavailable)
        or len(ages) != value.target_steps
        or any(type(age) is not int or age < 0 for age in ages)
    ):
        raise ValueError("prediction availability population is inconsistent")
    positive_steps = tuple(index for index, age in enumerate(ages) if age > 0)
    if (
        positive_steps != unavailable
        or len(ages) - len(positive_steps) != value.issued_steps
    ):
        raise ValueError("issued and unavailable application ages must agree exactly")
    prior_age = 0
    for age in ages:
        expected = prior_age + 1 if age else 0
        if age != expected:
            raise ValueError("held application age must increment until the next issue")
        prior_age = age
    rank = sorted(ages)[max(0, math.ceil(0.99 * len(ages)) - 1)]
    expected = value.failed_target_steps / value.target_steps
    if (
        value.p99_application_age_steps != rank
        or not math.isfinite(value.failure_rate)
        or value.failure_rate != expected
    ):
        raise ValueError("prediction availability summary is inconsistent")
    object.__setattr__(value, "unavailable_target_steps", unavailable)
    object.__setattr__(value, "application_age_steps", ages)


def summarize_prediction_availability(
    rows: tuple[FrozenSinkPrediction, ...], *, scientific: bool
) -> PredictionAvailability | EngineeringPredictionAvailability:
    unavailable = tuple(row.target_step for row in rows if not row.consumer_available)
    ages = tuple(row.application_age_steps for row in rows)
    rank = sorted(ages)[max(0, math.ceil(0.99 * len(ages)) - 1)]
    result_type = (
        PredictionAvailability if scientific else EngineeringPredictionAvailability
    )
    return result_type(
        target_steps=len(rows),
        issued_steps=len(rows) - len(unavailable),
        failed_target_steps=len(unavailable),
        unavailable_target_steps=unavailable,
        application_age_steps=ages,
        p99_application_age_steps=rank,
        failure_rate=len(unavailable) / len(rows),
    )


def validate_prediction_roster(
    rows: tuple[FrozenSinkPrediction, ...], *, node_count: int, steps: int
) -> None:
    """Validate cross-row hold provenance and the full all-step denominator."""

    if len(rows) != steps or tuple(row.target_step for row in rows) != tuple(range(steps)):
        raise ValueError("prediction roster must cover every consecutive target step")
    prior_values = (0,) * node_count
    prior_age = 0
    for row in rows:
        if not isinstance(row, FrozenSinkPrediction) or len(row.values_q7) != node_count:
            raise ValueError("prediction rows must match the frozen node count")
        if row.issued:
            prior_values = row.values_q7
            prior_age = 0
        else:
            expected_age = prior_age + 1
            if row.values_q7 != prior_values or row.application_age_steps != expected_age:
                raise ValueError("unavailable rows must hold the last committed prediction")
            prior_age = expected_age


class _PredictionRegistry:
    """Append-only rows, with commit provenance shared by runtime and evaluator."""

    __slots__ = ("node_count", "steps", "__rows", "__committed")

    def __init__(self, node_count: int, steps: int) -> None:
        if type(node_count) is not int or node_count < 1:
            raise ValueError("node_count must be positive")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be positive")
        self.node_count = node_count
        self.steps = steps
        self.__rows: list[FrozenSinkPrediction] = []
        self.__committed = 0

    def _require_cut(self, *, step: int, phase: str) -> None:
        if phase != "post_sense":
            raise RuntimeError("prediction can freeze only at the post-sense cut")
        if step != self.__committed or len(self.__rows) != self.__committed:
            raise ValueError("prediction target must be the unique current episode step")

    def freeze_issued(
        self,
        values_q7: tuple[int, ...],
        *,
        step: int,
        phase: str,
        consumer_available: bool,
    ) -> FrozenSinkPrediction:
        self._require_cut(step=step, phase=phase)
        if consumer_available is not True:
            raise RuntimeError("node 0 cannot issue while its local action did not realize")
        row = FrozenSinkPrediction(
            target_step=step,
            consumer_node=0,
            consumer_available=True,
            issued=True,
            issued_cut=ISSUED_CUT,
            hold_reason=None,
            application_age_steps=0,
            values_q7=tuple(values_q7),
        )
        if len(row.values_q7) != self.node_count:
            raise ValueError("prediction row must contain one value per node")
        self.__rows.append(row)
        return row

    def freeze_unavailable(
        self, *, step: int, phase: str, consumer_available: bool
    ) -> FrozenSinkPrediction:
        self._require_cut(step=step, phase=phase)
        if consumer_available is not False:
            raise RuntimeError("external hold is legal only while node 0 is unavailable")
        prior = self.__rows[-1] if self.__rows else None
        values = prior.values_q7 if prior is not None else (0,) * self.node_count
        age = prior.application_age_steps + 1 if prior is not None else 1
        row = FrozenSinkPrediction(
            target_step=step,
            consumer_node=0,
            consumer_available=False,
            issued=False,
            issued_cut=None,
            hold_reason=UNAVAILABLE_HOLD,
            application_age_steps=age,
            values_q7=values,
        )
        self.__rows.append(row)
        return row

    def require_step(self, step: int) -> None:
        if len(self.__rows) != step + 1 or self.__rows[-1].target_step != step:
            raise RuntimeError("freeze the current prediction or unavailable hold before fast commit")

    @property
    def started(self) -> bool:
        return bool(self.__rows or self.__committed)

    def mark_committed(self, step: int) -> None:
        self.require_step(step)
        if self.__committed != step:
            raise RuntimeError("prediction commits must be consecutive")
        self.__committed += 1

    def complete(self) -> tuple[FrozenSinkPrediction, ...]:
        rows = tuple(self.__rows)
        if self.__committed != self.steps:
            raise RuntimeError("prediction registry is incomplete or uncommitted")
        validate_prediction_roster(rows, node_count=self.node_count, steps=self.steps)
        return rows

    def complete_if_started(self) -> tuple[FrozenSinkPrediction, ...] | None:
        return self.complete() if self.started else None


__all__ = [
    "ISSUED_CUT", "PREDICTION_PROTOCOL", "UNAVAILABLE_HOLD", "FrozenSinkPrediction",
    "EngineeringPredictionAvailability", "PredictionAvailability",
    "summarize_prediction_availability",
    "validate_prediction_roster",
]
