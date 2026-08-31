"""Typed whole-arm admission evidence and gates for event-region headroom."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from autorole.experiment.persistent_event_region_headroom import (
    CONTROL_ARMS,
    PHYSICAL_GATE_AXES,
    PLANNED_GATE_AXES,
    REALIZED_GATE_AXES,
    REQUESTED_GATE_AXES,
    RESULT_ARMS,
    TARGET_ARM,
    EventHeadroomContract,
    TrainCase,
)


@dataclass(frozen=True)
class TaskDenominators:
    presence_steps: int
    node_region_values: int
    iou_all_steps: int
    iou_active_steps: int
    localization_active_steps: int
    sensor_recovery_intervals: int
    node_recovery_intervals: int
    link_recovery_intervals: int
    task_availability_steps: int

    def __post_init__(self) -> None:
        if any(type(getattr(self, name)) is not int or getattr(self, name) < 0 for name in self.__dataclass_fields__):
            raise ValueError("task denominators must be non-negative integers")

    def validate_case(self, case: TrainCase) -> None:
        expected = TaskDenominators(
            64, 1280, 64, case.expected_active_steps, case.expected_active_steps,
            case.expected_sensor_intervals, case.expected_node_intervals,
            case.expected_link_intervals, 64,
        )
        if self != expected:
            raise ValueError("task denominators differ from the frozen case roster")


@dataclass(frozen=True)
class PredictionAvailability:
    target_steps: int
    issued_steps: int
    failed_target_steps: int
    application_age: tuple[int, ...]
    p99_application_age: int
    maximum_application_age: int

    def __post_init__(self) -> None:
        ages = tuple(self.application_age)
        if (
            self.target_steps != 64
            or type(self.issued_steps) is not int
            or type(self.failed_target_steps) is not int
            or self.issued_steps + self.failed_target_steps != self.target_steps
            or len(ages) != self.target_steps
            or any(type(value) is not int or value < 0 for value in ages)
            or sum(value == 0 for value in ages) != self.issued_steps
            or sum(value > 0 for value in ages) != self.failed_target_steps
            or self.p99_application_age != _nearest_rank(ages, 0.99)
            or self.maximum_application_age != max(ages)
        ):
            raise ValueError("prediction availability must retain its exact all-step population")
        object.__setattr__(self, "application_age", ages)

    @property
    def failure_rate(self) -> float:
        return self.failed_target_steps / self.target_steps


@dataclass(frozen=True)
class ArmCaseResult:
    arm: str
    case_id: str
    contract_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    action_trace_sha256: str
    transport_trace_sha256: str
    censor_deadline_us: int
    primary_loss: float
    denominators: TaskDenominators
    prediction_availability: PredictionAvailability
    requested_work: tuple[tuple[str, int], ...]
    realized_work: tuple[tuple[str, int], ...]
    planned_work: tuple[tuple[str, int], ...]
    physical_work: tuple[tuple[str, int], ...]
    failure_censored_latency_us: tuple[int, ...]
    submitted_routes: int
    delivered_routes: int

    def __post_init__(self) -> None:
        if self.arm not in RESULT_ARMS:
            raise ValueError("only paid result arms can construct ArmCaseResult")
        _sha(self.contract_sha256, "contract_sha256")
        _sha(self.environment_sha256, "environment_sha256")
        _sha(self.episode_spec_sha256, "episode_spec_sha256")
        _sha(self.action_trace_sha256, "action_trace_sha256")
        _sha(self.transport_trace_sha256, "transport_trace_sha256")
        if type(self.censor_deadline_us) is not int or self.censor_deadline_us != 100000:
            raise ValueError("censor deadline must be the frozen episode step duration")
        if not math.isfinite(float(self.primary_loss)) or self.primary_loss < 0.0:
            raise ValueError("primary_loss must be finite and non-negative")
        if not isinstance(self.denominators, TaskDenominators) or not isinstance(
            self.prediction_availability, PredictionAvailability
        ):
            raise TypeError("typed denominator and prediction availability summaries are required")
        _axis_tuple(self.requested_work, REQUESTED_GATE_AXES, "requested_work")
        _axis_tuple(self.realized_work, REALIZED_GATE_AXES, "realized_work")
        _axis_tuple(self.planned_work, PLANNED_GATE_AXES, "planned_work")
        _axis_tuple(self.physical_work, PHYSICAL_GATE_AXES, "physical_work")
        if any(type(value) is not int or value < 0 for value in self.failure_censored_latency_us):
            raise ValueError("latency values must be non-negative integers")
        if (
            type(self.submitted_routes) is not int
            or type(self.delivered_routes) is not int
            or not 0 <= self.delivered_routes <= self.submitted_routes
            or self.submitted_routes != len(self.failure_censored_latency_us)
            or self.submitted_routes == 0
        ):
            raise ValueError("route counts must be nonzero, ordered, and full-denominator")

    @property
    def route_failure_rate(self) -> float:
        return (self.submitted_routes - self.delivered_routes) / self.submitted_routes


def evaluate_admission(
    contract: EventHeadroomContract, results: Sequence[ArmCaseResult]
) -> dict[str, object]:
    """Use one paired whole-control arm for every casewise and aggregate gate."""

    contract.require_actual_authority()
    rows = tuple(results)
    if any(not isinstance(row, ArmCaseResult) for row in rows):
        raise TypeError("admission accepts ArmCaseResult values only")
    expected = {
        (case.case_id, arm) for case in contract.admission_cases for arm in RESULT_ARMS
    }
    keyed = {(row.case_id, row.arm): row for row in rows}
    if set(keyed) != expected or len(keyed) != len(rows):
        raise ValueError("admission requires exactly the paid arm/case roster")
    if any(row.contract_sha256 != contract.document_sha256 for row in rows):
        raise ValueError("every result must bind the exact authorized contract SHA")

    references: list[ArmCaseResult] = []
    targets: list[ArmCaseResult] = []
    messages: list[ArmCaseResult] = []
    persistence: list[ArmCaseResult] = []
    case_rows: list[dict[str, object]] = []
    for case in contract.admission_cases:
        paired = tuple(keyed[(case.case_id, arm)] for arm in RESULT_ARMS)
        for row in paired:
            row.denominators.validate_case(case)
        if len({row.environment_sha256 for row in paired}) != 1:
            raise ValueError("all arms in one case must share one environment manifest")
        if len({(row.episode_spec_sha256, row.censor_deadline_us) for row in paired}) != 1:
            raise ValueError("all arms in one case must share one episode spec/deadline")
        if len({row.denominators for row in paired}) != 1:
            raise ValueError("all arms in one case must share exact task denominators")
        controls = [keyed[(case.case_id, name)] for name in CONTROL_ARMS]
        reference = min(
            controls, key=lambda row: (row.primary_loss, CONTROL_ARMS.index(row.arm))
        )
        target = keyed[(case.case_id, TARGET_ARM)]
        message = keyed[(case.case_id, "no_messages")]
        direct = keyed[(case.case_id, "matched_direct")]
        _validate_message_replay_pair(target, message)
        if reference.primary_loss <= 0.0:
            raise ValueError("reference loss must be positive for relative headroom")
        gain = (reference.primary_loss - target.primary_loss) / reference.primary_loss
        case_gap = reference.primary_loss - target.primary_loss
        message_removed_case = (
            (message.primary_loss - target.primary_loss) / case_gap
            if case_gap > 0.0 else 0.0
        )
        persistence_removed_case = (
            (direct.primary_loss - target.primary_loss) / case_gap
            if case_gap > 0.0 else 0.0
        )
        noninferiority = _case_noninferiority(target, reference)
        references.append(reference); targets.append(target)
        messages.append(message)
        persistence.append(direct)
        case_rows.append({
            "case_id": case.case_id,
            "reference_arm": reference.arm,
            "reference_is_outcome_aware_envelope": True,
            "target_loss": target.primary_loss,
            "reference_loss": reference.primary_loss,
            "gain_fraction": gain,
            "passes_15_percent": gain >= 0.15,
            "message_gain_removed_fraction": message_removed_case,
            "persistence_gain_removed_fraction": persistence_removed_case,
            "noninferiority": noninferiority,
        })

    layer_specs = (
        ("requested", "requested_work", REQUESTED_GATE_AXES),
        ("realized", "realized_work", REALIZED_GATE_AXES),
        ("planned", "planned_work", PLANNED_GATE_AXES),
        ("physical", "physical_work", PHYSICAL_GATE_AXES),
    )
    aggregate: dict[str, dict[str, object]] = {}
    for label, attribute, axes in layer_specs:
        target_values = _sum_axes(targets, attribute, axes)
        reference_values = _sum_axes(references, attribute, axes)
        aggregate[label] = {
            "target": target_values,
            "reference": reference_values,
            "axis_pass": {
                name: target_values[name] <= reference_values[name] for name in axes
            },
        }
    target_latency = tuple(value for row in targets for value in row.failure_censored_latency_us)
    reference_latency = tuple(value for row in references for value in row.failure_censored_latency_us)
    target_route_failure = _route_failure(targets)
    reference_route_failure = _route_failure(references)
    target_ages = tuple(value for row in targets for value in row.prediction_availability.application_age)
    reference_ages = tuple(value for row in references for value in row.prediction_availability.application_age)
    target_issue_failure = sum(row.prediction_availability.failed_target_steps for row in targets) / len(target_ages)
    reference_issue_failure = sum(row.prediction_availability.failed_target_steps for row in references) / len(reference_ages)
    reference_loss_sum = math.fsum(row.primary_loss for row in references)
    target_loss_sum = math.fsum(row.primary_loss for row in targets)
    gap = reference_loss_sum - target_loss_sum
    aggregate_task_gain = gap / reference_loss_sum
    message_removed = _removed_gain(messages, targets, gap)
    persistence_removed = _removed_gain(persistence, targets, gap)
    message_removal_case_wins = sum(
        float(row["message_gain_removed_fraction"]) >= 0.10 for row in case_rows
    )
    persistence_removal_case_wins = sum(
        float(row["persistence_gain_removed_fraction"]) >= 0.10 for row in case_rows
    )
    gates = {
        "paired_case_wins": sum(bool(row["passes_15_percent"]) for row in case_rows) >= 5,
        "aggregate_task_gain_15_percent": aggregate_task_gain >= 0.15,
        "casewise_noninferiority": all(
            all(row["noninferiority"].values()) for row in case_rows  # type: ignore[union-attr]
        ),
        **{
            f"{label}_work_noninferior": all(values["axis_pass"].values())
            for label, values in aggregate.items()
        },
        "failure_censored_p99_noninferior": _nearest_rank(target_latency, 0.99) <= _nearest_rank(reference_latency, 0.99),
        "failure_rate_noninferior": target_route_failure <= reference_route_failure,
        "prediction_age_noninferior": (
            _nearest_rank(target_ages, 0.99) <= _nearest_rank(reference_ages, 0.99)
            and max(target_ages) <= max(reference_ages)
        ),
        "prediction_failure_noninferior": target_issue_failure <= reference_issue_failure,
        "messages_remove_ten_percent_gain": message_removed >= 0.10,
        "messages_remove_ten_percent_gain_in_five_cases": (
            message_removal_case_wins >= 5
        ),
        "persistence_removes_ten_percent_gain": persistence_removed >= 0.10,
        "persistence_removes_ten_percent_gain_in_five_cases": (
            persistence_removal_case_wins >= 5
        ),
    }
    return {
        "schema": "autorole.persistent-event-region-headroom-admission.v1",
        "decision": "GO_DESIGN" if all(gates.values()) else "STOP",
        "target_arm": TARGET_ARM,
        "case_results": case_rows,
        "gates": gates,
        "work_layers": aggregate,
        "target_pooled_p99_us": _nearest_rank(target_latency, 0.99),
        "reference_pooled_p99_us": _nearest_rank(reference_latency, 0.99),
        "target_route_failure_rate": target_route_failure,
        "reference_route_failure_rate": reference_route_failure,
        "target_prediction_p99_age": _nearest_rank(target_ages, 0.99),
        "reference_prediction_p99_age": _nearest_rank(reference_ages, 0.99),
        "target_prediction_failure_rate": target_issue_failure,
        "reference_prediction_failure_rate": reference_issue_failure,
        "aggregate_task_gain_fraction": aggregate_task_gain,
        "message_gain_removed_fraction": message_removed,
        "message_gain_removed_passing_cases": message_removal_case_wins,
        "persistence_gain_removed_fraction": persistence_removed,
        "persistence_gain_removed_passing_cases": persistence_removal_case_wins,
        "reference_boundary": (
            "per-case lowest-loss whole declared control supplies its own task, work, "
            "availability, failures and latency; outcome-aware and not deployable"
        ),
    }


def _case_noninferiority(
    target: ArmCaseResult, reference: ArmCaseResult,
) -> dict[str, bool]:
    result = {}
    for label, attribute, axes in (
        ("requested", "requested_work", REQUESTED_GATE_AXES),
        ("realized", "realized_work", REALIZED_GATE_AXES),
        ("planned", "planned_work", PLANNED_GATE_AXES),
        ("physical", "physical_work", PHYSICAL_GATE_AXES),
    ):
        left, right = dict(getattr(target, attribute)), dict(getattr(reference, attribute))
        result[f"{label}_work"] = all(left[name] <= right[name] for name in axes)
    result["route_latency"] = _nearest_rank(target.failure_censored_latency_us, 0.99) <= _nearest_rank(reference.failure_censored_latency_us, 0.99)
    result["route_failure"] = target.route_failure_rate <= reference.route_failure_rate
    left, right = target.prediction_availability, reference.prediction_availability
    result["prediction_age"] = (
        left.p99_application_age <= right.p99_application_age
        and left.maximum_application_age <= right.maximum_application_age
    )
    result["prediction_failure"] = left.failure_rate <= right.failure_rate
    return result


def _validate_message_replay_pair(
    target: ArmCaseResult, intervention: ArmCaseResult,
) -> None:
    exact_fields = (
        "environment_sha256", "episode_spec_sha256", "censor_deadline_us",
        "action_trace_sha256", "transport_trace_sha256", "denominators",
        "prediction_availability", "requested_work", "realized_work",
        "planned_work", "physical_work", "failure_censored_latency_us",
        "submitted_routes", "delivered_routes",
    )
    if any(getattr(target, name) != getattr(intervention, name) for name in exact_fields):
        raise ValueError(
            "no_messages must be the exact target action/transport/work replay"
        )


def _sha(value: str, label: str) -> None:
    try:
        if len(value) != 64 or bytes.fromhex(value).hex() != value:
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be canonical SHA-256 hex") from error


def _axis_tuple(values, names: tuple[str, ...], label: str) -> None:
    if tuple(name for name, _ in values) != names or any(
        type(value) is not int or value < 0 for _, value in values
    ):
        raise ValueError(f"{label} must contain its exact non-negative axis roster")


def _sum_axes(rows, attribute: str, names: tuple[str, ...]) -> dict[str, int]:
    return {name: sum(dict(getattr(row, attribute))[name] for row in rows) for name in names}


def _route_failure(rows: Sequence[ArmCaseResult]) -> float:
    return sum(row.submitted_routes - row.delivered_routes for row in rows) / sum(
        row.submitted_routes for row in rows
    )


def _removed_gain(ablation, target, gap: float) -> float:
    if gap <= 0.0:
        return 0.0
    return (
        math.fsum(row.primary_loss for row in ablation)
        - math.fsum(row.primary_loss for row in target)
    ) / gap


def _nearest_rank(values: Sequence[int], fraction: float) -> int:
    ordered = sorted(int(value) for value in values)
    if not ordered or any(value < 0 for value in ordered):
        raise ValueError("nearest-rank population must be nonempty and non-negative")
    return ordered[math.ceil(fraction * len(ordered)) - 1]


__all__ = [
    "ArmCaseResult", "PredictionAvailability", "TaskDenominators",
    "evaluate_admission",
]
