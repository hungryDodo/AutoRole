"""Whole-arm work and task gate for the causal kernel-filter tune."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    KernelCandidate,
    KernelFilterContract,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KERNEL_ARM,
    STATIC_ARM,
    KernelArmResult,
    KernelTraceBundle,
    require_issued_kernel_bundles,
    require_issued_kernel_rows,
)


THRESHOLD = 0.15


def _relative_gain(baseline: float, candidate: float) -> float:
    if baseline < 0.0 or candidate < 0.0:
        raise ValueError("task MSE must be non-negative")
    if baseline == 0.0:
        return 0.0 if candidate == 0.0 else -1.0
    return (baseline - candidate) / baseline


def _finite_nonnegative(value: object, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if result < 0.0 or (positive and result == 0.0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return result


def _fields_nonincrease(left: object, right: object) -> bool:
    return all(
        getattr(left, field) <= getattr(right, field)
        for field in left.__dataclass_fields__  # type: ignore[attr-defined]
    )


def _work_nonincrease(candidate: KernelArmResult, reference: KernelArmResult) -> bool:
    return bool(
        _fields_nonincrease(candidate.requested, reference.requested)
        and _fields_nonincrease(candidate.realized, reference.realized)
        and _fields_nonincrease(candidate.transport, reference.transport)
        and candidate.latency.p99_censored_us <= reference.latency.p99_censored_us
        and candidate.latency.failure_rate <= reference.latency.failure_rate
        and candidate.prediction_availability.p99_application_age_steps
        <= reference.prediction_availability.p99_application_age_steps
        and candidate.prediction_availability.failure_rate
        <= reference.prediction_availability.failure_rate
        and candidate.primitive.padded_target_update_budget
        <= reference.primitive.padded_target_update_budget
    )


@dataclass(frozen=True)
class KernelTuneCase:
    case_id: str
    reference_arm: str
    same_trace_mse: float
    reference_mse: float
    candidate_mse: float
    same_trace_gain: float
    whole_reference_gain: float
    work_nonincrease: bool
    passed: bool

    def __post_init__(self) -> None:
        same = _finite_nonnegative(self.same_trace_mse, "same_trace_mse")
        reference = _finite_nonnegative(self.reference_mse, "reference_mse")
        candidate = _finite_nonnegative(self.candidate_mse, "candidate_mse")
        expected_same = _relative_gain(same, candidate)
        expected_whole = _relative_gain(reference, candidate)
        if (
            not self.case_id
            or self.reference_arm not in CONTROL_ORDER
            or not math.isfinite(self.same_trace_gain)
            or not math.isfinite(self.whole_reference_gain)
            or self.same_trace_gain != expected_same
            or self.whole_reference_gain != expected_whole
            or type(self.work_nonincrease) is not bool
            or self.passed
            != (
                expected_same >= THRESHOLD
                and expected_whole >= THRESHOLD
                and self.work_nonincrease
            )
        ):
            raise ValueError("kernel tune case differs from the frozen predicate")


@dataclass(frozen=True)
class KernelTuneGate:
    decision: str
    selected_candidate: str
    selected_static_reporters: tuple[int, ...]
    cases: tuple[KernelTuneCase, ...]
    passing_cases: int
    aggregate_candidate_mse: float
    aggregate_same_trace_mse: float
    aggregate_whole_reference_mse: float
    aggregate_same_trace_gain: float
    aggregate_whole_reference_gain: float
    aggregate_work_nonincrease: bool

    def __post_init__(self) -> None:
        rows = tuple(self.cases)
        candidate = _finite_nonnegative(
            self.aggregate_candidate_mse, "aggregate_candidate_mse"
        )
        same = _finite_nonnegative(
            self.aggregate_same_trace_mse, "aggregate_same_trace_mse"
        )
        reference = _finite_nonnegative(
            self.aggregate_whole_reference_mse,
            "aggregate_whole_reference_mse",
        )
        expected_same = _relative_gain(same, candidate)
        expected_whole = _relative_gain(reference, candidate)
        if (
            not self.selected_candidate
            or len(self.selected_static_reporters) != 4
            or len(rows) != 2
            or tuple(row.case_id for row in rows) != ("tune_0", "tune_1")
            or self.passing_cases != sum(row.passed for row in rows)
            or self.aggregate_same_trace_gain != expected_same
            or self.aggregate_whole_reference_gain != expected_whole
            or type(self.aggregate_work_nonincrease) is not bool
        ):
            raise ValueError("aggregate kernel tune gate is inconsistent")
        passed = bool(
            self.passing_cases == 2
            and expected_same >= THRESHOLD
            and expected_whole >= THRESHOLD
            and self.aggregate_work_nonincrease
        )
        expected_decision = (
            "PASS_CAUSAL_KERNEL_FILTER_HEADROOM"
            if passed else "STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM"
        )
        if self.decision != expected_decision:
            raise ValueError("kernel tune decision differs from the frozen predicate")
        object.__setattr__(self, "cases", rows)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sum_work(rows: tuple[KernelArmResult, ...], field: str) -> object:
    values = [getattr(row, field) for row in rows]
    cls = type(values[0])
    return cls(**{
        name: sum(getattr(value, name) for value in values)
        for name in values[0].__dataclass_fields__
    })


def _nearest_rank(values: tuple[int, ...]) -> int:
    if not values:
        raise ValueError("pooled latency/age population cannot be empty")
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def _aggregate_guard(
    candidates: tuple[KernelArmResult, ...], references: tuple[KernelArmResult, ...]
) -> bool:
    if not all(
        _fields_nonincrease(_sum_work(candidates, field), _sum_work(references, field))
        for field in ("requested", "realized", "transport")
    ):
        return False
    candidate_delays = tuple(
        value for row in candidates for value in row.latency.censored_delay_us
    )
    reference_delays = tuple(
        value for row in references for value in row.latency.censored_delay_us
    )
    candidate_ages = tuple(
        value
        for row in candidates
        for value in row.prediction_availability.application_age_steps
    )
    reference_ages = tuple(
        value
        for row in references
        for value in row.prediction_availability.application_age_steps
    )
    return bool(
        _nearest_rank(candidate_delays) <= _nearest_rank(reference_delays)
        and sum(row.latency.failed_task_routes for row in candidates)
        / len(candidate_delays)
        <= sum(row.latency.failed_task_routes for row in references)
        / len(reference_delays)
        and _nearest_rank(candidate_ages) <= _nearest_rank(reference_ages)
        and sum(
            row.prediction_availability.failed_target_steps for row in candidates
        )
        / len(candidate_ages)
        <= sum(
            row.prediction_availability.failed_target_steps for row in references
        )
        / len(reference_ages)
        and sum(row.primitive.padded_target_update_budget for row in candidates)
        <= sum(row.primitive.padded_target_update_budget for row in references)
    )


def evaluate_kernel_tune_gate(
    contract: KernelFilterContract,
    bundles: tuple[KernelTraceBundle, ...],
    controls: tuple[KernelArmResult, ...],
    *,
    selected_candidate: KernelCandidate,
    selected_static_reporters: tuple[int, ...],
) -> KernelTuneGate:
    contract.require_tune_authority()
    require_issued_kernel_bundles(bundles)
    require_issued_kernel_rows(controls)
    if not any(selected_candidate is row for row in contract.candidates):
        raise ValueError("selected candidate must be parser-issued")
    if tuple(row.case_id for row in bundles) != tuple(
        case.case_id for case in contract.tune_cases
    ):
        raise ValueError("tune bundles differ from the exact two-case roster")
    expected = tuple(
        (arm, case.case_id)
        for arm in CONTROL_ORDER
        for case in contract.tune_cases
    )
    if tuple((row.arm, row.case_id) for row in controls) != expected:
        raise ValueError("tune controls differ from exact four-by-two roster")
    if any(
        row.case_roster != "tune"
        or row.contract_config_sha256 != contract.config_sha256
        for row in controls
    ) or any(
        bundle.control.case_roster != "tune"
        or bundle.control.contract_config_sha256 != contract.config_sha256
        for bundle in bundles
    ):
        raise ValueError("tune rows belong to another contract or roster")
    static_rows = tuple(row for row in controls if row.arm == STATIC_ARM)
    if any(row.static_reporters != selected_static_reporters for row in static_rows):
        raise ValueError("tune static control differs from fit selection")
    candidates = tuple(
        next(
            row for row in bundle.candidates
            if row.candidate_name == selected_candidate.name
        )
        for bundle in bundles
    )
    same_trace_rows = tuple(bundle.control for bundle in bundles)
    cases, references = [], []
    for case, candidate, same_trace in zip(
        contract.tune_cases, candidates, same_trace_rows
    ):
        paired = tuple(row for row in controls if row.case_id == case.case_id)
        if len({
            (row.environment_sha256, row.episode_spec_sha256, row.tree_sha256)
            for row in paired + (candidate,)
        }) != 1:
            raise ValueError("tune rows are not paired on one exact environment")
        if (
            candidate.trace_binding_sha256 != same_trace.trace_binding_sha256
            or candidate.primitive.padded_target_update_budget
            != same_trace.primitive.padded_target_update_budget
        ):
            raise ValueError("candidate and sample-hold do not share one exact trace")
        reference = min(
            enumerate(paired), key=lambda item: (item[1].task.mse, item[0])
        )[1]
        same_gain = _relative_gain(same_trace.task.mse, candidate.task.mse)
        whole_gain = _relative_gain(reference.task.mse, candidate.task.mse)
        work = _work_nonincrease(candidate, reference)
        cases.append(KernelTuneCase(
            case.case_id,
            reference.arm,
            same_trace.task.mse,
            reference.task.mse,
            candidate.task.mse,
            same_gain,
            whole_gain,
            work,
            same_gain >= THRESHOLD and whole_gain >= THRESHOLD and work,
        ))
        references.append(reference)

    def pooled(rows: tuple[KernelArmResult, ...]) -> float:
        return sum(row.task.squared_error_sum for row in rows) / sum(
            row.task.denominator for row in rows
        )

    candidate_mse = pooled(candidates)
    same_mse = pooled(same_trace_rows)
    reference_mse = pooled(tuple(references))
    same_gain = _relative_gain(same_mse, candidate_mse)
    whole_gain = _relative_gain(reference_mse, candidate_mse)
    aggregate_work = _aggregate_guard(candidates, tuple(references))
    passing = sum(row.passed for row in cases)
    passed = bool(
        passing == 2
        and same_gain >= THRESHOLD
        and whole_gain >= THRESHOLD
        and aggregate_work
    )
    return KernelTuneGate(
        decision=(
            "PASS_CAUSAL_KERNEL_FILTER_HEADROOM"
            if passed else "STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM"
        ),
        selected_candidate=selected_candidate.name,
        selected_static_reporters=selected_static_reporters,
        cases=tuple(cases),
        passing_cases=passing,
        aggregate_candidate_mse=candidate_mse,
        aggregate_same_trace_mse=same_mse,
        aggregate_whole_reference_mse=reference_mse,
        aggregate_same_trace_gain=same_gain,
        aggregate_whole_reference_gain=whole_gain,
        aggregate_work_nonincrease=aggregate_work,
    )


__all__ = ["KernelTuneCase", "KernelTuneGate", "evaluate_kernel_tune_gate"]
