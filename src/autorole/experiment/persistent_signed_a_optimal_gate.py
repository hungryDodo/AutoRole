"""Strict whole-arm gate for the public A-optimal acquisition falsifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from autorole.experiment.persistent_signed_a_optimal_contract import (
    CANDIDATE_ARM,
    COMPLETE_CONTROL_ORDER,
    SAME_TRACE_ARM,
    PublicAOptimalKernelContract,
    require_loaded_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_evaluation import (
    AOptimalArmResult,
    AOptimalTraceBundle,
    require_issued_a_optimal_bundles,
    require_issued_a_optimal_rows,
)


def _gain(baseline: float, candidate: float) -> float:
    if not math.isfinite(baseline) or not math.isfinite(candidate):
        raise ValueError("task MSE must be finite")
    if baseline < 0.0 or candidate < 0.0:
        raise ValueError("task MSE must be non-negative")
    if baseline == 0.0:
        return 0.0 if candidate == 0.0 else -1.0
    return (baseline - candidate) / baseline


def _nearest_rank(values: tuple[int, ...]) -> int:
    if not values:
        raise ValueError("p99 population cannot be empty")
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def _pooled_mse(rows: tuple[AOptimalArmResult, ...]) -> float:
    denominator = sum(row.task.denominator for row in rows)
    if denominator <= 0:
        raise ValueError("pooled task denominator must be positive")
    return sum(row.task.squared_error_sum for row in rows) / denominator


def _metric_map(row: AOptimalArmResult) -> dict[str, float]:
    result = {"task_mse": row.task.mse}
    for group in ("requested", "realized", "transport"):
        value = getattr(row, group)
        for field in value.__dataclass_fields__:
            result[f"{group}.{field}"] = float(getattr(value, field))
    result.update(
        {
            "latency.p99": float(row.latency.p99_censored_us),
            "latency.failure_rate": row.latency.failure_rate,
            "availability.p99_age": float(
                row.prediction_availability.p99_application_age_steps
            ),
            "availability.failure_rate": row.prediction_availability.failure_rate,
            "primitive.padded_updates": float(
                row.primitive.padded_target_update_budget
            ),
        }
    )
    if any(not math.isfinite(value) or value < 0.0 for value in result.values()):
        raise ValueError("Pareto metric must be finite and non-negative")
    return result


def _aggregate_metric_map(rows: tuple[AOptimalArmResult, ...]) -> dict[str, float]:
    if not rows:
        raise ValueError("aggregate metrics require at least one row")
    result = {"task_mse": _pooled_mse(rows)}
    for group in ("requested", "realized", "transport"):
        value = getattr(rows[0], group)
        for field in value.__dataclass_fields__:
            result[f"{group}.{field}"] = float(
                sum(getattr(getattr(row, group), field) for row in rows)
            )
    delays = tuple(value for row in rows for value in row.latency.censored_delay_us)
    ages = tuple(
        value
        for row in rows
        for value in row.prediction_availability.application_age_steps
    )
    result.update(
        {
            "latency.p99": float(_nearest_rank(delays)),
            "latency.failure_rate": (
                sum(row.latency.failed_task_routes for row in rows) / len(delays)
            ),
            "availability.p99_age": float(_nearest_rank(ages)),
            "availability.failure_rate": (
                sum(
                    row.prediction_availability.failed_target_steps for row in rows
                )
                / len(ages)
            ),
            "primitive.padded_updates": float(
                sum(row.primitive.padded_target_update_budget for row in rows)
            ),
        }
    )
    if any(not math.isfinite(value) or value < 0.0 for value in result.values()):
        raise ValueError("aggregate metric must be finite and non-negative")
    return result


def _dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    if set(left) != set(right):
        raise ValueError("Pareto rows use different axes")
    return all(left[key] <= right[key] for key in left) and any(
        left[key] < right[key] for key in left
    )


def _work_guard(
    candidate: dict[str, float], reference: dict[str, float]
) -> tuple[bool, tuple[str, ...]]:
    axes = tuple(key for key in candidate if key != "task_mse")
    if set(candidate) != set(reference):
        raise ValueError("candidate/reference work axes differ")
    failures = tuple(key for key in axes if candidate[key] > reference[key])
    return not failures, failures


def _same_trace(candidate: AOptimalArmResult, control: AOptimalArmResult) -> bool:
    return bool(
        candidate.case_id == control.case_id
        and candidate.environment_sha256 == control.environment_sha256
        and candidate.episode_spec_sha256 == control.episode_spec_sha256
        and candidate.tree_sha256 == control.tree_sha256
        and candidate.action_trace_sha256 == control.action_trace_sha256
        and candidate.trace_binding_sha256 == control.trace_binding_sha256
        and candidate.schedule_sha256 == control.schedule_sha256
        and candidate.schedule_work == control.schedule_work
        and candidate.requested == control.requested
        and candidate.realized == control.realized
        and candidate.transport == control.transport
        and candidate.latency == control.latency
        and candidate.prediction_availability == control.prediction_availability
        and candidate.primitive.padded_target_update_budget
        == control.primitive.padded_target_update_budget
    )


@dataclass(frozen=True)
class WorkGuard:
    passed: bool
    failing_axes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.passed != (not self.failing_axes):
            raise ValueError("work guard boolean differs from its failure roster")
        if len(set(self.failing_axes)) != len(self.failing_axes):
            raise ValueError("work guard axes must be unique")


@dataclass(frozen=True)
class AOptimalCaseGate:
    case_id: str
    strongest_reference_arm: str
    same_trace_mse: float
    strongest_reference_mse: float
    candidate_mse: float
    gain_vs_same_trace: float
    gain_vs_strongest_reference: float
    work_guard: WorkGuard
    pareto_nondominated: bool
    passed: bool

    def __post_init__(self) -> None:
        same = _gain(self.same_trace_mse, self.candidate_mse)
        reference = _gain(self.strongest_reference_mse, self.candidate_mse)
        expected = bool(
            same >= 0.15
            and reference >= 0.15
            and self.work_guard.passed
            and self.pareto_nondominated
        )
        if (
            not self.case_id
            or self.strongest_reference_arm not in COMPLETE_CONTROL_ORDER
            or self.gain_vs_same_trace != same
            or self.gain_vs_strongest_reference != reference
            or type(self.pareto_nondominated) is not bool
            or self.passed != expected
        ):
            raise ValueError("A-optimal case differs from the frozen predicate")


@dataclass(frozen=True)
class AOptimalGate:
    decision: str
    selected_static_sample_hold_reporters: tuple[int, ...]
    selected_static_kernel_reporters: tuple[int, ...]
    cases: tuple[AOptimalCaseGate, ...]
    passing_cases: int
    aggregate_candidate_mse: float
    aggregate_same_trace_mse: float
    aggregate_strongest_reference_mse: float
    aggregate_gain_vs_same_trace: float
    aggregate_gain_vs_strongest_reference: float
    aggregate_work_guard: WorkGuard
    aggregate_pareto_nondominated: bool

    def __post_init__(self) -> None:
        if (
            any(
                len(reporters) != 4
                or tuple(sorted(reporters)) != reporters
                or len(set(reporters)) != 4
                or any(not 1 <= node < 20 for node in reporters)
                for reporters in (
                    self.selected_static_sample_hold_reporters,
                    self.selected_static_kernel_reporters,
                )
            )
            or tuple(row.case_id for row in self.cases)
            != tuple(f"screen_{index}" for index in range(6))
            or self.passing_cases != sum(row.passed for row in self.cases)
            or self.aggregate_gain_vs_same_trace
            != _gain(self.aggregate_same_trace_mse, self.aggregate_candidate_mse)
            or self.aggregate_gain_vs_strongest_reference
            != _gain(
                self.aggregate_strongest_reference_mse,
                self.aggregate_candidate_mse,
            )
        ):
            raise ValueError("A-optimal aggregate gate is inconsistent")
        passed = bool(
            self.passing_cases >= 5
            and self.aggregate_gain_vs_same_trace >= 0.15
            and self.aggregate_gain_vs_strongest_reference >= 0.15
            and self.aggregate_work_guard.passed
            and self.aggregate_pareto_nondominated
        )
        expected = (
            "PASS_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM"
            if passed
            else "STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM"
        )
        if self.decision != expected:
            raise ValueError("A-optimal decision differs from the frozen predicate")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_a_optimal_gate(
    contract: PublicAOptimalKernelContract,
    bundles: tuple[AOptimalTraceBundle, ...],
    controls: tuple[AOptimalArmResult, ...],
    *,
    selected_static_sample_hold_reporters: tuple[int, ...],
    selected_static_kernel_reporters: tuple[int, ...],
) -> AOptimalGate:
    require_loaded_a_optimal_contract(contract)
    contract.require_screen_authority()
    require_issued_a_optimal_bundles(bundles)
    require_issued_a_optimal_rows(controls)
    case_ids = tuple(case.case_id for case in contract.screen_cases)
    if tuple(bundle.case_id for bundle in bundles) != case_ids:
        raise ValueError("candidate bundles differ from the exact screen roster")
    expected = tuple(
        (arm, case_id) for arm in COMPLETE_CONTROL_ORDER for case_id in case_ids
    )
    if tuple((row.arm, row.case_id) for row in controls) != expected:
        raise ValueError("complete controls differ from the exact eight-by-six roster")
    static_selections = {
        "fit_grid_static_reporters_sample_hold_same_cut": (
            selected_static_sample_hold_reporters
        ),
        "fit_grid_static_reporters_kernel_same_cut": (
            selected_static_kernel_reporters
        ),
    }
    if any(
        (
            row.static_reporters != static_selections[row.arm]
            if row.arm in static_selections
            else row.static_reporters is not None
        )
        for row in controls
    ):
        raise ValueError("static controls differ from fit selection")
    candidates = tuple(bundle.candidate for bundle in bundles)
    same_trace = tuple(bundle.sample_hold for bundle in bundles)
    if any(not _same_trace(candidate, same) for candidate, same in zip(candidates, same_trace)):
        raise ValueError("candidate kernel and sample hold do not share one exact trace")

    cases = []
    references = []
    for case_id, candidate, same in zip(case_ids, candidates, same_trace):
        paired = tuple(row for row in controls if row.case_id == case_id)
        if len({
            (row.environment_sha256, row.episode_spec_sha256, row.tree_sha256)
            for row in paired + (candidate,)
        }) != 1:
            raise ValueError("case arms are not paired on one exact environment")
        by_arm = {row.arm: row for row in paired}
        for sample_arm, kernel_arm in zip(
            COMPLETE_CONTROL_ORDER[0::2], COMPLETE_CONTROL_ORDER[1::2]
        ):
            if (
                sample_arm != "fit_grid_static_reporters_sample_hold_same_cut"
                and not _same_trace(by_arm[kernel_arm], by_arm[sample_arm])
            ):
                raise ValueError("control decoder pair does not share one exact trace")
            if by_arm[kernel_arm].decoder_sha256 != candidate.decoder_sha256:
                raise ValueError("control kernel differs from the fixed candidate kernel")
        reference = min(
            enumerate(paired), key=lambda item: (item[1].task.mse, item[0])
        )[1]
        references.append(reference)
        candidate_metrics = _metric_map(candidate)
        reference_metrics = _metric_map(reference)
        work_ok, failures = _work_guard(candidate_metrics, reference_metrics)
        nondominated = not any(
            _dominates(_metric_map(row), candidate_metrics) for row in paired
        )
        same_gain = _gain(same.task.mse, candidate.task.mse)
        reference_gain = _gain(reference.task.mse, candidate.task.mse)
        guard = WorkGuard(work_ok, failures)
        cases.append(
            AOptimalCaseGate(
                case_id,
                reference.arm,
                same.task.mse,
                reference.task.mse,
                candidate.task.mse,
                same_gain,
                reference_gain,
                guard,
                nondominated,
                same_gain >= 0.15
                and reference_gain >= 0.15
                and guard.passed
                and nondominated,
            )
        )

    candidate_aggregate = _aggregate_metric_map(candidates)
    reference_aggregate = _aggregate_metric_map(tuple(references))
    work_ok, failures = _work_guard(candidate_aggregate, reference_aggregate)
    aggregate_nondominated = not any(
        _dominates(
            _aggregate_metric_map(
                tuple(row for row in controls if row.arm == arm)
            ),
            candidate_aggregate,
        )
        for arm in COMPLETE_CONTROL_ORDER
    )
    candidate_mse = _pooled_mse(candidates)
    same_mse = _pooled_mse(same_trace)
    reference_mse = _pooled_mse(tuple(references))
    passing = sum(row.passed for row in cases)
    aggregate_guard = WorkGuard(work_ok, failures)
    passed = bool(
        passing >= contract.gate.minimum_passing_cases
        and _gain(same_mse, candidate_mse) >= contract.gate.minimum_gain
        and _gain(reference_mse, candidate_mse) >= contract.gate.minimum_gain
        and aggregate_guard.passed
        and aggregate_nondominated
    )
    return AOptimalGate(
        decision=(
            "PASS_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM"
            if passed
            else "STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM"
        ),
        selected_static_sample_hold_reporters=(
            selected_static_sample_hold_reporters
        ),
        selected_static_kernel_reporters=selected_static_kernel_reporters,
        cases=tuple(cases),
        passing_cases=passing,
        aggregate_candidate_mse=candidate_mse,
        aggregate_same_trace_mse=same_mse,
        aggregate_strongest_reference_mse=reference_mse,
        aggregate_gain_vs_same_trace=_gain(same_mse, candidate_mse),
        aggregate_gain_vs_strongest_reference=_gain(reference_mse, candidate_mse),
        aggregate_work_guard=aggregate_guard,
        aggregate_pareto_nondominated=aggregate_nondominated,
    )


__all__ = [
    "AOptimalCaseGate",
    "AOptimalGate",
    "WorkGuard",
    "evaluate_a_optimal_gate",
]
