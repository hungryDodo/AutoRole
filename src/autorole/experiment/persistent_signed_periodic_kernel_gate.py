"""Task/resource Pareto gate for the fixed periodic acquisition plus kernel."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from autorole.experiment.persistent_signed_kernel_filter_contract import CONTROL_ORDER
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KERNEL_ARM,
    STATIC_ARM,
    KernelArmResult,
    KernelTraceBundle,
    require_issued_kernel_bundles,
    require_issued_kernel_rows,
)
from autorole.experiment.persistent_signed_periodic_kernel_contract import (
    FIXED_TRACE_ARM,
    PeriodicKernelContract,
    require_loaded_periodic_kernel_contract,
)


def _gain(baseline: float, candidate: float) -> float:
    if not math.isfinite(baseline) or not math.isfinite(candidate):
        raise ValueError("MSE must be finite")
    if baseline < 0.0 or candidate < 0.0:
        raise ValueError("MSE must be non-negative")
    if baseline == 0.0:
        return 0.0 if candidate == 0.0 else -1.0
    return (baseline - candidate) / baseline


def _nearest_rank(values: tuple[int, ...]) -> int:
    if not values:
        raise ValueError("p99 population cannot be empty")
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def _pooled_mse(rows: tuple[KernelArmResult, ...]) -> float:
    denominator = sum(row.task.denominator for row in rows)
    if denominator <= 0:
        raise ValueError("pooled task denominator must be positive")
    return sum(row.task.squared_error_sum for row in rows) / denominator


def _metric_map(row: KernelArmResult) -> dict[str, float]:
    result = {"task_mse": row.task.mse}
    for group in ("requested", "realized", "transport"):
        value = getattr(row, group)
        for field in value.__dataclass_fields__:
            result[f"{group}.{field}"] = float(getattr(value, field))
    result.update({
        "latency.p99": float(row.latency.p99_censored_us),
        "latency.failure_rate": row.latency.failure_rate,
        "availability.p99_age": float(
            row.prediction_availability.p99_application_age_steps
        ),
        "availability.failure_rate": row.prediction_availability.failure_rate,
        "primitive.padded_updates": float(row.primitive.padded_target_update_budget),
    })
    if any(not math.isfinite(value) or value < 0.0 for value in result.values()):
        raise ValueError("Pareto metric must be finite and non-negative")
    return result


def _aggregate_metric_map(rows: tuple[KernelArmResult, ...]) -> dict[str, float]:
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
    result.update({
        "latency.p99": float(_nearest_rank(delays)),
        "latency.failure_rate": (
            sum(row.latency.failed_task_routes for row in rows) / len(delays)
        ),
        "availability.p99_age": float(_nearest_rank(ages)),
        "availability.failure_rate": (
            sum(row.prediction_availability.failed_target_steps for row in rows)
            / len(ages)
        ),
        "primitive.padded_updates": float(
            sum(row.primitive.padded_target_update_budget for row in rows)
        ),
    })
    if any(not math.isfinite(value) or value < 0.0 for value in result.values()):
        raise ValueError("aggregate Pareto metric must be finite and non-negative")
    return result


def _dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    if set(left) != set(right):
        raise ValueError("Pareto rows use different metric axes")
    return all(left[key] <= right[key] for key in left) and any(
        left[key] < right[key] for key in left
    )


def _same_trace(candidate: KernelArmResult, control: KernelArmResult) -> bool:
    return bool(
        candidate.case_id == control.case_id
        and candidate.environment_sha256 == control.environment_sha256
        and candidate.episode_spec_sha256 == control.episode_spec_sha256
        and candidate.tree_sha256 == control.tree_sha256
        and candidate.action_trace_sha256 == control.action_trace_sha256
        and candidate.trace_binding_sha256 == control.trace_binding_sha256
        and candidate.requested == control.requested
        and candidate.realized == control.realized
        and candidate.transport == control.transport
        and candidate.latency == control.latency
        and candidate.prediction_availability == control.prediction_availability
        and candidate.primitive.padded_target_update_budget
        == control.primitive.padded_target_update_budget
    )


def _ratio(numerator: int, denominator: int, name: str) -> float:
    if denominator <= 0 or numerator < 0:
        raise ValueError(f"{name} ratio requires positive baseline/non-negative value")
    return numerator / denominator


@dataclass(frozen=True)
class LegalRepairRatios:
    requested_sensing: float
    realized_sensing: float
    requested_listening: float
    realized_listening: float
    idle_listening: float
    candidate_p99_age: int
    legal_p99_age: int
    passed: bool

    def __post_init__(self) -> None:
        ratios = (
            self.requested_sensing, self.realized_sensing,
            self.requested_listening, self.realized_listening,
            self.idle_listening,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in ratios):
            raise ValueError("legal-repair ratios must be finite/non-negative")
        if self.candidate_p99_age < 0 or self.legal_p99_age < 0:
            raise ValueError("prediction ages must be non-negative")
        expected = all(value <= 0.60 for value in ratios) and (
            self.candidate_p99_age <= self.legal_p99_age
        )
        if self.passed != expected:
            raise ValueError("legal-repair predicate is inconsistent")


@dataclass(frozen=True)
class PeriodicKernelCase:
    case_id: str
    strongest_reference_arm: str
    same_trace_mse: float
    strongest_reference_mse: float
    candidate_mse: float
    gain_vs_same_trace: float
    gain_vs_strongest_reference: float
    pareto_nondominated: bool
    passed: bool

    def __post_init__(self) -> None:
        same_gain = _gain(self.same_trace_mse, self.candidate_mse)
        reference_gain = _gain(self.strongest_reference_mse, self.candidate_mse)
        if (
            not self.case_id
            or self.strongest_reference_arm not in CONTROL_ORDER
            or self.gain_vs_same_trace != same_gain
            or self.gain_vs_strongest_reference != reference_gain
            or type(self.pareto_nondominated) is not bool
            or self.passed
            != (
                same_gain >= 0.15
                and reference_gain >= 0.15
                and self.pareto_nondominated
            )
        ):
            raise ValueError("periodic-kernel case differs from the frozen predicate")


@dataclass(frozen=True)
class PeriodicKernelGate:
    decision: str
    selected_static_reporters: tuple[int, ...]
    cases: tuple[PeriodicKernelCase, ...]
    passing_cases: int
    aggregate_candidate_mse: float
    aggregate_same_trace_mse: float
    aggregate_strongest_reference_mse: float
    aggregate_gain_vs_same_trace: float
    aggregate_gain_vs_strongest_reference: float
    aggregate_pareto_nondominated: bool
    aggregate_legal_repair: LegalRepairRatios

    def __post_init__(self) -> None:
        if (
            len(self.selected_static_reporters) != 4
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
            raise ValueError("periodic-kernel aggregate gate is inconsistent")
        passed = bool(
            self.passing_cases >= 5
            and self.aggregate_gain_vs_same_trace >= 0.15
            and self.aggregate_gain_vs_strongest_reference >= 0.15
            and self.aggregate_pareto_nondominated
            and self.aggregate_legal_repair.passed
        )
        expected = (
            "PASS_PERIODIC_KERNEL_PARETO_HEADROOM"
            if passed else "STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM"
        )
        if self.decision != expected:
            raise ValueError("periodic-kernel decision differs from the frozen predicate")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _legal_repair(
    candidates: tuple[KernelArmResult, ...],
    legal: tuple[KernelArmResult, ...],
) -> LegalRepairRatios:
    def total(rows: tuple[KernelArmResult, ...], group: str, field: str) -> int:
        return sum(getattr(getattr(row, group), field) for row in rows)

    candidate_ages = tuple(
        age for row in candidates
        for age in row.prediction_availability.application_age_steps
    )
    legal_ages = tuple(
        age for row in legal
        for age in row.prediction_availability.application_age_steps
    )
    values = (
        _ratio(total(candidates, "requested", "sensing_ops"), total(legal, "requested", "sensing_ops"), "requested sensing"),
        _ratio(total(candidates, "realized", "sensing_ops"), total(legal, "realized", "sensing_ops"), "realized sensing"),
        _ratio(total(candidates, "requested", "radio_listen_us"), total(legal, "requested", "radio_listen_us"), "requested listening"),
        _ratio(total(candidates, "realized", "radio_listen_us"), total(legal, "realized", "radio_listen_us"), "realized listening"),
        _ratio(total(candidates, "transport", "idle_listen_us"), total(legal, "transport", "idle_listen_us"), "idle listening"),
    )
    candidate_age = _nearest_rank(candidate_ages)
    legal_age = _nearest_rank(legal_ages)
    passed = all(value <= 0.60 for value in values) and candidate_age <= legal_age
    return LegalRepairRatios(*values, candidate_age, legal_age, passed)


def evaluate_periodic_kernel_gate(
    contract: PeriodicKernelContract,
    bundles: tuple[KernelTraceBundle, ...],
    controls: tuple[KernelArmResult, ...],
    *,
    selected_static_reporters: tuple[int, ...],
) -> PeriodicKernelGate:
    require_loaded_periodic_kernel_contract(contract)
    contract.require_screen_authority()
    require_issued_kernel_bundles(bundles)
    require_issued_kernel_rows(controls)
    if tuple(bundle.case_id for bundle in bundles) != tuple(
        case.case_id for case in contract.screen_cases
    ) or any(bundle.trace_arm != FIXED_TRACE_ARM for bundle in bundles):
        raise ValueError("periodic bundles differ from the exact six-case roster")
    expected = tuple(
        (arm, case.case_id) for arm in CONTROL_ORDER for case in contract.screen_cases
    )
    if tuple((row.arm, row.case_id) for row in controls) != expected:
        raise ValueError("control rows differ from the exact four-by-six roster")
    if any(
        row.case_roster != "tune"
        or row.contract_config_sha256 != contract.config_sha256
        for row in controls
    ):
        raise ValueError("screen controls belong to another contract or roster")
    static = tuple(row for row in controls if row.arm == STATIC_ARM)
    if any(row.static_reporters != selected_static_reporters for row in static):
        raise ValueError("screen static control differs from fit selection")
    candidates = tuple(bundle.candidates[0] for bundle in bundles)
    periodic = tuple(bundle.control for bundle in bundles)
    if any(
        row.arm != KERNEL_ARM
        or row.candidate_name != contract.candidates[0].name
        or row.contract_config_sha256 != contract.config_sha256
        for row in candidates
    ) or any(not _same_trace(left, right) for left, right in zip(candidates, periodic)):
        raise ValueError("candidate is not an exact decode of the periodic trace")

    cases: list[PeriodicKernelCase] = []
    references: list[KernelArmResult] = []
    for case, candidate, same in zip(contract.screen_cases, candidates, periodic):
        paired = tuple(row for row in controls if row.case_id == case.case_id)
        if len({
            (row.environment_sha256, row.episode_spec_sha256, row.tree_sha256)
            for row in paired + (candidate,)
        }) != 1:
            raise ValueError("screen rows are not paired on one exact environment")
        reference = min(
            enumerate(paired), key=lambda item: (item[1].task.mse, item[0])
        )[1]
        nondominated = not any(
            _dominates(_metric_map(row), _metric_map(candidate)) for row in paired
        )
        same_gain = _gain(same.task.mse, candidate.task.mse)
        reference_gain = _gain(reference.task.mse, candidate.task.mse)
        cases.append(PeriodicKernelCase(
            case.case_id,
            reference.arm,
            same.task.mse,
            reference.task.mse,
            candidate.task.mse,
            same_gain,
            reference_gain,
            nondominated,
            same_gain >= 0.15 and reference_gain >= 0.15 and nondominated,
        ))
        references.append(reference)

    aggregate_candidate = _aggregate_metric_map(candidates)
    aggregate_nondominated = True
    for arm in CONTROL_ORDER:
        rows = tuple(row for row in controls if row.arm == arm)
        if _dominates(_aggregate_metric_map(rows), aggregate_candidate):
            aggregate_nondominated = False
            break
    candidate_mse = _pooled_mse(candidates)
    same_mse = _pooled_mse(periodic)
    reference_mse = _pooled_mse(tuple(references))
    repair = _legal_repair(
        candidates,
        tuple(row for row in controls if row.arm == "legal_local_delta_age_same_cut"),
    )
    passing = sum(row.passed for row in cases)
    passed = bool(
        passing >= contract.gate.minimum_passing_cases
        and _gain(same_mse, candidate_mse) >= contract.gate.minimum_gain
        and _gain(reference_mse, candidate_mse) >= contract.gate.minimum_gain
        and aggregate_nondominated
        and repair.passed
    )
    return PeriodicKernelGate(
        decision=(
            "PASS_PERIODIC_KERNEL_PARETO_HEADROOM"
            if passed else "STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM"
        ),
        selected_static_reporters=selected_static_reporters,
        cases=tuple(cases),
        passing_cases=passing,
        aggregate_candidate_mse=candidate_mse,
        aggregate_same_trace_mse=same_mse,
        aggregate_strongest_reference_mse=reference_mse,
        aggregate_gain_vs_same_trace=_gain(same_mse, candidate_mse),
        aggregate_gain_vs_strongest_reference=_gain(reference_mse, candidate_mse),
        aggregate_pareto_nondominated=aggregate_nondominated,
        aggregate_legal_repair=repair,
    )


__all__ = [
    "LegalRepairRatios", "PeriodicKernelCase", "PeriodicKernelGate",
    "evaluate_periodic_kernel_gate",
]
