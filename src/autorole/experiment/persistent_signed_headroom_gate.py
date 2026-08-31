"""Fit-only static selection and whole-arm signed train admission gate."""

from __future__ import annotations

import json
import math
from typing import Mapping

from autorole.experiment.persistent_signed_headroom_contract import (
    ABLATION_SOURCES,
    CONTROL_ORDER,
    MESSAGE_ABLATION_ARM,
    SignedHeadroomContract,
)
from autorole.experiment.persistent_signed_headroom_evaluation import (
    ArmCaseResult,
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TransportWork,
)


def _nonincrease(candidate: object, reference: object) -> bool:
    return all(
        getattr(candidate, name) <= getattr(reference, name)
        for name in candidate.__dataclass_fields__  # type: ignore[attr-defined]
    )


def _resource_pass(candidate: ArmCaseResult, reference: ArmCaseResult) -> bool:
    return (
        _nonincrease(candidate.requested, reference.requested)
        and _nonincrease(candidate.realized, reference.realized)
        and _nonincrease(candidate.transport, reference.transport)
        and candidate.latency.p99_censored_us
        <= reference.latency.p99_censored_us
        and candidate.latency.failure_rate <= reference.latency.failure_rate
        and candidate.prediction_availability.p99_application_age_steps
        <= reference.prediction_availability.p99_application_age_steps
        and candidate.prediction_availability.failure_rate
        <= reference.prediction_availability.failure_rate
    )


def _require_message_replay(candidate: ArmCaseResult, replay: ArmCaseResult) -> None:
    fields = (
        "case_id", "case_roster", "contract_config_sha256", "environment_sha256",
        "episode_spec_sha256", "action_trace_sha256",
        "censor_deadline_us", "prediction_cut", "prediction_consumer",
        "prediction_availability", "requested", "realized", "transport", "latency",
    )
    if any(getattr(candidate, field) != getattr(replay, field) for field in fields):
        raise ValueError("no-messages ablation differs from the candidate replay trace")


def _relative_gain(reference: float, candidate: float) -> float:
    return 0.0 if reference <= 0.0 else (reference - candidate) / reference


def _require_full_denominator(
    contract: SignedHeadroomContract, row: ArmCaseResult
) -> None:
    expected_steps = contract.protocol.steps
    if (
        row.prediction_availability.target_steps != expected_steps
        or len(row.prediction_availability.application_age_steps) != expected_steps
        or row.task.denominator != expected_steps * contract.protocol.node_count
    ):
        raise ValueError("result does not cover the exact full task denominator")


def _removal_fraction(
    reference: float, candidate: float, ablation: float
) -> tuple[float, bool]:
    full_gain = reference - candidate
    return (0.0, False) if full_gain <= 0.0 else (
        (ablation - candidate) / full_gain,
        True,
    )


def _aggregate(results: tuple[ArmCaseResult, ...]) -> dict[str, object]:
    squared = sum(result.task.squared_error_sum for result in results)
    denominator = sum(result.task.denominator for result in results)
    delays = tuple(
        delay for result in results for delay in result.latency.censored_delay_us
    )
    failures = sum(result.latency.failed_task_routes for result in results)
    application_ages = tuple(
        age
        for result in results
        for age in result.prediction_availability.application_age_steps
    )
    prediction_failures = sum(
        result.prediction_availability.failed_target_steps for result in results
    )
    ordered = sorted(delays)
    p99 = ordered[max(0, math.ceil(0.99 * len(ordered)) - 1)]
    return {
        "mse": squared / denominator,
        "requested": sum((row.requested for row in results), RequestedWork()),
        "realized": sum((row.realized for row in results), RealizedWork()),
        "transport": sum((row.transport for row in results), TransportWork()),
        "latency": LatencyResult(
            len(delays), failures, delays, p99, failures / len(delays)
        ),
        "prediction_availability": {
            "target_steps": len(application_ages),
            "failed_target_steps": prediction_failures,
            "p99_application_age_steps": sorted(application_ages)[
                max(0, math.ceil(0.99 * len(application_ages)) - 1)
            ],
            "failure_rate": prediction_failures / len(application_ages),
        },
    }


def select_fit_grid_static_reporters(
    contract: SignedHeadroomContract,
    fit_results: Mapping[tuple[int, ...], tuple[ArmCaseResult, ...]],
) -> tuple[int, ...]:
    contract.require_actual_authority()
    candidates = contract.protocol.static_candidate_reporters
    if set(fit_results) != set(candidates):
        raise ValueError("static fit must execute every frozen candidate set")
    fit_ids = tuple(case.case_id for case in contract.fit_cases)
    scored = []
    case_bindings: dict[str, tuple[object, ...]] = {}
    for index, reporters in enumerate(candidates):
        rows = tuple(fit_results[reporters])
        if (
            any(not isinstance(row, ArmCaseResult) for row in rows)
            or len(rows) != len(fit_ids)
            or tuple(row.case_id for row in rows) != fit_ids
            or any(row.arm != "fit_grid_static_reporters" for row in rows)
            or any(
                row.case_roster != "fit"
                or row.contract_config_sha256 != contract.config_sha256
                for row in rows
            )
        ):
            raise ValueError("static selection may use only the complete fit roster")
        for row in rows:
            _require_full_denominator(contract, row)
            binding = (
                row.contract_config_sha256, row.environment_sha256,
                row.episode_spec_sha256, row.censor_deadline_us,
            )
            prior = case_bindings.setdefault(row.case_id, binding)
            if binding != prior:
                raise ValueError("fit candidates do not share one case environment")
        scored.append((float(_aggregate(rows)["mse"]), index, reporters))
    return min(scored)[2]


def evaluate_train_gate(
    contract: SignedHeadroomContract, results: tuple[ArmCaseResult, ...]
) -> dict[str, object]:
    contract.require_actual_authority()
    if any(not isinstance(row, ArmCaseResult) for row in results):
        raise TypeError("train gate accepts only GO-gated ArmCaseResult values")
    for row in results:
        _require_full_denominator(contract, row)
    if any(
        row.case_roster != "admission"
        or row.contract_config_sha256 != contract.config_sha256
        for row in results
    ):
        raise ValueError("gate rows differ from the exact admission contract identity")
    admission_ids = tuple(case.case_id for case in contract.admission_cases)
    expected_arms = (
        "paid_h3_persistent", *CONTROL_ORDER, MESSAGE_ABLATION_ARM
    )
    by_key = {(row.case_id, row.arm): row for row in results}
    if len(by_key) != len(results) or set(by_key) != {
        (case_id, arm) for case_id in admission_ids for arm in expected_arms
    }:
        raise ValueError(
            "gate requires candidate, four controls, and one replay row per case"
        )
    case_rows = []
    candidate_rows = []
    reference_rows = []
    ablation_rows = {label: [] for label, _ in ABLATION_SOURCES}
    for case_id in admission_ids:
        candidate = by_key[(case_id, "paid_h3_persistent")]
        controls = tuple(by_key[(case_id, arm)] for arm in CONTROL_ORDER)
        complete_case = (
            candidate,
            *controls,
            by_key[(case_id, MESSAGE_ABLATION_ARM)],
        )
        if not candidate.admission_eligible or not candidate.telemetry_accounted or any(
            not row.admission_eligible or not row.telemetry_accounted
            for row in controls
        ):
            raise ValueError("ineligible results cannot enter admission")
        if len({row.environment_sha256 for row in complete_case}) != 1:
            raise ValueError("all arms in one case must use exactly one environment")
        _require_message_replay(
            candidate, by_key[(case_id, "paid_h3_no_messages")]
        )
        reference = min(
            enumerate(controls), key=lambda item: (item[1].task.mse, item[0])
        )[1]
        gain = _relative_gain(reference.task.mse, candidate.task.mse)
        work_pass = _resource_pass(candidate, reference)
        removals = {}
        for label, source_arm in ABLATION_SOURCES:
            ablation = by_key[(case_id, source_arm)]
            fraction, defined = _removal_fraction(
                reference.task.mse, candidate.task.mse, ablation.task.mse
            )
            removals[label] = {
                "source_arm": source_arm,
                "reuses_existing_whole_arm": source_arm in CONTROL_ORDER,
                "fraction": fraction,
                "defined": defined,
                "pass": defined
                and fraction >= contract.gate.minimum_ablation_gain_removed,
            }
            ablation_rows[label].append(ablation)
        task_pass = gain >= contract.gate.minimum_relative_mse_gain
        case_rows.append({
            "case_id": case_id,
            "reference_arm": reference.arm,
            "relative_mse_gain": gain,
            "task_pass": task_pass,
            "all_accounting_and_latency_nonincrease": work_pass,
            "case_pass": task_pass and work_pass,
            "ablations": removals,
        })
        candidate_rows.append(candidate)
        reference_rows.append(reference)
    candidate_aggregate = _aggregate(tuple(candidate_rows))
    reference_aggregate = _aggregate(tuple(reference_rows))
    aggregate_gain = _relative_gain(
        float(reference_aggregate["mse"]), float(candidate_aggregate["mse"])
    )
    aggregate_work = (
        _nonincrease(candidate_aggregate["requested"], reference_aggregate["requested"])
        and _nonincrease(candidate_aggregate["realized"], reference_aggregate["realized"])
        and _nonincrease(candidate_aggregate["transport"], reference_aggregate["transport"])
        and candidate_aggregate["latency"].p99_censored_us
        <= reference_aggregate["latency"].p99_censored_us
        and candidate_aggregate["latency"].failure_rate
        <= reference_aggregate["latency"].failure_rate
        and candidate_aggregate["prediction_availability"]["p99_application_age_steps"]
        <= reference_aggregate["prediction_availability"]["p99_application_age_steps"]
        and candidate_aggregate["prediction_availability"]["failure_rate"]
        <= reference_aggregate["prediction_availability"]["failure_rate"]
    )
    ablation_summary = {}
    for label, source_arm in ABLATION_SOURCES:
        aggregate = _aggregate(tuple(ablation_rows[label]))
        fraction, defined = _removal_fraction(
            float(reference_aggregate["mse"]),
            float(candidate_aggregate["mse"]),
            float(aggregate["mse"]),
        )
        passes = sum(row["ablations"][label]["pass"] for row in case_rows)
        ablation_summary[label] = {
            "source_arm": source_arm,
            "reuses_existing_whole_arm": source_arm in CONTROL_ORDER,
            "passing_cases": passes,
            "aggregate_fraction": fraction,
            "aggregate_defined": defined,
            "pass": passes >= contract.gate.minimum_ablation_cases
            and defined
            and fraction >= contract.gate.minimum_ablation_gain_removed,
        }
    passing_cases = sum(row["case_pass"] for row in case_rows)
    pass_gate = (
        passing_cases >= contract.gate.minimum_passing_cases
        and aggregate_gain >= contract.gate.aggregate_relative_mse_gain_required
        and aggregate_work
        and all(row["pass"] for row in ablation_summary.values())
    )
    document = {
        "schema": "autorole.persistent-signed-paid-h3-train-gate.v1",
        "train_only": True,
        "fresh_evaluation_performed": False,
        "whole_arm_reference_no_splicing": True,
        "case_results": case_rows,
        "passing_cases": passing_cases,
        "aggregate_relative_mse_gain": aggregate_gain,
        "aggregate_all_accounting_and_latency_nonincrease": aggregate_work,
        "ablations": ablation_summary,
        "decision": "GO_TRAIN_HEADROOM" if pass_gate else "STOP",
    }
    json.dumps(document, sort_keys=True, allow_nan=False)
    return document


__all__ = ["evaluate_train_gate", "select_fit_grid_static_reporters"]
