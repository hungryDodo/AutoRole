"""Exact fit plus two-case tune for the causal kernel-filter successor."""

from __future__ import annotations

import json

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    KernelFilterContract,
    require_loaded_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KernelArmResult,
    KernelTraceBundle,
    evaluate_control_release,
    evaluate_legal_trace_bundle,
    select_kernel_candidate,
    select_static_reporters,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    execute_kernel_trace,
)
from autorole.experiment.persistent_signed_kernel_filter_gate import (
    evaluate_kernel_tune_gate,
)


def _fit_static(
    contract: KernelFilterContract,
) -> tuple[tuple[KernelArmResult, ...], tuple[int, ...]]:
    rows = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        for case in contract.fit_cases:
            released = execute_kernel_trace(
                contract,
                case,
                mode="fit_grid_static_reporters_same_cut",
                static_reporters=reporters,
            )
            rows.append(evaluate_control_release(contract, released))
    result = tuple(rows)
    return result, select_static_reporters(contract, result)


def _fit_kernel(
    contract: KernelFilterContract,
) -> tuple[tuple[KernelTraceBundle, ...], object]:
    bundles = tuple(
        evaluate_legal_trace_bundle(
            contract,
            execute_kernel_trace(
                contract, case, mode="legal_local_delta_age_same_cut"
            ),
        )
        for case in contract.fit_cases
    )
    return bundles, select_kernel_candidate(contract, bundles)


def _tune(
    contract: KernelFilterContract,
    *,
    selected_static: tuple[int, ...],
    selected_candidate,
) -> tuple[tuple[KernelTraceBundle, ...], tuple[KernelArmResult, ...]]:
    bundles: list[KernelTraceBundle] = []
    controls = []
    for arm in CONTROL_ORDER:
        for case in contract.tune_cases:
            static = selected_static if arm == "fit_grid_static_reporters_same_cut" else None
            released = execute_kernel_trace(
                contract,
                case,
                mode=arm,  # type: ignore[arg-type]
                static_reporters=static,
            )
            if arm == "legal_local_delta_age_same_cut":
                bundle = evaluate_legal_trace_bundle(
                    contract, released, candidates=(selected_candidate,)
                )
                bundles.append(bundle)
                controls.append(bundle.control)
            else:
                controls.append(evaluate_control_release(contract, released))
    return tuple(bundles), tuple(controls)


def run_kernel_filter_tune(contract: KernelFilterContract) -> dict[str, object]:
    """Execute fit+tune only; admission outcomes cannot be materialized here."""

    require_loaded_kernel_filter_contract(contract)
    contract.require_tune_authority()
    if contract.execution.admission_actual_authorized:
        raise RuntimeError("kernel tune refuses simultaneous admission authority")
    static_rows, selected_static = _fit_static(contract)
    fit_bundles, selected_candidate = _fit_kernel(contract)
    tune_bundles, tune_controls = _tune(
        contract,
        selected_static=selected_static,
        selected_candidate=selected_candidate,
    )
    gate = evaluate_kernel_tune_gate(
        contract,
        tune_bundles,
        tune_controls,
        selected_candidate=selected_candidate,
        selected_static_reporters=selected_static,
    )
    result = {
        "schema": "autorole.persistent-signed-causal-kernel-filter-tune-result.v1",
        "scope": "train_only_fit_and_two_case_tune_no_admission",
        "contract": contract.manifest(),
        "fit": {
            "case_ids": [case.case_id for case in contract.fit_cases],
            "predeclared_static_reporter_sets": [
                list(row) for row in contract.direct_screen.static_candidate_reporters
            ],
            "selected_static_reporters": list(selected_static),
            "candidate_order": [row.name for row in contract.candidates],
            "selected_candidate": selected_candidate.name,
            "static_results": [row.to_dict() for row in static_rows],
            "legal_trace_bundles": [
                {
                    "control": bundle.control.to_dict(),
                    "candidates": [row.to_dict() for row in bundle.candidates],
                }
                for bundle in fit_bundles
            ],
        },
        "tune": {
            "case_ids": [case.case_id for case in contract.tune_cases],
            "control_order": list(CONTROL_ORDER),
            "controls": [row.to_dict() for row in tune_controls],
            "selected_candidate_rows": [
                bundle.candidates[0].to_dict() for bundle in tune_bundles
            ],
        },
        "gate": gate.to_dict(),
        "admission_opened": False,
        "learner_used": False,
        "fresh_evaluation_used": False,
        "q7_used": False,
        "hardware_used": False,
    }
    json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return result


__all__ = ["run_kernel_filter_tune"]
