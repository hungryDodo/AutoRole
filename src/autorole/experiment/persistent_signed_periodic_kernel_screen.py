"""Fit the static control and run the six-case periodic-kernel screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from autorole.experiment.persistent_signed_kernel_filter_contract import CONTROL_ORDER
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KernelArmResult,
    KernelTraceBundle,
    evaluate_control_release,
    evaluate_kernel_trace_bundle,
    select_static_reporters,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    execute_kernel_trace,
)
from autorole.experiment.persistent_signed_periodic_kernel_contract import (
    FIXED_TRACE_ARM,
    PeriodicKernelContract,
    require_loaded_periodic_kernel_contract,
)
from autorole.experiment.persistent_signed_periodic_kernel_gate import (
    evaluate_periodic_kernel_gate,
)


ROOT = Path(__file__).resolve().parents[3]


def verify_kernel_lineage(contract: PeriodicKernelContract) -> None:
    """Bind the transferred decoder identity to the retained terminal result."""

    require_loaded_periodic_kernel_contract(contract)
    source = ROOT / contract.source_result_path
    try:
        resolved = source.resolve(strict=True)
        resolved.relative_to(ROOT.resolve())
    except (OSError, ValueError) as error:
        raise ValueError("kernel lineage result must remain inside the repository") from error
    if source.is_symlink() or not resolved.is_file():
        raise ValueError("kernel lineage result must be one regular no-follow file")
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if digest != contract.source_result_sha256:
        raise ValueError("kernel lineage result SHA-256 differs from the frozen contract")


def _fit_static(
    contract: PeriodicKernelContract,
) -> tuple[tuple[KernelArmResult, ...], tuple[int, ...]]:
    rows = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        for case in contract.fit_cases:
            trace = execute_kernel_trace(
                contract,
                case,
                mode="fit_grid_static_reporters_same_cut",
                static_reporters=reporters,
            )
            rows.append(evaluate_control_release(contract, trace))
    result = tuple(rows)
    return result, select_static_reporters(contract, result)


def _screen(
    contract: PeriodicKernelContract,
    selected_static: tuple[int, ...],
) -> tuple[tuple[KernelTraceBundle, ...], tuple[KernelArmResult, ...]]:
    bundles: list[KernelTraceBundle] = []
    controls: list[KernelArmResult] = []
    for arm in CONTROL_ORDER:
        for case in contract.screen_cases:
            static = selected_static if arm == "fit_grid_static_reporters_same_cut" else None
            trace = execute_kernel_trace(
                contract,
                case,
                mode=arm,  # type: ignore[arg-type]
                static_reporters=static,
            )
            if arm == FIXED_TRACE_ARM:
                bundle = evaluate_kernel_trace_bundle(
                    contract,
                    trace,
                    expected_trace_arm=FIXED_TRACE_ARM,
                    candidates=contract.candidates,
                )
                bundles.append(bundle)
                controls.append(bundle.control)
            else:
                controls.append(evaluate_control_release(contract, trace))
    return tuple(bundles), tuple(controls)


def run_periodic_kernel_screen(
    contract: PeriodicKernelContract,
) -> dict[str, object]:
    """Execute only the frozen fit and six train-only screen cases."""

    require_loaded_periodic_kernel_contract(contract)
    contract.require_screen_authority()
    verify_kernel_lineage(contract)
    if contract.admission_cases or contract.execution.admission_actual_authorized:
        raise RuntimeError("periodic-kernel screen refuses any downstream roster")
    static_rows, selected_static = _fit_static(contract)
    bundles, controls = _screen(contract, selected_static)
    gate = evaluate_periodic_kernel_gate(
        contract,
        bundles,
        controls,
        selected_static_reporters=selected_static,
    )
    result = {
        "schema": "autorole.persistent-signed-periodic-kernel-pareto-result.v1",
        "scope": "train_only_two_fit_plus_six_screen_cases",
        "contract": contract.manifest(),
        "fit": {
            "case_ids": [row.case_id for row in contract.fit_cases],
            "predeclared_static_reporter_sets": [
                list(row) for row in contract.direct_screen.static_candidate_reporters
            ],
            "selected_static_reporters": list(selected_static),
            "static_results": [row.to_dict() for row in static_rows],
        },
        "screen": {
            "case_ids": [row.case_id for row in contract.screen_cases],
            "control_order": list(CONTROL_ORDER),
            "controls": [row.to_dict() for row in controls],
            "periodic_same_trace_bundles": [
                {
                    "control": bundle.control.to_dict(),
                    "candidate": bundle.candidates[0].to_dict(),
                }
                for bundle in bundles
            ],
        },
        "gate": gate.to_dict(),
        "learner_used": False,
        "fresh_evaluation_used": False,
        "q7_used": False,
        "hardware_used": False,
    }
    json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return result


__all__ = ["run_periodic_kernel_screen", "verify_kernel_lineage"]
