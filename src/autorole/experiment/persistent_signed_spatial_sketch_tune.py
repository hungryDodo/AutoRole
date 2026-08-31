"""Exact fit/static selection and two-case direct spatial-sketch tune screen."""

from __future__ import annotations

import json

from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    CONTROL_ORDER,
    SpatialSketchContract,
    require_loaded_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_evaluation import (
    SpatialArmResult,
    evaluate_direct_tune_gate,
    select_static_reporters,
)
from autorole.experiment.persistent_signed_spatial_sketch_execution import (
    execute_direct_case,
)


def _score_static_fit(
    contract: SpatialSketchContract,
) -> tuple[tuple[SpatialArmResult, ...], tuple[int, ...]]:
    rows = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        for case in contract.fit_cases:
            result = execute_direct_case(
                contract,
                case,
                mode="fit_grid_static_reporters_same_cut",
                static_reporters=reporters,
            )
            rows.append(result)
    result = tuple(rows)
    return result, select_static_reporters(contract, result)


def _score_tune(
    contract: SpatialSketchContract,
    selected_static: tuple[int, ...],
) -> tuple[SpatialArmResult, ...]:
    rows = []
    for candidate in contract.direct_candidates:
        for case in contract.tune_cases:
            result = execute_direct_case(
                contract, case, mode="spatial_candidate", candidate=candidate,
            )
            rows.append(result)
    mode_for_arm = {
        "matched_direct_same_cut": "matched_direct_same_cut",
        "fit_grid_static_reporters_same_cut": "fit_grid_static_reporters_same_cut",
        "periodic_round_robin_same_cut": "periodic_round_robin_same_cut",
        "legal_local_delta_age_same_cut": "legal_local_delta_age_same_cut",
    }
    for arm in CONTROL_ORDER:
        for case in contract.tune_cases:
            static = selected_static if arm == "fit_grid_static_reporters_same_cut" else None
            result = execute_direct_case(
                contract,
                case,
                mode=mode_for_arm[arm],  # type: ignore[arg-type]
                static_reporters=static,
            )
            rows.append(result)
    return tuple(rows)


def run_direct_tune_screen(contract: SpatialSketchContract) -> dict[str, object]:
    """Execute only fit plus tune; admission is neither built nor inspected."""

    require_loaded_spatial_sketch_contract(contract)
    contract.require_tune_screen_authority()
    fit_rows, selected_static = _score_static_fit(contract)
    tune_rows = _score_tune(contract, selected_static)
    gate = evaluate_direct_tune_gate(
        contract, tune_rows, selected_static_reporters=selected_static,
    )
    result = {
        "schema": "autorole.persistent-signed-spatial-direct-tune-result.v1",
        "scope": "train_only_fit_and_two_case_tune_no_admission",
        "contract": contract.manifest(),
        "fit": {
            "case_ids": [case.case_id for case in contract.fit_cases],
            "predeclared_static_reporter_sets": [
                list(row) for row in contract.direct_screen.static_candidate_reporters
            ],
            "selected_static_reporters": list(selected_static),
            "results": [row.to_dict() for row in fit_rows],
        },
        "tune": {
            "case_ids": [case.case_id for case in contract.tune_cases],
            "candidate_order": [row.name for row in contract.direct_candidates],
            "control_order": list(CONTROL_ORDER),
            "results": [row.to_dict() for row in tune_rows],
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


__all__ = ["run_direct_tune_screen"]
