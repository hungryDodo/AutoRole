from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    load_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    evaluate_control_release,
    evaluate_legal_trace_bundle,
    select_kernel_candidate,
    select_static_reporters,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    execute_kernel_trace,
)
from autorole.experiment.persistent_signed_kernel_filter_gate import (
    KernelTuneCase,
    KernelTuneGate,
    _work_nonincrease,
    evaluate_kernel_tune_gate,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_causal_kernel_filter_train_v1.json"


@pytest.fixture(scope="module")
def contract():
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update({
        "tune_review_status": "go",
        "tune_authorized": True,
    })
    return load_kernel_filter_contract(
        CONFIG, snapshot_bytes=json.dumps(document).encode("utf-8")
    )


@pytest.fixture(scope="module")
def fit_evidence(contract):
    static_rows = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        for case in contract.fit_cases:
            static_rows.append(evaluate_control_release(
                contract,
                execute_kernel_trace(
                    contract,
                    case,
                    mode="fit_grid_static_reporters_same_cut",
                    static_reporters=reporters,
                ),
            ))
    bundles = tuple(
        evaluate_legal_trace_bundle(
            contract,
            execute_kernel_trace(
                contract, case, mode="legal_local_delta_age_same_cut"
            ),
        )
        for case in contract.fit_cases
    )
    return tuple(static_rows), bundles


def test_fit_selection_uses_exact_ordered_two_case_rosters(
    contract, fit_evidence
) -> None:
    static_rows, bundles = fit_evidence
    selected_static = select_static_reporters(contract, static_rows)
    selected_candidate = select_kernel_candidate(contract, bundles)
    assert selected_static in contract.direct_screen.static_candidate_reporters
    assert any(selected_candidate is row for row in contract.candidates)
    assert tuple(row.case_id for row in bundles) == ("fit_0", "fit_1")
    assert all(len(row.candidates) == 3 for row in bundles)


def test_replaced_fit_capabilities_cannot_enter_selection(
    contract, fit_evidence
) -> None:
    static_rows, bundles = fit_evidence
    forged_row = replace(static_rows[0])
    with pytest.raises(TypeError, match="scorer-issued"):
        select_static_reporters(contract, (forged_row,) + static_rows[1:])
    forged_bundle = replace(bundles[0])
    with pytest.raises(TypeError, match="one-release"):
        select_kernel_candidate(contract, (forged_bundle, bundles[1]))


def test_same_trace_work_guard_detects_any_physical_regression(
    fit_evidence,
) -> None:
    _, bundles = fit_evidence
    candidate = bundles[0].candidates[0]
    control = bundles[0].control
    assert _work_nonincrease(candidate, control)
    poisoned_transport = replace(
        candidate.transport,
        tx_frame_bytes=candidate.transport.tx_frame_bytes + 1,
    )
    assert not _work_nonincrease(
        replace(candidate, transport=poisoned_transport), control
    )
    poisoned_age = replace(
        candidate.prediction_availability,
        application_age_steps=tuple(
            age + 1 for age in candidate.prediction_availability.application_age_steps
        ),
        p99_application_age_steps=(
            candidate.prediction_availability.p99_application_age_steps + 1
        ),
    )
    assert not _work_nonincrease(
        replace(candidate, prediction_availability=poisoned_age), control
    )


def test_pending_authority_blocks_gate_before_row_validation() -> None:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update({
        "tune_review_status": "pending",
        "tune_authorized": False,
    })
    pending = load_kernel_filter_contract(
        CONFIG, snapshot_bytes=json.dumps(document).encode("utf-8")
    )
    with pytest.raises(RuntimeError, match="requires go/true"):
        evaluate_kernel_tune_gate(
            pending,
            (),
            (),
            selected_candidate=pending.candidates[0],
            selected_static_reporters=pending.direct_screen.static_candidate_reporters[0],
        )


def test_gate_types_lock_both_task_thresholds_and_work() -> None:
    rows = (
        KernelTuneCase(
            "tune_0", CONTROL_ORDER[0], 1.0, 1.0, 0.75,
            0.25, 0.25, True, True,
        ),
        KernelTuneCase(
            "tune_1", CONTROL_ORDER[1], 1.0, 1.0, 0.75,
            0.25, 0.25, True, True,
        ),
    )
    gate = KernelTuneGate(
        decision="PASS_CAUSAL_KERNEL_FILTER_HEADROOM",
        selected_candidate="gaussian_sigma12m_q12",
        selected_static_reporters=(1, 2, 3, 4),
        cases=rows,
        passing_cases=2,
        aggregate_candidate_mse=0.75,
        aggregate_same_trace_mse=1.0,
        aggregate_whole_reference_mse=1.0,
        aggregate_same_trace_gain=0.25,
        aggregate_whole_reference_gain=0.25,
        aggregate_work_nonincrease=True,
    )
    assert gate.decision.startswith("PASS")
    with pytest.raises(ValueError, match="decision differs"):
        replace(gate, decision="STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM")
    with pytest.raises(ValueError, match="frozen predicate"):
        replace(rows[0], work_nonincrease=False, passed=True)
