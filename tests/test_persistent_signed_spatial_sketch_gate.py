from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

import autorole.experiment.persistent_signed_spatial_sketch_evaluation as evaluation
from autorole.experiment.persistent_signed_headroom_evaluation import (
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    CONTROL_ORDER,
    load_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_evaluation import (
    DIRECT_ARM,
    STATIC_ARM,
    PrimitiveOrMacWork,
    SpatialArmResult,
    evaluate_direct_tune_gate,
    select_static_reporters,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    SpatialPredictionAvailability,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_step_end_spatial_sketch_train_v1.json"


def _go_contract(tmp_path: Path):
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"]["tune_screen_review_status"] = "go"
    document["execution"]["tune_screen_authorized"] = True
    path = tmp_path / "go.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return load_spatial_sketch_contract(path)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _result(
    contract,
    *,
    case_id: str,
    roster: str,
    arm: str,
    squared_error_sum: float,
    candidate_name: str | None = None,
    static_reporters: tuple[int, ...] | None = None,
) -> SpatialArmResult:
    availability = SpatialPredictionAvailability(
        target_steps=64,
        issued_steps=64,
        failed_target_steps=0,
        unavailable_target_steps=(),
        application_age_steps=(0,) * 64,
        p99_application_age_steps=0,
        failure_rate=0.0,
    )
    result = SpatialArmResult(
        case_id=case_id,
        case_roster=roster,
        arm=arm,
        candidate_name=candidate_name,
        static_reporters=static_reporters,
        contract_config_sha256=contract.config_sha256,
        environment_sha256=_digest("environment:" + case_id),
        episode_spec_sha256=_digest("spec"),
        action_trace_sha256=_digest(
            f"{case_id}:{arm}:{candidate_name}:{static_reporters}"
        ),
        tree_sha256=_digest("tree:" + case_id),
        decoder_sha256=_digest("decoder:" + str(candidate_name)),
        prediction_availability=availability,
        task=TaskLoss(
            squared_error_sum=squared_error_sum,
            denominator=1280,
            mse=squared_error_sum / 1280,
        ),
        requested=RequestedWork(),
        realized=RealizedWork(),
        transport=TransportWork(),
        latency=LatencyResult(1, 0, (100,), 100, 0.0),
        primitive_or_mac=PrimitiveOrMacWork(),
        physical_feasible=True,
    )
    evaluation._ISSUED_ARM_RESULTS.add(result)
    return result


def test_fit_selection_and_direct_gate_use_exact_whole_arm_rosters(tmp_path: Path) -> None:
    contract = _go_contract(tmp_path)
    fit_rows = tuple(
        _result(
            contract,
            case_id=case.case_id,
            roster="fit",
            arm=STATIC_ARM,
            static_reporters=reporters,
            squared_error_sum=float(120 - index * 10),
        )
        for index, reporters in enumerate(contract.direct_screen.static_candidate_reporters)
        for case in contract.fit_cases
    )
    selected_static = select_static_reporters(contract, fit_rows)
    assert selected_static == contract.direct_screen.static_candidate_reporters[-1]

    tune_rows = []
    candidate_errors = (80.0, 90.0, 95.0)
    for candidate, error in zip(contract.direct_candidates, candidate_errors):
        for case in contract.tune_cases:
            tune_rows.append(_result(
                contract,
                case_id=case.case_id,
                roster="tune",
                arm=DIRECT_ARM,
                candidate_name=candidate.name,
                squared_error_sum=error,
            ))
    for arm in CONTROL_ORDER:
        for case in contract.tune_cases:
            tune_rows.append(_result(
                contract,
                case_id=case.case_id,
                roster="tune",
                arm=arm,
                static_reporters=selected_static if arm == STATIC_ARM else None,
                squared_error_sum=100.0,
            ))
    gate = evaluate_direct_tune_gate(
        contract, tuple(tune_rows), selected_static_reporters=selected_static,
    )
    assert gate.decision == "PASS_DIRECT_SPATIAL_HEADROOM"
    assert gate.selected_candidate == contract.direct_candidates[0].name
    assert gate.passing_cases == 2
    assert gate.aggregate_relative_mse_gain == 0.2
    assert not gate.work_used_for_gate

    poison = (replace(tune_rows[0], task=TaskLoss(79.0, 1280, 79.0 / 1280)),) + tuple(
        tune_rows[1:]
    )
    with pytest.raises(TypeError, match="scorer-issued"):
        evaluate_direct_tune_gate(
            contract, poison, selected_static_reporters=selected_static,
        )


def test_gate_stops_when_both_cases_are_below_fifteen_percent(tmp_path: Path) -> None:
    contract = _go_contract(tmp_path)
    selected_static = contract.direct_screen.static_candidate_reporters[0]
    rows = []
    for candidate, error in zip(contract.direct_candidates, (90.0, 95.0, 99.0)):
        for case in contract.tune_cases:
            rows.append(_result(
                contract, case_id=case.case_id, roster="tune", arm=DIRECT_ARM,
                candidate_name=candidate.name, squared_error_sum=error,
            ))
    for arm in CONTROL_ORDER:
        for case in contract.tune_cases:
            rows.append(_result(
                contract, case_id=case.case_id, roster="tune", arm=arm,
                static_reporters=selected_static if arm == STATIC_ARM else None,
                squared_error_sum=100.0,
            ))
    gate = evaluate_direct_tune_gate(
        contract, tuple(rows), selected_static_reporters=selected_static,
    )
    assert gate.decision == "STOP_NO_DIRECT_SPATIAL_HEADROOM"
    assert gate.passing_cases == 0
    assert gate.aggregate_relative_mse_gain == 0.1
