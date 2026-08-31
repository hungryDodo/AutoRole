from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import pytest

from autorole.experiment.persistent_signed_headroom_contract import (
    CONTROL_ORDER,
    MESSAGE_ABLATION_ARM,
    load_signed_headroom_contract,
)
from autorole.experiment.persistent_signed_headroom_evaluation import (
    ArmCaseResult,
    LatencyResult,
    PredictionAvailability,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
    evaluate_paid_arm,
)
from autorole.experiment.persistent_signed_headroom_diagnostics import (
    FutureAwareDiagnosticResult,
    PrivilegedDiagnosticResult,
    evaluate_future_aware,
    evaluate_privileged_union,
)
from autorole.experiment.persistent_signed_headroom_prediction import (
    EngineeringPredictionAvailability,
    PREDICTION_PROTOCOL,
)
from autorole.experiment.persistent_signed_headroom_gate import (
    evaluate_train_gate,
    select_fit_grid_static_reporters,
)
from autorole.experiment.persistent_signed_headroom_episode import (
    EngineeringReleasedEvaluation,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "configs/experiments/persistent_signed_paid_h3_headroom_train_v1.json"
)


def _authorized_document() -> dict[str, object]:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"]["review_status"] = "go"
    document["execution"]["scientific_run_authorized"] = True
    return document


CONFIG_SHA256 = hashlib.sha256(json.dumps(
    _authorized_document(), sort_keys=True, separators=(",", ":"), allow_nan=False,
).encode("utf-8")).hexdigest()


def _result(
    case_id: str,
    arm: str,
    mse: float,
    work: int,
    *,
    environment: str = "a" * 64,
) -> ArmCaseResult:
    if arm == "paid_h3_persistent":
        role, eligible = "candidate", True
    elif arm in CONTROL_ORDER:
        role, eligible = "control", True
    else:
        role, eligible = "ablation", False
    return ArmCaseResult(
        case_id=case_id,
        case_roster="admission",
        arm=arm,
        gate_role=role,
        admission_eligible=eligible,
        telemetry_accounted=True,
        contract_config_sha256=CONFIG_SHA256,
        environment_sha256=environment,
        episode_spec_sha256="c" * 64,
        action_trace_sha256="d" * 64,
        censor_deadline_us=100_000,
        prediction_cut=PREDICTION_PROTOCOL,
        prediction_consumer=0,
        prediction_availability=PredictionAvailability(
            64, 64, 0, (), (0,) * 64, 0, 0.0
        ),
        task=TaskLoss(mse * 1280, 1280, mse),
        requested=RequestedWork(work, work, work, work, work, work),
        realized=RealizedWork(work, work, work, work, work),
        transport=TransportWork(work, work, work, work, work, work),
        latency=LatencyResult(1, 0, (work,), work, 0.0),
    )


def _canonical_contract():
    document = _authorized_document()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "authorized.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        contract = load_signed_headroom_contract(path)
    assert contract.execution.actual_authorized
    return contract


def _passing_matrix(*, one_task_failure: bool = True) -> tuple[ArmCaseResult, ...]:
    contract = _canonical_contract()
    rows = []
    for index, case in enumerate(contract.admission_cases):
        candidate_mse = 7.0 if one_task_failure and index == 5 else 6.0
        rows.extend((
            _result(case.case_id, "paid_h3_persistent", candidate_mse, 110),
            _result(case.case_id, "matched_direct", 10.0, 100),
            _result(case.case_id, "fit_grid_static_reporters", 8.0, 120),
            _result(case.case_id, "periodic_round_robin", 9.0, 80),
            _result(case.case_id, "legal_local_delta_age", 11.0, 70),
            _result(case.case_id, "paid_h3_no_messages", candidate_mse + 0.3, 110),
        ))
    return tuple(rows)


def _fit_matrix():
    contract = _canonical_contract()
    result = {}
    for index, reporters in enumerate(contract.protocol.static_candidate_reporters):
        result[reporters] = tuple(
            replace(
                _result(case.case_id, "fit_grid_static_reporters", 1.0 + index, 10),
                case_roster="fit",
            )
            for case in contract.fit_cases
        )
    return contract, result


def test_gate_uses_whole_reference_arm_and_exact_case_thresholds() -> None:
    contract = _canonical_contract()
    gate = evaluate_train_gate(contract, _passing_matrix())
    assert gate["passing_cases"] == 5
    assert gate["decision"] == "GO_TRAIN_HEADROOM"
    assert all(
        row["reference_arm"] == "fit_grid_static_reporters"
        for row in gate["case_results"]
    )
    # Candidate work 110 is worse than periodic's 80, but task reference is the
    # complete static arm with work 120; no cross-arm task/work splice is allowed.
    assert gate["case_results"][0]["all_accounting_and_latency_nonincrease"]
    assert gate["case_results"][0]["relative_mse_gain"] == pytest.approx(0.25)
    assert gate["case_results"][5]["relative_mse_gain"] == pytest.approx(0.125)
    assert gate["case_results"][5]["case_pass"] is False
    assert all(summary["passing_cases"] == 6 for summary in gate["ablations"].values())
    persistence = gate["ablations"]["paid_h3_no_persistence"]
    assert persistence["source_arm"] == "matched_direct"
    assert persistence["reuses_existing_whole_arm"] is True
    json.dumps(gate, sort_keys=True, allow_nan=False)


def test_fit_selector_requires_exact_ordered_paired_roster() -> None:
    contract, matrix = _fit_matrix()
    assert select_fit_grid_static_reporters(contract, matrix) == (
        contract.protocol.static_candidate_reporters[0]
    )
    first = contract.protocol.static_candidate_reporters[0]
    original = matrix[first]
    bad_rosters = (
        (original[0], original[0], original[1]),
        (original[0],),
        tuple(reversed(original)),
    )
    for rows in bad_rosters:
        poisoned = dict(matrix)
        poisoned[first] = rows
        with pytest.raises(ValueError, match="complete fit roster"):
            select_fit_grid_static_reporters(contract, poisoned)

    second = contract.protocol.static_candidate_reporters[1]
    poisoned = dict(matrix)
    poisoned[second] = (
        replace(matrix[second][0], environment_sha256="9" * 64),
        matrix[second][1],
    )
    with pytest.raises(ValueError, match="one case environment"):
        select_fit_grid_static_reporters(contract, poisoned)


def test_gate_fails_environment_pairing_instead_of_using_case_id() -> None:
    contract = _canonical_contract()
    rows = list(_passing_matrix())
    target = next(
        index for index, row in enumerate(rows)
        if row.case_id == "train_0" and row.arm == "matched_direct"
    )
    rows[target] = replace(rows[target], environment_sha256="b" * 64)
    with pytest.raises(ValueError, match="exactly one environment"):
        evaluate_train_gate(contract, tuple(rows))


def test_gate_rejects_a_row_from_another_contract_identity() -> None:
    contract = _canonical_contract()
    rows = list(_passing_matrix())
    rows[0] = replace(rows[0], contract_config_sha256="f" * 64)
    with pytest.raises(ValueError, match="exact admission contract identity"):
        evaluate_train_gate(contract, tuple(rows))


def test_scientific_rows_reject_short_denominators_and_forged_ages() -> None:
    row = _result("train_0", "paid_h3_persistent", 1.0, 1)
    with pytest.raises(ValueError, match="exactly 64x20"):
        replace(row, task=TaskLoss(64.0, 64, 1.0))
    short = EngineeringPredictionAvailability(1, 1, 0, (), (0,), 0, 0.0)
    with pytest.raises(ValueError, match="exactly 64x20"):
        replace(row, prediction_availability=short)
    with pytest.raises(ValueError, match="increment"):
        PredictionAvailability(
            64, 0, 64, tuple(range(64)), (1,) * 64, 1, 1.0
        )


def test_gate_rejects_any_no_message_trace_or_availability_drift() -> None:
    contract = _canonical_contract()
    baseline = list(_passing_matrix())
    index = next(
        offset for offset, row in enumerate(baseline)
        if row.case_id == "train_0" and row.arm == "paid_h3_no_messages"
    )
    row = baseline[index]
    changed_availability = PredictionAvailability(
        64, 63, 1, (0,), (1,) + (0,) * 63, 1, 1 / 64
    )
    poisons = (
        replace(row, action_trace_sha256="e" * 64),
        replace(
            row,
            transport=replace(
                row.transport, retry_attempts=row.transport.retry_attempts + 1
            ),
        ),
        replace(row, latency=LatencyResult(1, 1, (100_001,), 100_001, 1.0)),
        replace(row, prediction_availability=changed_availability),
    )
    for poison in poisons:
        rows = baseline.copy()
        rows[index] = poison
        with pytest.raises(ValueError, match="candidate replay trace"):
            evaluate_train_gate(contract, tuple(rows))


def test_no_gain_has_finite_zero_attribution_and_stops() -> None:
    contract = _canonical_contract()
    rows = []
    for case in contract.admission_cases:
        rows.extend(
            _result(case.case_id, arm, 8.0, 100)
            for arm in (
                "paid_h3_persistent", *CONTROL_ORDER, MESSAGE_ABLATION_ARM
            )
        )
    gate = evaluate_train_gate(contract, tuple(rows))
    assert gate["decision"] == "STOP"
    assert gate["aggregate_relative_mse_gain"] == 0.0
    assert all(
        summary["aggregate_defined"] is False
        and summary["aggregate_fraction"] == 0.0
        for summary in gate["ablations"].values()
    )
    json.dumps(gate, sort_keys=True, allow_nan=False)


def test_diagnostics_are_distinct_no_work_types_and_never_gate_rows() -> None:
    task = TaskLoss(0.0, 10, 0.0)
    union = PrivilegedDiagnosticResult(
        case_id="train_0",
        case_roster="admission",
        contract_config_sha256="a" * 64,
        environment_sha256="b" * 64,
        episode_spec_sha256="c" * 64,
        arm="causal_global_union",
        admission_eligible=False,
        telemetry_accounted=False,
        source_paid_arm="paid_h3_persistent",
        task=task,
    )
    future = FutureAwareDiagnosticResult(
        case_id="train_0",
        case_roster="admission",
        contract_config_sha256="a" * 64,
        environment_sha256="b" * 64,
        episode_spec_sha256="c" * 64,
        arm="future_aware_global",
        admission_eligible=False,
        telemetry_accounted=False,
        noncausal=True,
        task=task,
    )
    assert union.contract_config_sha256 == future.contract_config_sha256
    assert union.environment_sha256 == future.environment_sha256
    assert union.episode_spec_sha256 == future.episode_spec_sha256
    assert not hasattr(union, "requested") and not hasattr(future, "requested")
    assert not isinstance(union, ArmCaseResult)
    assert not isinstance(future, ArmCaseResult)


def test_pending_diagnostics_reject_engineering_truth_before_access(
    tmp_path: Path,
) -> None:
    class PoisonTruth:
        def __getattribute__(self, name):
            raise AssertionError(f"diagnostic touched poison truth: {name}")

    canonical = json.dumps({}, sort_keys=True, separators=(",", ":"))
    released = EngineeringReleasedEvaluation(
        case_id="train_0",
        task_tape=PoisonTruth(),  # type: ignore[arg-type]
        predictions=(),
        message_replay_predictions=None,
        results=(),
        environment_json=canonical,
        environment_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
    )
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"]["review_status"] = "pending_independent_review"
    document["execution"]["scientific_run_authorized"] = False
    pending_path = tmp_path / "pending.json"
    pending_path.write_text(json.dumps(document), encoding="utf-8")
    pending = load_signed_headroom_contract(pending_path)
    with pytest.raises(RuntimeError, match="review_status=go"):
        evaluate_privileged_union(
            pending, released, source_paid_arm="paid_h3_persistent"  # type: ignore[arg-type]
        )
    with pytest.raises(RuntimeError, match="review_status=go"):
        evaluate_future_aware(pending, released)  # type: ignore[arg-type]

    authorized = _canonical_contract()
    with pytest.raises(TypeError, match="scientific released truth"):
        evaluate_privileged_union(
            authorized, released, source_paid_arm="paid_h3_persistent"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="scientific released truth"):
        evaluate_future_aware(authorized, released)  # type: ignore[arg-type]


def test_censor_deadline_is_not_a_caller_override() -> None:
    assert "step_duration_us" not in evaluate_paid_arm.__annotations__
    with pytest.raises(ValueError, match="nearest-rank"):
        LatencyResult(2, 1, (5, 100_001), 5, 0.5)
