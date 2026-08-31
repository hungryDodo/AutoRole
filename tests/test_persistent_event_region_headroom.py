from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest

from autorole.experiment import persistent_event_region_headroom_execution as execution
from autorole.experiment import persistent_event_region_headroom_fit as fit_module
from autorole.experiment import persistent_event_region_headroom_diagnostics as diagnostics
from autorole.experiment import persistent_event_region_headroom as contract_module
from autorole.experiment.persistent_event_region_headroom import (
    FUTURE_ARM,
    PHYSICAL_GATE_AXES,
    PLANNED_GATE_AXES,
    REALIZED_GATE_AXES,
    REQUESTED_GATE_AXES,
    RESULT_ARMS,
    LocalPlannerFeature,
    PlannerMessage,
    build_case_runtime,
    load_contract,
    local_planner_feature,
    validate_recovery_roster,
)
from autorole.experiment.persistent_event_region_headroom_diagnostics import (
    CausalGlobalDiagnostic,
    FutureAwareDiagnostic,
    run_future_aware_global,
)
from autorole.experiment.persistent_event_region_headroom_evaluation import (
    environment_sha256,
    score_event_case,
    score_future_truth_ceiling,
)
from autorole.experiment.persistent_event_region_headroom_gate import (
    ArmCaseResult,
    PredictionAvailability,
    TaskDenominators,
    evaluate_admission,
)
from autorole.experiment.persistent_event_region_headroom_execution import (
    LocalNodeActor,
    PredictionRow,
    SinkDecoder,
    fit_reference,
)
from autorole.experiment.persistent_event_region_headroom_episode import (
    ReleasedEventEvaluation,
    _PredictionRegistry,
    build_event_handles,
    consumer_issue_realized,
)
from autorole.sim.episode_types import FastDecision, PowerIntent
from autorole.sim.episode_types import ActionMask


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/persistent_event_region_headroom_train_v1.json"
RUNNER = ROOT / "scripts/run_persistent_event_region_headroom.py"


@pytest.fixture(scope="module")
def contract():
    loaded = load_contract(CONTRACT)
    assert not loaded.actual_authorized
    return loaded


@pytest.fixture(scope="module")
def go_contract(tmp_path_factory):
    payload = json.loads(CONTRACT.read_text(encoding="utf-8"))
    payload["authorization"]["review_status"] = "go"
    payload["authorization"]["scientific_run_authorized"] = True
    path = tmp_path_factory.mktemp("event-authority") / "go.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_contract(path)
    assert loaded.actual_authorized
    return loaded


@pytest.fixture(scope="module")
def pending_contract(contract):
    return contract  # Canonical pending poison fixture.


def test_complete_contract_hash_locks_cases_arms_gates_and_stop(tmp_path: Path) -> None:
    original = json.loads(CONTRACT.read_text(encoding="utf-8"))
    mutations = (
        ("admission seed", lambda row: row["admission_cases"][0].__setitem__("event_seed", 999)),
        ("interval count", lambda row: row["admission_cases"][0].__setitem__("expected_link_intervals", 9)),
        ("arm boundary", lambda row: row["arms"][0].__setitem__("information", "free truth")),
        ("battery projection", lambda row: row["actions_decoder"].__setitem__("battery_projection", "axis mask only")),
        ("S8 legal constant", lambda row: row["actions_decoder"]["strong_legal_history_control"].__setitem__("fault_hazard", 0.01)),
        ("gate", lambda row: row["gates"].__setitem__("minimum_case_wins", 4)),
        ("stop", lambda row: row.__setitem__("stop_rule", "continue")),
    )
    for index, (label, mutate) in enumerate(mutations):
        payload = json.loads(json.dumps(original))
        mutate(payload)
        path = tmp_path / f"mutated-{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="complete frozen contract"):
            load_contract(path)
        assert label


def test_battery_projection_parser_requires_exact_text_after_document_hash(
    tmp_path: Path, monkeypatch,
) -> None:
    payload = json.loads(CONTRACT.read_text(encoding="utf-8"))
    payload["actions_decoder"]["battery_projection"] = "axis mask only"
    normalized = json.loads(json.dumps(payload))
    normalized["authorization"]["review_status"] = "pending_independent_review"
    normalized["authorization"]["scientific_run_authorized"] = False
    canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    monkeypatch.setattr(
        contract_module, "FROZEN_DOCUMENT_SHA256", hashlib.sha256(canonical).hexdigest(),
    )
    path = tmp_path / "rehashed-invalid-projection.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="whole-intent battery projection"):
        load_contract(path)


def test_actual_authority_is_atomic_and_checked_inside_public_api(
    contract, go_contract, pending_contract, tmp_path: Path, monkeypatch,
) -> None:
    assert not contract.actual_authorized and pending_contract is contract
    go_contract.require_actual_authority()

    with pytest.raises(RuntimeError, match="review_status=go"):
        pending_contract.require_actual_authority()

    called = False

    def forbidden_fit(_contract):
        nonlocal called
        called = True
        raise AssertionError("pending execution reached fit")

    monkeypatch.setattr(execution, "fit_reference", forbidden_fit)
    with pytest.raises(RuntimeError, match="review_status=go"):
        execution.run_headroom_experiment(pending_contract)
    assert not called

    original = json.loads(CONTRACT.read_text(encoding="utf-8"))
    for status, authority in (
        ("go", False), ("pending_independent_review", True),
    ):
        payload = json.loads(json.dumps(original))
        payload["authorization"]["review_status"] = status
        payload["authorization"]["scientific_run_authorized"] = authority
        path = tmp_path / f"invalid-{status}-{authority}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="change atomically"):
            load_contract(path)

    class ReachedFit(Exception):
        pass

    def reached_fit(_contract):
        raise ReachedFit

    monkeypatch.setattr(execution, "fit_reference", reached_fit)
    with pytest.raises(ReachedFit):
        execution.run_headroom_experiment(go_contract)


def test_every_public_scored_arm_and_diagnostic_requires_authority(
    pending_contract, monkeypatch,
) -> None:
    case = pending_contract.admission_cases[0]
    fitted = SimpleNamespace(actor_parameters=lambda: (32, (1, 2, 3, 4, 5)))
    truth_calls = 0

    def forbidden_truth(*_args, **_kwargs):
        nonlocal truth_calls
        truth_calls += 1
        raise AssertionError("pending scientific entry opened a truth tape")

    monkeypatch.setattr(fit_module, "build_case_runtime", forbidden_truth)
    monkeypatch.setattr(execution, "build_event_handles", forbidden_truth)
    monkeypatch.setattr(diagnostics, "build_event_handles", forbidden_truth)
    calls = (
        lambda: execution.fit_reference(pending_contract),
        lambda: execution.run_paid_arm(
            pending_contract, case, fitted, "paid_h3_persistent"
        ),
        lambda: execution.run_privileged_union(pending_contract, case, fitted),
        lambda: run_future_aware_global(pending_contract, case),
    )
    for call in calls:
        with pytest.raises(RuntimeError, match="review_status=go"):
            call()
    assert truth_calls == 0

    class PoisonRows:
        def __iter__(self):
            raise AssertionError("pending gate inspected result rows")

    with pytest.raises(RuntimeError, match="review_status=go"):
        evaluate_admission(pending_contract, PoisonRows())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="review_status=go"):
        score_event_case(pending_contract, PoisonRows())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="review_status=go"):
        score_future_truth_ceiling(
            pending_contract, PoisonRows()  # type: ignore[arg-type]
        )


def test_fit_tune_admission_seed_domains_are_pairwise_disjoint(contract) -> None:
    assert (len(contract.fit_cases), len(contract.tune_cases), len(contract.admission_cases)) == (4, 2, 6)
    for name in (
        "layout_seed", "graph_seed", "event_seed", "fault_seed", "link_seed",
        "resource_seed", "transport_seed",
    ):
        values = [getattr(case, name) for case in contract.all_cases]
        assert len(values) == len(set(values))


def test_recovery_rosters_are_nonzero_preregistered_and_regime_aligned(contract) -> None:
    for case in contract.admission_cases:
        runtime = build_case_runtime(contract, case)
        assert validate_recovery_roster(runtime) == {
            "sensor": case.expected_sensor_intervals,
            "node": case.expected_node_intervals,
            "link": case.expected_link_intervals,
        }

    runtime = build_case_runtime(contract, contract.admission_cases[0])
    active = runtime.task_tape.event_active.copy()
    start = int(np.flatnonzero(runtime.fault_tape.sensor_fault)[0] // 20)
    active[start - 3] = ~active[start]
    poisoned = SimpleNamespace(
        case=runtime.case,
        task_tape=SimpleNamespace(event_active=active, spec=runtime.task_tape.spec),
        fault_tape=runtime.fault_tape,
        link_tape=runtime.link_tape,
    )
    with pytest.raises(ValueError, match="activation boundary"):
        validate_recovery_roster(poisoned)


def _summary(
    contract, case_id: str, arm: str, *, loss: float, requested: int = 5,
    realized: int = 5, planned: int = 5, physical: int = 5, delivered: int = 9,
    environment: str | None = None,
) -> ArmCaseResult:
    case = next(row for row in contract.admission_cases if row.case_id == case_id)
    digest = environment or hashlib.sha256(case_id.encode()).hexdigest()
    return ArmCaseResult(
        arm=arm, case_id=case_id, contract_sha256=contract.document_sha256,
        environment_sha256=digest,
        episode_spec_sha256=hashlib.sha256(b"frozen-event-spec").hexdigest(),
        action_trace_sha256=hashlib.sha256(case_id.encode()).hexdigest(),
        transport_trace_sha256=hashlib.sha256((case_id + "-tx").encode()).hexdigest(),
        censor_deadline_us=100000,
        primary_loss=loss,
        denominators=TaskDenominators(
            64, 1280, 64, case.expected_active_steps, case.expected_active_steps,
            case.expected_sensor_intervals, case.expected_node_intervals,
            case.expected_link_intervals, 64,
        ),
        prediction_availability=PredictionAvailability(
            64, 64, 0, (0,) * 64, 0, 0,
        ),
        requested_work=tuple((name, requested) for name in REQUESTED_GATE_AXES),
        realized_work=tuple((name, realized) for name in REALIZED_GATE_AXES),
        planned_work=tuple((name, planned) for name in PLANNED_GATE_AXES),
        physical_work=tuple((name, physical) for name in PHYSICAL_GATE_AXES),
        failure_censored_latency_us=(100,) * 10,
        submitted_routes=10, delivered_routes=delivered,
    )


def _passing_rows(contract):
    rows = []
    losses = {
        "paid_h3_persistent": 0.8, "matched_direct": 1.0,
        "train_best_static": 1.1, "periodic": 1.2,
        "legal_heuristic": 1.3, "no_messages": 0.9,
    }
    for case in contract.admission_cases:
        rows.extend(
            _summary(contract, case.case_id, arm, loss=losses[arm])
            for arm in RESULT_ARMS
        )
    return rows


def test_whole_arm_gate_passes_and_privileged_or_mixed_environment_is_rejected(
    go_contract,
) -> None:
    contract = go_contract
    rows = _passing_rows(contract)
    result = evaluate_admission(contract, rows)
    assert result["decision"] == "GO_DESIGN"
    assert all(row["reference_arm"] == "matched_direct" for row in result["case_results"])
    assert result["persistence_gain_removed_fraction"] == pytest.approx(1.0)

    mismatched = list(rows)
    target = mismatched[0]
    mismatched[0] = _summary(
        contract, target.case_id, target.arm, loss=target.primary_loss,
        environment="f" * 64,
    )
    with pytest.raises(ValueError, match="share one environment"):
        evaluate_admission(contract, mismatched)
    assert environment_sha256({"transport_seed": 1}) != environment_sha256({"transport_seed": 2})

    mismatched_spec = list(rows)
    mismatched_spec[0] = replace(target, episode_spec_sha256="e" * 64)
    with pytest.raises(ValueError, match="episode spec/deadline"):
        evaluate_admission(contract, mismatched_spec)

    with pytest.raises(ValueError, match="only paid result arms"):
        _summary(contract, "admission_1", "causal_global_union", loss=0.0)
    with pytest.raises(ValueError, match="only paid result arms"):
        _summary(contract, "admission_1", FUTURE_ARM, loss=0.0)
    diagnostic = CausalGlobalDiagnostic("admission_1", {"primary_loss": 0.0})
    with pytest.raises(TypeError, match="ArmCaseResult"):
        evaluate_admission(contract, list(rows) + [diagnostic])


def test_five_case_wins_cannot_hide_a_failed_aggregate_task_gate(go_contract) -> None:
    rows = _passing_rows(go_contract)
    for case_index, case in enumerate(go_contract.admission_cases):
        target_loss = 0.84 if case_index < 5 else 2.0
        for index, row in enumerate(rows):
            if row.case_id == case.case_id and row.arm == "paid_h3_persistent":
                rows[index] = replace(row, primary_loss=target_loss)
            elif row.case_id == case.case_id and row.arm == "no_messages":
                rows[index] = replace(row, primary_loss=target_loss + 0.1)
    result = evaluate_admission(go_contract, rows)
    assert result["gates"]["paired_case_wins"] is True
    assert result["gates"]["aggregate_task_gain_15_percent"] is False
    assert result["decision"] == "STOP"


def test_aggregate_message_effect_requires_five_paired_case_effects(go_contract) -> None:
    rows = _passing_rows(go_contract)
    for index, row in enumerate(rows):
        if row.arm == "no_messages":
            rows[index] = replace(
                row,
                primary_loss=(0.94 if row.case_id == "admission_1" else 0.8),
            )
    result = evaluate_admission(go_contract, rows)
    assert result["gates"]["messages_remove_ten_percent_gain"] is True
    assert result["message_gain_removed_passing_cases"] == 1
    assert (
        result["gates"]["messages_remove_ten_percent_gain_in_five_cases"]
        is False
    )
    assert result["decision"] == "STOP"


def test_observability_ceilings_are_hard_typed_and_work_free(contract) -> None:
    by_name = {arm.name: arm for arm in contract.arms}
    assert not by_name["causal_global_union"].noncausal
    future = by_name[FUTURE_ARM]
    assert future.noncausal and not future.admission_eligible
    assert not future.telemetry_accounted
    rows = (
        CausalGlobalDiagnostic("admission_1", {"primary_loss": 0.5}),
        FutureAwareDiagnostic("admission_1", {"primary_loss": 0.0}),
    )
    assert [row.noncausal for row in rows] == [False, True]
    for row in rows:
        fields = set(row.__dataclass_fields__)
        assert not fields & {
            "requested_work", "realized_work", "planned_work", "physical_work"
        }
        assert not row.admission_eligible and not row.telemetry_accounted


@pytest.mark.parametrize(
    ("field", "value", "failed_gate"),
    (
        ("physical", 6, "physical_work_noninferior"),
        ("realized", 6, "realized_work_noninferior"),
        ("planned", 6, "planned_work_noninferior"),
        ("delivered", 8, "failure_rate_noninferior"),
    ),
)
def test_retry_planned_and_failure_regressions_fail_independently(
    go_contract, field: str, value: int, failed_gate: str,
) -> None:
    contract = go_contract
    rows = _passing_rows(contract)
    target = rows[0]
    replacements = {"physical": 5, "realized": 5, "planned": 5, "delivered": 9}
    replacements[field] = value
    rows[0] = _summary(
        contract, target.case_id, target.arm,
        loss=target.primary_loss, **replacements
    )
    message_index = next(
        index for index, row in enumerate(rows)
        if row.case_id == target.case_id and row.arm == "no_messages"
    )
    message = rows[message_index]
    rows[message_index] = replace(
        rows[0], arm="no_messages", primary_loss=message.primary_loss,
    )
    result = evaluate_admission(contract, rows)
    assert result["decision"] == "STOP"
    assert result["gates"][failed_gate] is False


def test_arm_case_result_rejects_zero_route_denominator(contract) -> None:
    base = _summary(
        contract, "admission_1", "paid_h3_persistent", loss=1.0
    )
    with pytest.raises(ValueError, match="nonzero"):
        replace(
            base, failure_censored_latency_us=(), submitted_routes=0,
            delivered_routes=0,
        )


def test_gate_rejects_contract_or_denominator_mix_and_stops_availability_poison(
    go_contract,
) -> None:
    contract = go_contract
    rows = _passing_rows(contract)
    target = rows[0]
    mixed_contract = list(rows)
    mixed_contract[0] = replace(target, contract_sha256="f" * 64)
    with pytest.raises(ValueError, match="exact authorized contract"):
        evaluate_admission(contract, mixed_contract)

    bad_denominator = list(rows)
    bad_denominator[0] = replace(
        target,
        denominators=replace(target.denominators, presence_steps=63),
    )
    with pytest.raises(ValueError, match="frozen case roster"):
        evaluate_admission(contract, bad_denominator)

    bad_availability = list(rows)
    bad_availability[0] = replace(
        target,
        prediction_availability=PredictionAvailability(
            64, 63, 1, (1,) + (0,) * 63, 1, 1,
        ),
    )
    message_index = next(
        index for index, row in enumerate(bad_availability)
        if row.case_id == target.case_id and row.arm == "no_messages"
    )
    bad_availability[message_index] = replace(
        bad_availability[0], arm="no_messages",
        primary_loss=bad_availability[message_index].primary_loss,
    )
    outcome = evaluate_admission(contract, bad_availability)
    assert outcome["decision"] == "STOP"
    assert not outcome["gates"]["prediction_failure_noninferior"]
    assert not outcome["gates"]["prediction_age_noninferior"]


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("action_trace_sha256", "f" * 64),
        ("transport_trace_sha256", "e" * 64),
        ("submitted_routes", 11),
    ),
)
def test_gate_rejects_forged_no_message_replay(
    go_contract, field: str, value,
) -> None:
    contract = go_contract
    rows = _passing_rows(contract)
    index = next(row for row, value_row in enumerate(rows) if value_row.arm == "no_messages")
    intervention = rows[index]
    updates = {field: value}
    if field == "submitted_routes":
        updates["failure_censored_latency_us"] = (100,) * 11
    rows[index] = replace(intervention, **updates)
    with pytest.raises(ValueError, match="exact target action/transport/work replay"):
        evaluate_admission(contract, rows)


def test_fit_reference_never_constructs_an_admission_case(
    go_contract, monkeypatch,
) -> None:
    calls = []
    original = fit_module.build_case_runtime

    def tracked(current_contract, case):
        calls.append(case.split)
        return original(current_contract, case)

    monkeypatch.setattr(fit_module, "build_case_runtime", tracked)
    fitted = fit_reference(go_contract)
    assert calls == ["fit"] * 4 + ["tune"] * 2
    assert len(fitted.static_reporters) == 5 and fitted.threshold_q7 in (16, 32, 48, 64)


def test_replaced_fit_capability_is_rejected_before_rollout(
    go_contract, monkeypatch,
) -> None:
    fitted = fit_reference(go_contract)
    rollout_calls = 0

    def forbidden_rollout(*_args, **_kwargs):
        nonlocal rollout_calls
        rollout_calls += 1
        raise AssertionError("forged fit reached admission rollout")

    monkeypatch.setattr(execution, "build_event_handles", forbidden_rollout)
    poisons = (
        replace(fitted, threshold_q7=64 if fitted.threshold_q7 != 64 else 48),
        replace(fitted, static_reporters=(0, 1, 2, 3, 4)),
        replace(fitted, fit_tape_sha256=("f" * 64,) * 4),
        replace(fitted, tune_tape_sha256=("e" * 64,) * 2),
    )
    for poisoned in poisons:
        with pytest.raises(ValueError, match="fit_reference-issued"):
            execution.run_paid_arm(
                go_contract, go_contract.admission_cases[0],
                poisoned, "paid_h3_persistent",
            )
    assert rollout_calls == 0


def test_runner_dry_run_is_deterministic_real_seam_and_write_free() -> None:
    command = [
        sys.executable, str(RUNNER), "--contract", str(CONTRACT), "--dry-run",
    ]
    status_before = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout
    first = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    second = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    assert first.stdout == second.stdout
    payload = json.loads(first.stdout)
    assert payload["ready"] and not payload["scientific_run"] and not payload["writes_output"]
    assert payload["seam_smoke"]["relay_hops"] == 1
    assert payload["seam_smoke"]["message_available_step"] == 1
    assert payload["seam_smoke"]["feedback_records"] >= 1
    assert not payload["seam_smoke"]["admission_eligible"]
    assert not payload["seam_smoke"]["scientific_run"]
    status_after = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout
    assert status_after == status_before


def test_actual_runner_cannot_bypass_pending_authority_with_token(
    tmp_path: Path,
) -> None:
    payload = json.loads(CONTRACT.read_text(encoding="utf-8"))
    payload["authorization"]["review_status"] = "pending_independent_review"
    payload["authorization"]["scientific_run_authorized"] = False
    pending = tmp_path / "pending.json"
    pending.write_text(json.dumps(payload), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable, str(RUNNER), "--contract", str(pending),
            "--execute-reviewed", "--reviewer-go",
            "GO:autorole-persistent-event-region-headroom-train-v1",
        ],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "review_status=go" in completed.stderr


def test_every_new_file_remains_below_six_hundred_lines() -> None:
    paths = (
        ROOT / "src/autorole/experiment/persistent_event_region_headroom.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_diagnostics.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_dry.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_dto.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_evaluation.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_fit.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_gate.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_execution.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_episode.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_policy.py",
        ROOT / "src/autorole/experiment/persistent_event_region_headroom_replay.py",
        ROOT / "tests/test_persistent_event_region_headroom_runtime.py",
        CONTRACT, RUNNER, Path(__file__),
    )
    assert all(len(path.read_text(encoding="utf-8").splitlines()) < 600 for path in paths)
