from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import autorole.experiment.persistent_signed_a_optimal_execution as execution_module
from autorole.experiment.persistent_signed_a_optimal_contract import (
    CANDIDATE_ARM,
    SAME_TRACE_ARM,
    load_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_evaluation import (
    AOptimalArmResult,
)
from autorole.experiment.persistent_signed_a_optimal_execution import (
    a_optimal_fast_decision,
    a_optimal_power_intent,
    a_optimal_resource_state,
    execute_a_optimal_trace,
)
from autorole.experiment.persistent_signed_a_optimal_gate import (
    AOptimalCaseGate,
    AOptimalGate,
    WorkGuard,
    _dominates,
    _metric_map,
    _same_trace,
    _work_guard,
    evaluate_a_optimal_gate,
)
from autorole.experiment.persistent_signed_a_optimal_schedule import (
    AOptimalScheduleWork,
)
from autorole.experiment.persistent_signed_headroom_evaluation import (
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KERNEL_ARM,
    STATIC_ARM,
    KernelArmResult,
    KernelPrimitiveWork,
    KernelTraceBundle,
    _padding_checksum,
)
from autorole.experiment.persistent_signed_spatial_sketch_policy import (
    DirectNodeRole,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    SpatialPredictionAvailability,
)
from autorole.sim.episode_types import (
    ActionMask,
    LocalCausalObservation,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT
    / "configs/experiments/persistent_signed_public_a_optimal_kernel_train_v1.json"
)
SHA = "1" * 64


def _pending_contract():
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update(
        {"screen_review_status": "pending", "screen_authorized": False}
    )
    return load_a_optimal_contract(
        CONFIG, snapshot_bytes=json.dumps(document, sort_keys=True).encode("utf-8")
    )


def _mask() -> ActionMask:
    return ActionMask(True, True, ("none", "tiny", "rich"), True, True, True, 95_000, 1, 3)


def _pre(node: int, state: ResourceState, battery: int = 100) -> PreSenseContext:
    observation = LocalCausalObservation(
        node_id=node,
        step=0,
        phase="pre_sense",
        resource_state=state,
        battery_units=battery,
        previous_sample_q7=None,
        previous_sample_age=None,
        local_reset=True,
    )
    return PreSenseContext(observation, _mask())


def _post(
    node: int, state: ResourceState, intent: PowerIntent, sample: int | None
) -> PostSenseContext:
    observation = LocalCausalObservation(
        node_id=node,
        step=0,
        phase="post_sense",
        resource_state=state,
        battery_units=100,
        previous_sample_q7=None,
        previous_sample_age=None,
        sample_requested=intent.sense,
        current_sample_q7=sample,
        local_reset=True,
    )
    return PostSenseContext(observation, _mask(), intent)


def test_candidate_resource_and_power_rules_have_no_nonreporter_probe() -> None:
    contract = load_a_optimal_contract(CONFIG)
    reporter = DirectNodeRole(4, 0, False, True, False)
    relay = DirectNodeRole(5, 0, False, False, True)
    idle = DirectNodeRole(6, 0, False, False, False)
    reporter_state = a_optimal_resource_state(reporter, contract)
    relay_state = a_optimal_resource_state(relay, contract)
    idle_state = a_optimal_resource_state(idle, contract)
    assert reporter_state.sensing_budget == 8
    assert reporter_state.tx_budget_bytes == 8
    assert relay_state.sensing_budget == 0 and relay_state.listen_budget_us > 0
    assert idle_state.sensing_budget == 0
    assert idle_state.compute_budget_units == idle_state.listen_budget_us == 0
    assert idle_state.tx_budget_bytes == 0 and idle_state.max_hops == 0
    previous = PowerIntent.sleeping()
    reporter_intent = a_optimal_power_intent(
        reporter, _pre(4, reporter_state), contract,
        previous_requested_intent=previous,
    )
    relay_intent = a_optimal_power_intent(
        relay, _pre(5, relay_state), contract,
        previous_requested_intent=previous,
    )
    idle_intent = a_optimal_power_intent(
        idle, _pre(6, idle_state), contract,
        previous_requested_intent=previous,
    )
    assert reporter_intent.sense and reporter_intent.compute_tier == "tiny"
    assert relay_intent.relay_ready and not relay_intent.sense
    assert idle_intent == PowerIntent.sleeping()


def test_candidate_fast_action_sends_only_paid_reporter_sample() -> None:
    contract = load_a_optimal_contract(CONFIG)
    runtime = SimpleNamespace(tree=SimpleNamespace(depths=(0,) + (1,) * 19))
    reporter = DirectNodeRole(4, 0, False, True, False)
    idle = DirectNodeRole(6, 0, False, False, False)
    state = a_optimal_resource_state(reporter, contract)
    intent = PowerIntent(False, True, "tiny", True, 95_000, False, 3)
    decision = a_optimal_fast_decision(
        reporter, _post(4, state, intent, -17), runtime, contract
    )
    assert decision.payload == bytes((239,))
    assert decision.destination == 0 and decision.packet_class == "task"
    assert not a_optimal_fast_decision(
        idle,
        _post(6, a_optimal_resource_state(idle, contract), PowerIntent.sleeping(), None),
        runtime,
        contract,
    ).transmit


def test_pending_candidate_execution_stops_before_world_or_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = _pending_contract()

    def forbidden(*_args, **_kwargs):
        pytest.fail("pending A-optimal execution reached world/task construction")

    monkeypatch.setattr(execution_module, "build_public_kernel_world", forbidden)
    with pytest.raises(RuntimeError, match="requires go/true"):
        execute_a_optimal_trace(contract, contract.screen_cases[0])


def _availability(age: int = 1) -> SpatialPredictionAvailability:
    return SpatialPredictionAvailability(64, 64, 0, (), (age,) * 64, age, 0.0)


def _row(
    arm: str,
    mse: float,
    *,
    work: int = 50,
    schedule: bool = False,
    trace: str = SHA,
) -> AOptimalArmResult:
    requested = RequestedWork(work, work, work, work, work, work)
    realized = RealizedWork(work, work, work, work, work)
    transport = TransportWork(work, work, work, work, work, work)
    schedule_work = AOptimalScheduleWork(1, 1, 32, 160) if schedule else None
    return AOptimalArmResult(
        case_id="screen_0",
        arm=arm,
        trace_arm=(
            SAME_TRACE_ARM if schedule else "periodic_round_robin_same_cut"
        ),
        static_reporters=None,
        contract_config_sha256=SHA,
        environment_sha256=SHA,
        episode_spec_sha256=SHA,
        action_trace_sha256=trace,
        trace_binding_sha256=trace,
        tree_sha256=SHA,
        decoder_sha256=SHA,
        schedule_sha256=SHA if schedule else None,
        schedule_work=schedule_work,
        prediction_availability=_availability(),
        task=TaskLoss(mse * 1280, 1280, mse),
        requested=requested,
        realized=realized,
        transport=transport,
        latency=LatencyResult(1, 0, (1,), 1, 0.0),
        primitive=KernelPrimitiveWork(0, 0, 100, 100, _padding_checksum(100)),
        physical_feasible=True,
    )


def test_gate_helpers_lock_same_trace_all_work_and_pareto_axes() -> None:
    same = _row(SAME_TRACE_ARM, 1.0, schedule=True)
    candidate = _row(CANDIDATE_ARM, 0.7, schedule=True)
    assert _same_trace(candidate, same)
    changed = replace(
        candidate,
        transport=replace(candidate.transport, tx_frame_bytes=51),
    )
    assert not _same_trace(changed, same)
    passed, failures = _work_guard(_metric_map(candidate), _metric_map(same))
    assert passed and not failures
    worse = _row("periodic_round_robin_kernel_same_cut", 0.8, work=60)
    better = _row("periodic_round_robin_kernel_same_cut", 0.6, work=40)
    assert not _dominates(_metric_map(worse), _metric_map(candidate))
    assert _dominates(_metric_map(better), _metric_map(candidate))


def test_static_trace_can_issue_one_exact_kernel_bundle() -> None:
    requested = RequestedWork(1, 1, 1, 1, 1, 1)
    realized = RealizedWork(1, 1, 1, 1, 1)
    transport = TransportWork(1, 1, 1, 1, 1, 1)
    common = {
        "case_id": "fit_0",
        "case_roster": "fit",
        "contract_config_sha256": SHA,
        "environment_sha256": SHA,
        "episode_spec_sha256": SHA,
        "action_trace_sha256": SHA,
        "trace_binding_sha256": SHA,
        "tree_sha256": SHA,
        "decoder_sha256": SHA,
        "prediction_availability": _availability(),
        "task": TaskLoss(1280.0, 1280, 1.0),
        "requested": requested,
        "realized": realized,
        "transport": transport,
        "latency": LatencyResult(1, 0, (1,), 1, 0.0),
        "primitive": KernelPrimitiveWork(0, 0, 100, 100, _padding_checksum(100)),
        "physical_feasible": True,
    }
    control = KernelArmResult(
        arm=STATIC_ARM,
        candidate_name=None,
        static_reporters=(1, 2, 3, 4),
        **common,
    )
    kernel = KernelArmResult(
        arm=KERNEL_ARM,
        candidate_name="gaussian_sigma12m_q12",
        static_reporters=None,
        **common,
    )
    bundle = KernelTraceBundle("fit_0", control, (kernel,), STATIC_ARM)
    assert bundle.trace_arm == STATIC_ARM
    assert bundle.control.static_reporters == (1, 2, 3, 4)


def test_gate_type_requires_five_cases_and_aggregate_work() -> None:
    cases = tuple(
        AOptimalCaseGate(
            f"screen_{index}",
            "periodic_round_robin_kernel_same_cut",
            1.0,
            1.0,
            0.75 if index < 5 else 0.9,
            0.25 if index < 5 else (1.0 - 0.9),
            0.25 if index < 5 else (1.0 - 0.9),
            WorkGuard(True, ()),
            True,
            index < 5,
        )
        for index in range(6)
    )
    gate = AOptimalGate(
        "PASS_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM",
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        cases,
        5,
        0.775,
        1.0,
        1.0,
        0.22499999999999998,
        0.22499999999999998,
        WorkGuard(True, ()),
        True,
    )
    assert gate.decision.startswith("PASS")
    with pytest.raises(ValueError, match="decision differs"):
        replace(gate, aggregate_work_guard=WorkGuard(False, ("transport.tx_frame_bytes",)))


def test_pending_gate_rejects_before_capability_validation() -> None:
    contract = _pending_contract()
    with pytest.raises(RuntimeError, match="requires go/true"):
        evaluate_a_optimal_gate(
            contract,
            (),
            (),
            selected_static_sample_hold_reporters=(1, 2, 3, 4),
            selected_static_kernel_reporters=(5, 6, 7, 8),
        )
