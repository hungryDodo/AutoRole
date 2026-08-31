from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_headroom_contract import (
    load_signed_headroom_contract,
)
from autorole.experiment.persistent_signed_headroom_episode import (
    build_signed_episode,
)
from autorole.experiment.persistent_signed_headroom_execution import (
    ADMISSION_EXECUTION_ARMS,
    SinkPredictionAccumulator,
    default_actor_transition,
    execute_engineering_smoke,
    execute_paid_episode,
)
from autorole.experiment.persistent_signed_legal_control import (
    LegalAttemptRegulator,
)
from autorole.experiment.persistent_signed_headroom_evaluation import ArmCaseResult
from autorole.experiment.persistent_signed_headroom_policy import (
    NodeActionLimits,
    NodePolicyInput,
    NodeRecurrentState,
    NodeRouteSlice,
    PaidMessage,
    fast_decision_for,
    power_intent_for,
    project_node_policy_input,
    recovery_default_role,
)
from autorole.sim.episode_types import CausalMessage, FastDecision, PowerIntent


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "configs/experiments/persistent_signed_paid_h3_headroom_train_v1.json"
)
POISON_SEEN: list[tuple[int, str, frozenset[str]]] = []


def test_admission_execution_reuses_direct_control_for_persistence_ablation() -> None:
    assert ADMISSION_EXECUTION_ARMS.count("matched_direct") == 1
    assert "paid_h3_no_persistence" not in ADMISSION_EXECUTION_ARMS
    assert "paid_h3_no_messages" not in ADMISSION_EXECUTION_ARMS


def _poison_actor_callback(
    state: NodeRecurrentState, observation: NodePolicyInput
) -> NodeRecurrentState:
    fields = frozenset(vars(observation))
    forbidden = {
        "episode", "task_tape", "fault_tape", "resource_tape", "case_id",
        "seed", "seeds", "evaluator", "environment_manifest", "all_nodes",
    }
    assert not fields & forbidden
    POISON_SEEN.append((observation.node_id, observation.phase, fields))
    return default_actor_transition(state, observation)


def _mini_contract(*, drop_probability: float = 0.0, max_retries: int = 0):
    base = load_signed_headroom_contract(CONFIG)
    protocol = replace(
        base.protocol,
        node_count=4,
        steps=24,
        reporter_quota=1,
        probe_stride=1,
        listen_window_us=20_000,
        persistent_enter_delta_q7=2,
        persistent_exit_delta_q7=1,
        minimum_reporter_lease_epochs=1,
        legal_current_delta_q7=31,
        legal_refresh_age_steps=12,
        legal_minimum_attempt_gap_steps=6,
        legal_attempt_cap=6,
        static_candidate_reporters=((1,), (2,), (3,)),
    )
    document = base.document
    document["protocol"].update({
        name: getattr(protocol, name)
        for name in protocol.__dataclass_fields__
        if name != "static_candidate_reporters"
    })
    document["protocol"]["static_candidate_reporters"] = [
        list(row) for row in protocol.static_candidate_reporters
    ]
    document["physical"].update({
        "sensing_neighbors": 3,
        "radio_graph_kind": "geometric_radius",
        "radio_max_range_m": 200.0,
        "radio_link_retention_probability": 1.0,
        "fault_sensor_probability": 0.0,
        "fault_node_probability": 0.0,
        "fault_minimum_duration": 2,
        "fault_maximum_duration": 3,
        "fault_recovery_tail_steps": 4,
        "link_fault_probability": 0.0,
        "link_minimum_duration": 2,
        "link_maximum_duration": 3,
        "link_recovery_tail_steps": 4,
        "resource_scarcity_probability": 0.0,
        "resource_minimum_scarce_epochs": 1,
        "resource_maximum_scarce_epochs": 1,
        "resource_recovery_tail_epochs": 1,
        "resource_normal_harvest_units": 2,
        "resource_scarce_harvest_units": 1,
        "resource_initial_battery_units": 10_000,
        "resource_battery_capacity_units": 10_000,
    })
    document["transport"].update({
        "good_drop_probability": drop_probability,
        "bad_drop_probability": drop_probability,
        "good_to_bad_probability": 0.0,
        "bad_to_good_probability": 1.0,
        "max_retries": max_retries,
    })
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return replace(
        base,
        execution=replace(
            base.execution,
            review_status="go",
            scientific_run_authorized=True,
        ),
        protocol=protocol,
        canonical_json=canonical,
        config_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
    )


def _policy_input(
    node: int,
    step: int,
    phase: str,
    *,
    sample: int | None = None,
    messages: tuple[PaidMessage, ...] = (),
    local_reset: bool = False,
) -> NodePolicyInput:
    return NodePolicyInput(
        node_id=node,
        step=step,
        phase=phase,
        battery_units=100,
        previous_sample_q7=None,
        previous_sample_age=None,
        current_sample_q7=sample,
        local_reset=local_reset,
        limits=NodeActionLimits(
            True, True, True, True, True, True, 100_000, 1, 3
        ),
        messages=messages,
        hop_feedback=(),
    )


def test_prediction_registry_enforces_the_exact_atomic_cut() -> None:
    contract = _mini_contract()
    runtime, evaluator = build_signed_episode(contract, contract.fit_cases[0])
    pre = runtime.begin_step()
    assert len(pre) == 4
    with pytest.raises(TypeError, match="one node"):
        project_node_policy_input(pre)  # type: ignore[arg-type]
    runtime.commit_power_intents(tuple(PowerIntent.sleeping() for _ in range(4)))
    silent = tuple(FastDecision.silent() for _ in range(4))
    with pytest.raises(RuntimeError, match="freeze"):
        runtime.commit_fast_decisions(silent)
    with pytest.raises(RuntimeError, match="cannot issue"):
        runtime.freeze_prediction((0, 0, 0, 0))
    row = runtime.freeze_unavailable_prediction()
    assert row.consumer_available is False
    assert row.issued is False and row.issued_cut is None
    assert row.application_age_steps == 1
    assert row.values_q7 == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="unique current"):
        runtime.freeze_unavailable_prediction()
    runtime.commit_fast_decisions(silent)
    with pytest.raises(RuntimeError, match="post-sense"):
        runtime.freeze_unavailable_prediction()
    with pytest.raises(RuntimeError, match="episode completion"):
        evaluator.release_for_engineering_smoke()


def test_sink_decoder_never_backfills_a_prior_target() -> None:
    first = SinkPredictionAccumulator(3, 0)
    first.accept_pre(_policy_input(0, 0, "pre_sense"))
    first.accept_post(_policy_input(0, 0, "post_sense", sample=7))
    row0 = first.frozen_values()
    message = PaidMessage(0, 1, 1, "task", 1, 0, bytes((246,)))
    first.accept_pre(_policy_input(0, 1, "pre_sense", messages=(message,)))
    first.accept_post(_policy_input(0, 1, "post_sense", sample=8))
    row1 = first.frozen_values()
    assert row0 == (7, 0, 0)
    assert row1 == (8, -10, 0)

    changed = SinkPredictionAccumulator(3, 0)
    changed.accept_pre(_policy_input(0, 0, "pre_sense"))
    changed.accept_post(_policy_input(0, 0, "post_sense", sample=7))
    changed_row0 = changed.frozen_values()
    changed_message = replace(message, payload=bytes((11,)))
    changed.accept_pre(_policy_input(0, 1, "pre_sense", messages=(changed_message,)))
    assert changed_row0 == row0
    assert changed.frozen_values()[1] == 11


def test_sink_recovery_reset_clears_all_historical_remote_cache() -> None:
    cache = SinkPredictionAccumulator(3, 0)
    message = PaidMessage(0, 1, 1, "task", 1, 0, bytes((29,)))
    cache.accept_pre(_policy_input(0, 1, "pre_sense", messages=(message,)))
    cache.accept_post(_policy_input(0, 1, "post_sense", sample=-7))
    assert cache.frozen_values() == (-7, 29, 0)

    # No decoder method is invoked during an unavailable interval, so even a
    # changed would-be mailbox cannot alter the externally held row.
    held = cache.frozen_values()
    changed_mailbox = replace(message, packet_step=1, available_step=2, payload=b"\x63")
    assert changed_mailbox.payload != message.payload
    assert cache.frozen_values() == held

    # Reset is processed independently of issue; this recovery step is held
    # unavailable and therefore ingests neither its mailbox nor its sample.
    cache.reset()
    assert cache.frozen_values() == (0, 0, 0)
    unavailable_mailbox = replace(
        message, packet_step=2, available_step=3, payload=b"\x51"
    )
    assert unavailable_mailbox.payload != message.payload
    assert cache.frozen_values() == (0, 0, 0)

    # A later available issue starts from the cleared cache even though the
    # one-shot local_reset flag has passed.
    cache.accept_pre(_policy_input(0, 4, "pre_sense"))
    cache.accept_post(_policy_input(0, 4, "post_sense", sample=4))
    assert cache.frozen_values() == (4, 0, 0)


def test_node_state_is_local_order_independent_and_reset_isolated() -> None:
    states = [NodeRecurrentState.initial(node) for node in range(3)]
    inputs = [
        _policy_input(node, 0, "post_sense", sample=10 + node)
        for node in range(3)
    ]
    forward = states.copy()
    reverse = states.copy()
    for node in range(3):
        forward[node] = default_actor_transition(forward[node], inputs[node])
    for node in reversed(range(3)):
        reverse[node] = default_actor_transition(reverse[node], inputs[node])
    assert forward == reverse

    changed_j = default_actor_transition(
        states[1], _policy_input(1, 0, "post_sense", sample=-90)
    )
    assert changed_j != forward[1]
    assert forward[0] == reverse[0]
    untouched_j = forward[1]
    reset_i = default_actor_transition(
        forward[0], _policy_input(0, 1, "pre_sense", local_reset=True)
    )
    assert reset_i.last_sample_q7 is None
    assert untouched_j.last_sample_q7 == 11
    assert reset_i.node_id == 0 and untouched_j.node_id == 1


def test_recovery_clears_poison_state_and_immediately_uses_default_role() -> None:
    contract = _mini_contract()
    poisoned = NodeRecurrentState(
        node_id=1,
        held_reporter=True,
        role_epoch=3,
        reporter_lease_epochs=4,
        last_sample_q7=-31,
        last_sample_step=4,
        latest_delta_q7=71,
        ewma_delta_q7=52,
        task_ack_successes=2,
        task_ack_failures=9,
        consecutive_ack_failures=5,
        paid_message_arrivals=7,
        local_reset_count=2,
    )
    other = NodeRecurrentState(node_id=2, held_reporter=True, role_epoch=3)
    recovered = default_actor_transition(
        poisoned, _policy_input(1, 5, "pre_sense", local_reset=True)
    )
    assert replace(recovered, local_reset_count=0) == NodeRecurrentState.initial(1)
    assert recovered.local_reset_count == 3
    assert other == NodeRecurrentState(node_id=2, held_reporter=True, role_epoch=3)

    route = NodeRouteSlice(1, 0, (1, 0), False)
    role = recovery_default_role(
        node=1,
        epoch=0,
        arm="paid_h3_persistent",
        protocol=contract.protocol,
        route=route,
    )
    assert role.scout and not role.reporter and not role.relay
    pre = _policy_input(1, 5, "pre_sense", local_reset=True)
    assert power_intent_for(
        role,
        pre,
        contract.protocol,
        previous_requested_intent=PowerIntent.sleeping(),
        cost_model=contract.resource_cost,
    ) == PowerIntent.sleeping()
    post = _policy_input(1, 5, "post_sense")
    assert fast_decision_for(
        role,
        post,
        contract.protocol,
        route,
        arm="paid_h3_persistent",
        state=recovered,
        legal_status=None,
    ) == FastDecision.silent()

    legal_role = recovery_default_role(
        node=1,
        epoch=0,
        arm="legal_local_delta_age",
        protocol=contract.protocol,
        route=route,
    )
    assert legal_role.reporter and not legal_role.scout
    legal_pre = _policy_input(1, 5, "pre_sense", local_reset=True)
    legal_intent = power_intent_for(
        legal_role,
        legal_pre,
        contract.protocol,
        previous_requested_intent=PowerIntent.sleeping(),
        cost_model=contract.resource_cost,
    )
    assert legal_intent.sense
    assert legal_intent.compute_tier == "tiny"
    assert legal_intent.radio_on
    assert legal_intent.listen_us == contract.protocol.listen_window_us


def test_historical_legal_current_sample_is_post_cut_local_and_not_same_step() -> None:
    contract = _mini_contract()
    route = NodeRouteSlice(1, 0, (1, 0), False)
    role = recovery_default_role(
        node=1,
        epoch=0,
        arm="legal_local_delta_age",
        protocol=contract.protocol,
        route=route,
    )
    state = NodeRecurrentState.initial(1)
    regulator = LegalAttemptRegulator(contract.protocol.node_count)

    with pytest.raises(ValueError, match="pre-sense"):
        _policy_input(1, 0, "pre_sense", sample=41)
    own_post = _policy_input(1, 0, "post_sense", sample=41)
    decision = fast_decision_for(
        role,
        own_post,
        contract.protocol,
        route,
        arm="legal_local_delta_age",
        state=state,
        legal_status=regulator.status(1),
    )
    assert decision.transmit and decision.payload == b")"
    with pytest.raises(ValueError, match="cross node identities"):
        fast_decision_for(
            role,
            own_post,
            contract.protocol,
            route,
            arm="legal_local_delta_age",
            state=NodeRecurrentState.initial(2),
            legal_status=regulator.status(1),
        )

    with pytest.raises(ValueError, match="cannot be visible"):
        CausalMessage(
            packet_step=0,
            semantic_slot=1,
            packet_class="task",
            sender=1,
            receiver=0,
            available_step=0,
            age_steps=0,
            payload=decision.payload,
        )
    cache = SinkPredictionAccumulator(3, 0)
    same_step = PaidMessage(0, 0, 1, "task", 1, 0, decision.payload)
    with pytest.raises(ValueError, match="decoder contract"):
        cache.accept_pre(_policy_input(0, 0, "pre_sense", messages=(same_step,)))


def test_historical_legal_control_pays_current_sensing_compute_and_radio() -> None:
    contract = _mini_contract()
    runtime, evaluator = build_signed_episode(contract, contract.fit_cases[0])
    result = execute_engineering_smoke(
        contract, runtime, evaluator, arm="legal_local_delta_age"
    ).result
    assert result.requested.sensing_ops == 24 * 4
    assert result.requested.compute_units == 24 * 4
    assert result.requested.radio_listen_us == 24 * 4 * 20_000
    assert 0 < result.requested.origin_payload_bytes <= 3 * 6
    assert result.requested.planned_frame_byte_hops > 0
    assert result.transport.tx_frame_bytes > 0


def test_paid_executor_rejects_global_reader_and_node_order_is_invariant() -> None:
    authorized = _mini_contract()
    POISON_SEEN.clear()
    pending = replace(
        authorized,
        execution=replace(
            authorized.execution,
            review_status="pending_independent_review",
            scientific_run_authorized=False,
        ),
    )
    runtime, evaluator = build_signed_episode(pending, pending.fit_cases[0])
    with pytest.raises(RuntimeError, match="review_status=go"):
        execute_paid_episode(
            pending, runtime, evaluator, arm="periodic_round_robin"
        )
    runtime, evaluator = build_signed_episode(authorized, authorized.fit_cases[0])
    with pytest.raises(ValueError, match="fixes actor_transition"):
        execute_paid_episode(
            authorized,
            runtime,
            evaluator,
            arm="periodic_round_robin",
            actor_transition=_poison_actor_callback,
        )
    assert POISON_SEEN == []

    runtime_a, evaluator_a = build_signed_episode(authorized, authorized.fit_cases[1])
    runtime_b, evaluator_b = build_signed_episode(authorized, authorized.fit_cases[1])
    canonical = execute_engineering_smoke(
        authorized, runtime_a, evaluator_a, arm="periodic_round_robin"
    ).result
    reversed_order = execute_engineering_smoke(
        authorized,
        runtime_b,
        evaluator_b,
        arm="periodic_round_robin",
        node_order=(3, 2, 1, 0),
    ).result
    assert canonical == reversed_order
    assert canonical.admission_eligible is False
    assert canonical.scientific_evidence is False
    assert not isinstance(canonical, ArmCaseResult)
    assert canonical.task.denominator == 24 * 4
    assert canonical.prediction_availability.target_steps == 24
    assert canonical.prediction_availability.failed_target_steps == 0
    assert canonical.latency.requested_task_routes > 0
    assert canonical.requested.planned_frame_byte_hops > 0
    json.dumps(canonical.to_dict(), sort_keys=True, allow_nan=False)


def test_executor_rejects_cross_contract_runtime_before_rollout() -> None:
    source = _mini_contract(drop_probability=0.0)
    changed = _mini_contract(drop_probability=0.4)
    assert source.config_sha256 != changed.config_sha256
    runtime, evaluator = build_signed_episode(source, source.fit_cases[0])
    with pytest.raises(ValueError, match="different frozen contract"):
        execute_engineering_smoke(
            changed, runtime, evaluator, arm="periodic_round_robin"
        )
    assert runtime.phase == "ready" and runtime.step == 0


def test_actor_closure_is_rejected_before_rollout() -> None:
    contract = _mini_contract()
    authorized = replace(
        contract,
        execution=replace(
            contract.execution,
            review_status="go",
            scientific_run_authorized=True,
        ),
    )
    runtime, evaluator = build_signed_episode(authorized, authorized.fit_cases[0])
    forbidden_bundle = (runtime, evaluator)

    def closure(state: NodeRecurrentState, observation: NodePolicyInput):
        assert forbidden_bundle
        return default_actor_transition(state, observation)

    with pytest.raises(ValueError, match="fixes actor_transition"):
        execute_paid_episode(
            authorized,
            runtime,
            evaluator,
            arm="matched_direct",
            actor_transition=closure,
        )


def test_failed_routes_use_frozen_deadline_censor() -> None:
    contract = _mini_contract(drop_probability=1.0)
    runtime, evaluator = build_signed_episode(contract, contract.fit_cases[0])
    result = execute_engineering_smoke(
        contract, runtime, evaluator, arm="periodic_round_robin"
    ).result
    assert result.censor_deadline_us == contract.protocol.step_duration_us
    assert result.latency.failure_rate == 1.0
    assert set(result.latency.censored_delay_us) == {
        contract.protocol.step_duration_us + 1
    }
    assert result.latency.p99_censored_us == contract.protocol.step_duration_us + 1


def test_no_messages_masks_sink_payload_but_preserves_physical_schedule() -> None:
    contract = _mini_contract(drop_probability=0.25, max_retries=2)
    target_runtime, target_evaluator = build_signed_episode(
        contract, contract.fit_cases[0]
    )
    output = execute_engineering_smoke(
        contract,
        target_runtime,
        target_evaluator,
        arm="paid_h3_persistent",
    )
    target = output.result
    ablated = output.message_ablation
    assert ablated is not None
    assert ablated.arm == "paid_h3_no_messages"
    assert target.environment_sha256 == ablated.environment_sha256
    assert target.action_trace_sha256 == ablated.action_trace_sha256
    assert target.requested == ablated.requested
    assert target.realized == ablated.realized
    assert target.transport == ablated.transport
    assert target.latency == ablated.latency
    assert target.prediction_availability == ablated.prediction_availability
    assert target.transport.retry_attempts > 0
    assert target.task.mse != ablated.task.mse

    runtime, evaluator = build_signed_episode(contract, contract.fit_cases[0])
    with pytest.raises(ValueError, match="must replay"):
        execute_engineering_smoke(
            contract, runtime, evaluator, arm="paid_h3_no_messages"
        )


def test_fixed_admission_cases_exercise_sink_outage_hold_and_recovery() -> None:
    contract = load_signed_headroom_contract(CONFIG)
    failures = {}
    for case in contract.admission_cases:
        runtime, evaluator = build_signed_episode(contract, case)
        result = execute_engineering_smoke(
            contract, runtime, evaluator, arm="periodic_round_robin"
        ).result
        availability = result.prediction_availability
        failures[case.case_id] = availability.failed_target_steps
        assert availability.target_steps == contract.protocol.steps
        assert availability.issued_steps + availability.failed_target_steps == 64
        assert len(availability.application_age_steps) == 64
        assert result.task.denominator == 64 * contract.protocol.node_count
        for step in availability.unavailable_target_steps:
            assert availability.application_age_steps[step] >= 1
    assert failures == {
        "train_0": 0,
        "train_1": 11,
        "train_2": 0,
        "train_3": 5,
        "train_4": 0,
        "train_5": 0,
    }
