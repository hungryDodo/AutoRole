from dataclasses import FrozenInstanceError, replace

import pytest

from autorole.sim.episode_types import (
    CausalHopFeedback,
    CausalMessage,
    FastDecision,
    FaultState,
    LocalCausalObservation,
    PowerIntent,
    ResourceState,
)
from autorole.sim.resource_accounting import (
    LogicalApplicationWork,
    LogicalRelayWork,
    WorkVector,
)
from autorole.sim.resource_control import ResourceController


def _state(**overrides) -> ResourceState:
    values = {
        "sensing_budget": 8,
        "compute_budget_units": 64,
        "listen_budget_us": 16_000,
        "tx_budget_bytes": 64,
        "relay_budget_logical_byte_hops": 32,
        "max_payload_bytes": 8,
        "max_hops": 3,
    }
    values.update(overrides)
    return ResourceState(**values)


def _packet(
    payload: bytes = b"data",
    *,
    destination: int = 7,
    semantic_slot: int = 0,
    packet_class: str = "task",
    hop_limit: int = 2,
) -> FastDecision:
    return FastDecision(
        payload=payload,
        destination=destination,
        semantic_slot=semantic_slot,
        packet_class=packet_class,
        hop_limit=hop_limit,
    )


def _settle(
    controller: ResourceController,
    decision: FastDecision | None = None,
    *,
    planned_relay: int = 0,
    realized_origin: int | None = None,
    realized_relay: int = 0,
):
    selected = FastDecision.silent() if decision is None else decision
    reservation = controller.prepare_fast_decision(
        selected, LogicalRelayWork(planned_relay)
    )
    origin = selected.payload_bytes if realized_origin is None else realized_origin
    return controller.settle_step(
        reservation,
        LogicalApplicationWork(controller.node_id, origin, realized_relay),
    )


def _sleep_step(controller: ResourceController, step: int):
    controller.begin_step(step)
    controller.apply_power_intent(PowerIntent.sleeping())
    return _settle(controller)


def _feedback(*, available_step: int = 1, age_steps: int = 0, node: int = 0):
    return CausalHopFeedback(
        packet_step=available_step - 1,
        semantic_slot=3,
        packet_class="task",
        src=1,
        dst=7,
        node=node,
        next_hop=4,
        path_hop=1,
        acknowledged=True,
        available_step=available_step,
        age_steps=age_steps,
    )


def test_pre_post_reserve_and_settle_are_distinct_timing_boundaries() -> None:
    controller = ResourceController(2, _state())
    feedback = ()

    with pytest.raises(RuntimeError, match="post_sense"):
        controller.prepare_fast_decision(
            FastDecision.silent(), LogicalRelayWork()
        )
    pre = controller.begin_step(0, hop_feedback=feedback)
    assert pre.observation.phase == "pre_sense"
    assert pre.observation.local_reset is True
    assert pre.observation.current_sample_q7 is None
    assert pre.observation.hop_feedback == feedback
    with pytest.raises(RuntimeError, match="unfinished"):
        controller.begin_step(0)

    intent = PowerIntent(
        sleep=False,
        sense=True,
        compute_tier="tiny",
        radio_on=True,
        hop_limit=2,
    )
    post = controller.apply_power_intent(intent, current_sample_q7=37)
    assert post.observation.phase == "post_sense"
    assert post.observation.local_reset is True
    assert post.observation.current_sample_q7 == 37
    assert post.observation.hop_feedback == feedback
    decision = _packet(b"\x01\x02", semantic_slot=11, packet_class="control")
    before_reservation = controller.snapshot
    reservation = controller.prepare_fast_decision(decision, LogicalRelayWork())
    assert controller.snapshot == before_reservation
    assert reservation.decision.payload == b"\x01\x02"
    assert reservation.decision.payload_bytes == 2
    with pytest.raises(FrozenInstanceError):
        reservation.step = 1
    with pytest.raises(RuntimeError, match="pre_sense"):
        controller.apply_power_intent(intent)

    result = controller.settle_step(
        reservation, LogicalApplicationWork(controller.node_id, 2, 0)
    )
    assert result.pre_sense.current_sample_q7 is None
    assert result.post_sense.current_sample_q7 == 37
    assert result.decision == decision


def test_action_types_and_cross_phase_combinations_fail_closed() -> None:
    with pytest.raises(ValueError, match="sleep intent"):
        PowerIntent(sleep=True, sense=True)
    with pytest.raises(ValueError, match="silent decision"):
        FastDecision(destination=1)
    with pytest.raises(ValueError, match="immutable bytes"):
        FastDecision(
            payload=bytearray(b"x"),
            destination=1,
            semantic_slot=0,
            packet_class="task",
            hop_limit=1,
        )
    with pytest.raises(ValueError, match="packet_class"):
        _packet(packet_class="delivery")
    with pytest.raises(ValueError, match="current sampling state"):
        LocalCausalObservation(
            node_id=0,
            step=0,
            phase="pre_sense",
            resource_state=_state(),
            battery_units=10,
            previous_sample_q7=None,
            previous_sample_age=None,
            sample_requested=True,
        )

    controller = ResourceController(0, _state())
    controller.begin_step(0)
    controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True, compute_tier="tiny"),
        current_sample_q7=9,
    )
    with pytest.raises(ValueError, match="not enabled"):
        controller.prepare_fast_decision(_packet(), LogicalRelayWork())


def test_hop_feedback_is_immutable_keyed_and_strictly_causal() -> None:
    controller = ResourceController(0, _state())
    future = _feedback(available_step=2, age_steps=0)
    with pytest.raises(ValueError, match="exact causal age"):
        controller.begin_step(0, hop_feedback=(future,))
    _sleep_step(controller, 0)
    duplicate = _feedback()
    with pytest.raises(ValueError, match="duplicate"):
        controller.begin_step(1, hop_feedback=(duplicate, duplicate))

    pre = controller.begin_step(1, hop_feedback=(duplicate,))
    observation = pre.observation
    assert observation.hop_feedback == (duplicate,)
    assert not hasattr(observation, "previous_ack")
    assert not hasattr(observation, "receiver_delivered")
    with pytest.raises(FrozenInstanceError):
        duplicate.acknowledged = False
    controller.apply_power_intent(PowerIntent.sleeping())
    _settle(controller)


def test_sleep_hides_supplied_current_sample_and_holds_history_empty() -> None:
    controller = ResourceController(1, _state())
    controller.begin_step(0)
    post = controller.apply_power_intent(
        PowerIntent.sleeping(), current_sample_q7=91
    )
    assert post.observation.current_sample_q7 is None
    result = _settle(controller)
    assert result.accounting.requested.sleep_steps == 1
    assert result.accounting.realized.sleep_steps == 1

    following = controller.begin_step(1)
    assert following.observation.previous_sample_q7 is None
    assert following.observation.previous_sample_age is None


def test_slow_resource_state_is_immutable_and_held_to_cadence() -> None:
    initial = _state()
    controller = ResourceController(0, initial, cadence_steps=2)
    with pytest.raises(FrozenInstanceError):
        initial.max_hops = 1

    _sleep_step(controller, 0)
    with pytest.raises(ValueError, match="cadence boundary"):
        controller.set_resource_state(_state(sensing_budget=2), effective_step=1)
    _sleep_step(controller, 1)
    updated = _state(sensing_budget=2)
    controller.set_resource_state(updated, effective_step=2)
    assert controller.snapshot.resource_state == updated
    assert controller.snapshot.remaining.sensing == 2


def test_node_outage_rejects_inbound_and_does_not_advance_local_history() -> None:
    controller = ResourceController(4, _state(), battery_units=1_000)
    controller.begin_step(0)
    controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True), current_sample_q7=23
    )
    _settle(controller)
    battery_before_outage = controller.snapshot.battery_units

    with pytest.raises(ValueError, match="cannot accept"):
        controller.begin_step(
            1,
            fault_state=FaultState.node_outage(),
            hop_feedback=(_feedback(available_step=1, age_steps=0, node=4),),
        )
    with pytest.raises(ValueError, match="cannot accept"):
        controller.begin_step(
            1,
            fault_state=FaultState.node_outage(),
            messages=(CausalMessage(0, 1, "task", 1, 4, 1, 0, b"\x02"),),
        )

    controller.begin_step(1, fault_state=FaultState.node_outage())
    intent = PowerIntent(
        sleep=False,
        sense=True,
        compute_tier="rich",
        radio_on=True,
        listen_us=1_000,
        relay_ready=True,
        hop_limit=2,
    )
    post = controller.apply_power_intent(intent, current_sample_q7=63)
    assert post.observation.current_sample_q7 is None
    result = _settle(
        controller,
        _packet(),
        planned_relay=4,
        realized_origin=0,
        realized_relay=0,
    )
    assert result.accounting.requested.origin_payload_bytes == 4
    assert result.accounting.requested.relay_logical_payload_byte_hops == 4
    assert result.accounting.realized == WorkVector.zero()
    assert result.battery_after == battery_before_outage
    assert controller.snapshot.previous_sample_q7 == 23
    assert controller.snapshot.previous_sample_step == 0

    recovered = controller.begin_step(2, fault_state=FaultState())
    assert recovered.observation.local_reset is True
    assert recovered.observation.previous_sample_q7 is None
    assert recovered.observation.previous_sample_age is None
    controller.apply_power_intent(PowerIntent.sleeping())
    _settle(controller)


def test_sensor_fault_hides_value_without_erasing_executed_sensing_work() -> None:
    controller = ResourceController(3, _state())
    controller.begin_step(0, fault_state=FaultState(sensor_available=False))
    post = controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True), current_sample_q7=42
    )
    result = _settle(controller)

    assert post.observation.current_sample_q7 is None
    assert result.accounting.requested.sensing_ops == 1
    assert result.accounting.realized.sensing_ops == 1


def test_epoch_credits_transition_and_mask_exhausted_actions() -> None:
    controller = ResourceController(
        0, _state(sensing_budget=1, compute_budget_units=1), cadence_steps=2
    )
    controller.begin_step(0)
    controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True, compute_tier="tiny"),
        current_sample_q7=1,
    )
    _settle(controller)

    pre = controller.begin_step(1)
    assert pre.action_mask.can_sense is False
    assert pre.action_mask.compute_tiers == ("none",)
    with pytest.raises(ValueError, match="sensing is masked"):
        controller.apply_power_intent(
            PowerIntent(sleep=False, sense=True), current_sample_q7=2
        )


def test_origin_and_relay_over_budget_fail_before_transport_callback() -> None:
    controller = ResourceController(
        0,
        _state(
            tx_budget_bytes=8,
            relay_budget_logical_byte_hops=4,
            max_payload_bytes=8,
        ),
    )
    controller.begin_step(0)
    controller.apply_power_intent(PowerIntent(
        sleep=False,
        radio_on=True,
        listen_us=1_000,
        relay_ready=True,
        hop_limit=2,
    ))
    transport_calls: list[bytes | None] = []

    def reserve_then_transport(decision, planned):
        reservation = controller.prepare_fast_decision(decision, planned)
        transport_calls.append(decision.payload)
        return reservation

    with pytest.raises(ValueError, match="payload exceeds"):
        reserve_then_transport(_packet(b"123456789"), LogicalRelayWork())
    with pytest.raises(ValueError, match="relay payload exceeds"):
        reserve_then_transport(FastDecision.silent(), LogicalRelayWork(5))
    assert transport_calls == []

    reservation = reserve_then_transport(_packet(), LogicalRelayWork(4))
    assert transport_calls == [b"data"]
    controller.settle_step(
        reservation, LogicalApplicationWork(controller.node_id, 4, 4)
    )


def test_settle_requires_exact_reservation_and_preserves_lock_on_error() -> None:
    controller = ResourceController(0, _state())
    controller.begin_step(0)
    controller.apply_power_intent(PowerIntent(
        sleep=False,
        radio_on=True,
        listen_us=1_000,
        relay_ready=True,
        hop_limit=2,
    ))
    before = controller.snapshot
    reservation = controller.prepare_fast_decision(_packet(), LogicalRelayWork(2))
    assert controller.snapshot == before

    with pytest.raises(ValueError, match="does not match"):
        controller.settle_step(
            replace(reservation), LogicalApplicationWork(controller.node_id, 4, 2)
        )
    with pytest.raises(ValueError, match="exceeds"):
        controller.settle_step(
            reservation, LogicalApplicationWork(controller.node_id, 4, 3)
        )
    with pytest.raises(ValueError, match="exceeds"):
        controller.settle_step(
            reservation, LogicalApplicationWork(controller.node_id, 5, 2)
        )
    with pytest.raises(ValueError, match="different node"):
        controller.settle_step(
            reservation, LogicalApplicationWork(controller.node_id + 1, 4, 2)
        )
    with pytest.raises(RuntimeError, match="unfinished"):
        controller.credit_battery(1, effective_step=0)
    assert controller.snapshot == before

    result = controller.settle_step(
        reservation, LogicalApplicationWork(controller.node_id, 4, 2)
    )
    assert result.accounting.realized.relay_logical_payload_byte_hops == 2


def test_healthy_origin_is_realized_only_when_transport_reports_first_hop() -> None:
    controller = ResourceController(0, _state(), battery_units=100)
    controller.begin_step(0)
    controller.apply_power_intent(PowerIntent(
        sleep=False, radio_on=True, hop_limit=2
    ))
    battery_before_settle = controller.snapshot.battery_units
    result = _settle(controller, _packet(), realized_origin=0)

    assert result.accounting.requested.origin_payload_bytes == 4
    assert result.accounting.realized.origin_payload_bytes == 0
    assert result.battery_after == battery_before_settle


def test_retry_inclusive_transport_work_cannot_double_count_relay_credit() -> None:
    controller = ResourceController(0, _state(), battery_units=100)
    controller.begin_step(0)
    controller.apply_power_intent(PowerIntent(
        sleep=False,
        radio_on=True,
        listen_us=1_000,
        relay_ready=True,
        hop_limit=2,
    ))
    battery_after_power = controller.snapshot.battery_units
    reservation = controller.prepare_fast_decision(
        FastDecision.silent(), LogicalRelayWork(4)
    )

    retry_inclusive_transport_payload_byte_hops = 12
    with pytest.raises(ValueError, match="exceeds"):
        controller.settle_step(reservation, LogicalApplicationWork(
            controller.node_id, 0, retry_inclusive_transport_payload_byte_hops
        ))
    result = controller.settle_step(
        reservation, LogicalApplicationWork(controller.node_id, 0, 4)
    )
    assert result.accounting.requested.relay_logical_payload_byte_hops == 4
    assert result.accounting.realized.relay_logical_payload_byte_hops == 4
    assert battery_after_power - result.battery_after == 8
    assert controller.snapshot.remaining.relay_logical_byte_hops == 28
    assert not hasattr(result.accounting.realized, "retry_attempts")


def test_abort_is_token_checked_and_requires_full_reset() -> None:
    controller = ResourceController(0, _state(), battery_units=100)
    controller.begin_step(0)
    controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True), current_sample_q7=4
    )
    reservation = controller.prepare_fast_decision(
        FastDecision.silent(), LogicalRelayWork()
    )
    with pytest.raises(RuntimeError, match="unfinished"):
        controller.reset()
    with pytest.raises(ValueError, match="does not match"):
        controller.abort_step(replace(reservation))

    controller.abort_step(reservation)
    with pytest.raises(RuntimeError, match="full reset"):
        controller.begin_step(0)
    with pytest.raises(RuntimeError, match="full reset"):
        controller.credit_battery(1, effective_step=0)

    controller.reset()
    assert controller.snapshot.next_step == 0
    assert controller.snapshot.battery_units == 100
    controller.begin_step(0)


def test_battery_credit_is_boundary_checked_integer_and_capacity_capped() -> None:
    controller = ResourceController(
        0, _state(), battery_units=5, battery_capacity_units=10
    )
    for invalid in (-1, True, 1.5, float("inf")):
        with pytest.raises(ValueError, match="integer"):
            controller.credit_battery(invalid, effective_step=0)
    with pytest.raises(ValueError, match="next episode step"):
        controller.credit_battery(1, effective_step=1)
    controller.credit_battery(20, effective_step=0)
    assert controller.snapshot.battery_units == 10
    assert controller.snapshot.battery_capacity_units == 10

    pre = controller.begin_step(0)
    assert pre.observation.battery_units == 10
    assert not hasattr(pre.observation, "battery_capacity_units")
    controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True), current_sample_q7=1
    )
    reservation = controller.prepare_fast_decision(
        FastDecision.silent(), LogicalRelayWork()
    )
    with pytest.raises(RuntimeError, match="unfinished"):
        controller.credit_battery(1, effective_step=0)
    controller.settle_step(
        reservation, LogicalApplicationWork(controller.node_id)
    )
    assert controller.snapshot.battery_units == 7

    controller.credit_battery(5, effective_step=1)
    assert controller.snapshot.battery_units == 10
    next_pre = controller.begin_step(1)
    assert next_pre.observation.battery_units == 10


def test_action_mask_caps_listen_window_at_step_transport_bound() -> None:
    with pytest.raises(ValueError, match="maximum_step_listen_us"):
        ResourceController(0, _state(), maximum_step_listen_us=0)
    controller = ResourceController(
        0, _state(listen_budget_us=10_000), maximum_step_listen_us=750
    )
    pre = controller.begin_step(0)
    assert pre.action_mask.max_listen_us == 750
    with pytest.raises(ValueError, match="listen window"):
        controller.apply_power_intent(PowerIntent(
            sleep=False, radio_on=True, listen_us=751, hop_limit=1
        ))


def test_episode_reset_restores_battery_credits_history_and_totals() -> None:
    controller = ResourceController(
        0, _state(), battery_units=100, battery_capacity_units=120
    )
    controller.begin_step(0)
    controller.apply_power_intent(
        PowerIntent(sleep=False, sense=True, compute_tier="rich"),
        current_sample_q7=-12,
    )
    _settle(controller)
    assert controller.snapshot.battery_units < 100
    assert controller.snapshot.previous_sample_q7 == -12
    assert controller.totals != (WorkVector.zero(), WorkVector.zero())

    controller.reset()
    snapshot = controller.snapshot
    assert snapshot.next_step == 0
    assert snapshot.battery_units == 100
    assert snapshot.previous_sample_q7 is None
    assert snapshot.remaining.sensing == _state().sensing_budget
    assert controller.totals == (WorkVector.zero(), WorkVector.zero())
    with pytest.raises(ValueError, match="capacity"):
        controller.reset(battery_units=121)


def test_mode_switch_is_requested_and_realized_only_when_mode_changes() -> None:
    controller = ResourceController(0, _state())
    awake = PowerIntent(sleep=False, sense=True)
    controller.begin_step(0)
    controller.apply_power_intent(awake, current_sample_q7=1)
    first = _settle(controller)
    controller.begin_step(1)
    controller.apply_power_intent(awake, current_sample_q7=2)
    second = _settle(controller)

    assert first.accounting.requested.mode_switches == 1
    assert first.accounting.realized.mode_switches == 1
    assert second.accounting.requested.mode_switches == 0
    assert second.accounting.realized.mode_switches == 0
