"""Causal per-node resource execution and requested/realized work accounting."""

from __future__ import annotations

from dataclasses import dataclass
import math

from autorole.sim.episode_types import (
    ActionMask,
    CausalHopFeedback,
    CausalMessage,
    ControllerSnapshot,
    FastDecision,
    FastDecisionReservation,
    FaultState,
    LocalCausalObservation,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
    ResourceStepResult,
    validate_fast_decision,
    validate_power_intent,
)
from autorole.sim.resource_accounting import (
    LogicalApplicationWork,
    LogicalRelayWork,
    RemainingResources,
    ResourceCostModel,
    WorkAccounting,
    WorkVector,
)


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass
class _PendingStep:
    step: int
    phase: str
    fault: FaultState
    pre: LocalCausalObservation
    mask: ActionMask
    battery_before: int
    intent: PowerIntent | None = None
    realized_intent: PowerIntent | None = None
    post: LocalCausalObservation | None = None
    requested_pre: WorkVector = WorkVector()
    realized_pre: WorkVector = WorkVector()
    reservation: FastDecisionReservation | None = None
    requested_post: WorkVector = WorkVector()


class ResourceController:
    """Stateful one-node executor with explicit pre/post-sense decision cuts.

    Fault state affects execution but never the actor-visible mask.  Consequently a
    requested schedule remains observable in the ledger even when a node outage
    prevents every physical operation from occurring.
    """

    def __init__(
        self,
        node_id: int,
        resource_state: ResourceState,
        *,
        cadence_steps: int = 8,
        battery_units: int = 100_000,
        battery_capacity_units: int = 100_000,
        maximum_step_listen_us: int = 100_000,
        cost_model: ResourceCostModel | None = None,
    ) -> None:
        _integer(node_id, "node_id")
        _integer(cadence_steps, "cadence_steps", minimum=1)
        _integer(battery_units, "battery_units")
        _integer(battery_capacity_units, "battery_capacity_units")
        _integer(maximum_step_listen_us, "maximum_step_listen_us", minimum=1)
        if battery_units > battery_capacity_units:
            raise ValueError("battery_units cannot exceed battery_capacity_units")
        if not isinstance(resource_state, ResourceState):
            raise TypeError("resource_state must be ResourceState")
        self.node_id = node_id
        self.cadence_steps = cadence_steps
        self.cost_model = cost_model or ResourceCostModel()
        self.battery_capacity_units = battery_capacity_units
        self.maximum_step_listen_us = maximum_step_listen_us
        self._initial_resource_state = resource_state
        self._initial_battery_units = battery_units
        self._pending: _PendingStep | None = None
        self._aborted = False
        self.reset()

    def reset(
        self,
        *,
        resource_state: ResourceState | None = None,
        battery_units: int | None = None,
    ) -> None:
        """Reset the complete episode state; forbidden during an unfinished step."""

        if self._pending is not None:
            raise RuntimeError("cannot reset during an unfinished step")
        state = self._initial_resource_state if resource_state is None else resource_state
        battery = self._initial_battery_units if battery_units is None else battery_units
        if not isinstance(state, ResourceState):
            raise TypeError("resource_state must be ResourceState")
        _integer(battery, "battery_units")
        if battery > self.battery_capacity_units:
            raise ValueError("battery_units cannot exceed battery_capacity_units")
        self._resource_state = state
        self._battery_units = battery
        self._next_step = 0
        self._aborted = False
        self._fault = FaultState()
        self._remaining = self._full_budget(state)
        self._previous_sample_q7: int | None = None
        self._previous_sample_step: int | None = None
        self._previous_requested_intent = PowerIntent.sleeping()
        self._previous_realized_intent = PowerIntent.sleeping()
        self._requested_total = WorkVector.zero()
        self._realized_total = WorkVector.zero()

    def reset_volatile_state(self) -> None:
        """Clear causal history without restoring battery, credits, or episode time."""

        self._require_between_steps("reset volatile state")
        self._previous_sample_q7 = None
        self._previous_sample_step = None
        self._previous_requested_intent = PowerIntent.sleeping()
        self._previous_realized_intent = PowerIntent.sleeping()

    @property
    def snapshot(self) -> ControllerSnapshot:
        return ControllerSnapshot(
            node_id=self.node_id,
            next_step=self._next_step,
            cadence_steps=self.cadence_steps,
            resource_state=self._resource_state,
            remaining=self._remaining,
            battery_units=self._battery_units,
            battery_capacity_units=self.battery_capacity_units,
            fault_state=self._fault,
            previous_sample_q7=self._previous_sample_q7,
            previous_sample_step=self._previous_sample_step,
        )

    @property
    def totals(self) -> tuple[WorkVector, WorkVector]:
        return self._requested_total, self._realized_total

    def set_resource_state(self, state: ResourceState, *, effective_step: int) -> None:
        """Change slow state only at the next cadence boundary."""

        self._require_between_steps("change resource state")
        if not isinstance(state, ResourceState):
            raise TypeError("state must be ResourceState")
        if effective_step != self._next_step:
            raise ValueError("effective_step must equal the next episode step")
        if effective_step % self.cadence_steps:
            raise ValueError("resource state must be held until a cadence boundary")
        self._resource_state = state
        self._remaining = self._full_budget(state)

    def credit_battery(self, units: int, *, effective_step: int) -> None:
        """Apply exogenous harvested energy only at the strict next-step boundary."""

        self._require_between_steps("credit battery")
        _integer(units, "units")
        if effective_step != self._next_step:
            raise ValueError("effective_step must equal the next episode step")
        self._battery_units = min(
            self.battery_capacity_units, self._battery_units + units
        )

    def begin_step(
        self,
        step: int,
        *,
        fault_state: FaultState | None = None,
        hop_feedback: tuple[CausalHopFeedback, ...] = (),
        messages: tuple[CausalMessage, ...] = (),
    ) -> PreSenseContext:
        self._require_between_steps("begin step")
        if step != self._next_step:
            raise ValueError("steps must be consecutive and start at zero")
        fault = self._fault if fault_state is None else fault_state
        if not isinstance(fault, FaultState):
            raise TypeError("fault_state must be FaultState")
        feedback_rows = tuple(hop_feedback)
        message_rows = tuple(messages)
        if not fault.node_available and (feedback_rows or message_rows):
            raise ValueError("node outage cannot accept mailbox or hop feedback")
        recovered = not self._fault.node_available and fault.node_available
        if recovered:
            self.reset_volatile_state()
        if step and step % self.cadence_steps == 0:
            self._remaining = self._full_budget(self._resource_state)
        previous_age = (
            None
            if self._previous_sample_step is None
            else step - self._previous_sample_step
        )
        observation = LocalCausalObservation(
            node_id=self.node_id,
            step=step,
            phase="pre_sense",
            resource_state=self._resource_state,
            battery_units=self._battery_units,
            previous_sample_q7=self._previous_sample_q7,
            previous_sample_age=previous_age,
            hop_feedback=feedback_rows,
            messages=message_rows,
            local_reset=(step == 0 or recovered),
        )
        mask = self._action_mask()
        self._pending = _PendingStep(
            step=step,
            phase="pre_sense",
            fault=fault,
            pre=observation,
            mask=mask,
            battery_before=self._battery_units,
        )
        return PreSenseContext(observation, mask)

    def apply_power_intent(
        self,
        intent: PowerIntent,
        *,
        current_sample_q7: int | None = None,
    ) -> PostSenseContext:
        pending = self._require_phase("pre_sense")
        self.preflight_power_intent(intent)
        if current_sample_q7 is not None and (
            type(current_sample_q7) is not int or not -128 <= current_sample_q7 <= 127
        ):
            raise ValueError("current_sample_q7 must be a signed Q7 integer or None")
        requested = self._pre_work(intent, self._previous_requested_intent)
        realized_intent = self._realized_intent(intent, pending.fault)
        realized = (
            self._pre_work(realized_intent, self._previous_realized_intent)
            if pending.fault.node_available else WorkVector.zero()
        )
        self._consume(realized)
        self._battery_units -= self._battery_cost(realized)
        sample = (
            current_sample_q7
            if intent.sense
            and pending.fault.node_available
            and pending.fault.sensor_available
            else None
        )
        previous_age = (
            None
            if self._previous_sample_step is None
            else pending.step - self._previous_sample_step
        )
        post = LocalCausalObservation(
            node_id=self.node_id,
            step=pending.step,
            phase="post_sense",
            resource_state=self._resource_state,
            battery_units=self._battery_units,
            previous_sample_q7=self._previous_sample_q7,
            previous_sample_age=previous_age,
            hop_feedback=pending.pre.hop_feedback,
            messages=pending.pre.messages,
            local_reset=pending.pre.local_reset,
            sample_requested=intent.sense,
            current_sample_q7=sample,
        )
        mask = self._post_mask(intent)
        pending.phase = "post_sense"
        pending.intent = intent
        pending.realized_intent = realized_intent
        pending.post = post
        pending.requested_pre = requested
        pending.realized_pre = realized
        return PostSenseContext(post, mask, intent)

    def preflight_power_intent(self, intent: PowerIntent) -> None:
        """Validate the complete pre-sense request without reading truth or mutating.

        Episode orchestration calls this for every node before exposing any
        current sample, so individually legal action axes cannot hide a combined
        battery or epoch-budget violation until after another node sees truth.
        """

        pending = self._require_phase("pre_sense")
        validate_power_intent(intent, pending.mask)
        requested = self._pre_work(intent, self._previous_requested_intent)
        self._validate_pre_budget(requested)
        self._require_battery(self._battery_cost(requested), "power intent")

    def prepare_fast_decision(
        self,
        decision: FastDecision,
        planned_relay_work: LogicalRelayWork,
    ) -> FastDecisionReservation:
        """Validate and lock all logical work before transport may execute."""

        pending = self._require_phase("post_sense")
        assert pending.intent is not None
        if not isinstance(planned_relay_work, LogicalRelayWork):
            raise TypeError("planned_relay_work must be LogicalRelayWork")
        if planned_relay_work.payload_byte_hops and not pending.intent.relay_ready:
            raise ValueError("planned relay work requires relay readiness")
        validate_fast_decision(decision, pending.intent, self._post_mask(pending.intent))
        reserved_work = LogicalApplicationWork(
            self.node_id, decision.payload_bytes, planned_relay_work.payload_byte_hops
        )
        requested_post = self._logical_work(reserved_work)
        self._validate_post_budget(requested_post)
        self._require_battery(self._battery_cost(requested_post), "fast decision")
        reservation = FastDecisionReservation(
            self.node_id, pending.step, decision, reserved_work
        )
        pending.phase = "reserved"
        pending.reservation = reservation
        pending.requested_post = requested_post
        return reservation

    def settle_step(
        self,
        reservation: FastDecisionReservation,
        realized_work: LogicalApplicationWork,
    ) -> ResourceStepResult:
        """Atomically settle one matching reservation after transport execution."""

        pending = self._require_phase("reserved")
        if reservation is not pending.reservation:
            raise ValueError("reservation does not match this pending controller step")
        if not isinstance(realized_work, LogicalApplicationWork):
            raise TypeError("realized_work must be LogicalApplicationWork")
        if realized_work.node != self.node_id:
            raise ValueError("realized work belongs to a different node")
        reserved = reservation.reserved_work
        if (
            realized_work.origin_payload_bytes > reserved.origin_payload_bytes
            or realized_work.relay_payload_byte_hops
            > reserved.relay_payload_byte_hops
        ):
            raise ValueError("realized logical work exceeds its reservation")
        if realized_work.origin_payload_bytes not in (
            0, reserved.origin_payload_bytes
        ):
            raise ValueError("origin work must represent one complete packet attempt")
        any_tx = (
            realized_work.origin_payload_bytes
            or realized_work.relay_payload_byte_hops
        )
        if any_tx and not (
            pending.fault.node_available and pending.fault.radio_available
        ):
            raise ValueError("logical work cannot be realized under a radio outage")
        if realized_work.relay_payload_byte_hops and not pending.fault.compute_available:
            raise ValueError("relay work cannot be realized under a compute outage")
        assert pending.intent is not None and pending.post is not None
        realized_post = self._logical_work(realized_work)
        self._consume(realized_post)
        self._battery_units -= self._battery_cost(realized_post)
        requested = pending.requested_pre + pending.requested_post
        realized = pending.realized_pre + realized_post
        accounting = WorkAccounting(self.node_id, pending.step, requested, realized)
        result = ResourceStepResult(
            pre_sense=pending.pre,
            post_sense=pending.post,
            intent=pending.intent,
            decision=reservation.decision,
            fault_state=pending.fault,
            accounting=accounting,
            battery_before=pending.battery_before,
            battery_after=self._battery_units,
        )
        if pending.post.current_sample_q7 is not None:
            self._previous_sample_q7 = pending.post.current_sample_q7
            self._previous_sample_step = pending.step
        self._previous_requested_intent = pending.intent
        assert pending.realized_intent is not None
        self._previous_realized_intent = pending.realized_intent
        self._fault = pending.fault
        self._requested_total = self._requested_total + requested
        self._realized_total = self._realized_total + realized
        self._next_step += 1
        self._pending = None
        return result

    def abort_step(self, reservation: FastDecisionReservation) -> None:
        """Abort a reserved step and require a full reset before further execution."""

        pending = self._require_phase("reserved")
        if reservation is not pending.reservation:
            raise ValueError("reservation does not match this pending controller step")
        self._pending = None
        self._aborted = True

    def _require_phase(self, phase: str) -> _PendingStep:
        if self._pending is None or self._pending.phase != phase:
            raise RuntimeError(f"controller is not at the {phase} decision cut")
        return self._pending

    def _require_between_steps(self, operation: str) -> None:
        if self._pending is not None:
            raise RuntimeError(f"cannot {operation} during an unfinished step")
        if self._aborted:
            raise RuntimeError("controller was aborted; full reset is required")

    def _action_mask(self) -> ActionMask:
        costs = self.cost_model
        tiers = ["none"]
        if (
            self._remaining.compute_units >= costs.tiny_compute_units
            and self._battery_units >= costs.tiny_compute_units * costs.battery_per_compute_unit
        ):
            tiers.append("tiny")
        if (
            self._remaining.compute_units >= costs.rich_compute_units
            and self._battery_units >= costs.rich_compute_units * costs.battery_per_compute_unit
        ):
            tiers.append("rich")
        can_radio = self._resource_state.max_hops > 0 and self._battery_units >= (
            costs.battery_per_radio_wakeup
        )
        max_listen = min(
            self._remaining.listen_us, self.maximum_step_listen_us
        )
        if costs.battery_per_listen_quantum:
            max_listen = min(
                max_listen,
                (self._battery_units // costs.battery_per_listen_quantum)
                * costs.listen_quantum_us,
            )
        max_payload_by_battery = self._remaining.tx_bytes
        if costs.battery_per_tx_byte:
            max_payload_by_battery = (
                self._battery_units // costs.battery_per_tx_byte
            )
        max_payload = min(
            self._resource_state.max_payload_bytes,
            self._remaining.tx_bytes,
            max_payload_by_battery,
        )
        return ActionMask(
            can_sleep=True,
            can_sense=(
                self._remaining.sensing > 0
                and self._battery_units >= costs.battery_per_sensing_op
            ),
            compute_tiers=tuple(tiers),
            can_radio=can_radio,
            can_transmit=can_radio and max_payload > 0,
            can_relay=(
                can_radio
                and max_payload > 0
                and self._remaining.relay_logical_byte_hops > 0
            ),
            max_listen_us=max_listen if can_radio else 0,
            max_payload_bytes=max_payload if can_radio else 0,
            max_hops=self._resource_state.max_hops if can_radio else 0,
        )

    def _post_mask(self, intent: PowerIntent) -> ActionMask:
        base = self._action_mask()
        max_hops = min(base.max_hops, intent.hop_limit)
        return ActionMask(
            can_sleep=base.can_sleep,
            can_sense=base.can_sense,
            compute_tiers=base.compute_tiers,
            can_radio=base.can_radio and intent.radio_on,
            can_transmit=base.can_transmit and intent.radio_on and max_hops > 0,
            can_relay=base.can_relay and intent.relay_ready and max_hops > 0,
            max_listen_us=base.max_listen_us,
            max_payload_bytes=(base.max_payload_bytes if intent.radio_on else 0),
            max_hops=max_hops,
        )

    def _pre_work(self, intent: PowerIntent, previous: PowerIntent) -> WorkVector:
        return WorkVector(
            sensing_ops=int(intent.sense),
            compute_units=self.cost_model.compute_units(intent.compute_tier),
            sleep_steps=int(intent.sleep),
            radio_wakeups=int(intent.radio_on),
            radio_listen_us=intent.listen_us,
            mode_switches=int(intent != previous),
        )

    def _logical_work(self, work: LogicalApplicationWork) -> WorkVector:
        return WorkVector(
            compute_units=(
                work.relay_payload_byte_hops
                * self.cost_model.relay_compute_units_per_logical_byte_hop
            ),
            origin_payload_bytes=work.origin_payload_bytes,
            relay_logical_payload_byte_hops=work.relay_payload_byte_hops,
        )

    @staticmethod
    def _realized_intent(intent: PowerIntent, fault: FaultState) -> PowerIntent:
        if not fault.node_available:
            return PowerIntent.sleeping()
        if intent.sleep:
            return intent
        radio = intent.radio_on and fault.radio_available
        return PowerIntent(
            sleep=False,
            sense=intent.sense,
            compute_tier=(intent.compute_tier if fault.compute_available else "none"),
            radio_on=radio,
            listen_us=(intent.listen_us if radio else 0),
            relay_ready=(intent.relay_ready if radio else False),
            hop_limit=(intent.hop_limit if radio else 0),
        )

    def _validate_pre_budget(self, work: WorkVector) -> None:
        if work.sensing_ops > self._remaining.sensing:
            raise ValueError("sensing request exceeds remaining epoch credit")
        if work.compute_units > self._remaining.compute_units:
            raise ValueError("compute request exceeds remaining epoch credit")
        if work.radio_listen_us > self._remaining.listen_us:
            raise ValueError("listen request exceeds remaining epoch credit")

    def _validate_post_budget(self, work: WorkVector) -> None:
        if work.compute_units > self._remaining.compute_units:
            raise ValueError("relay compute exceeds remaining epoch credit")
        if (
            work.origin_payload_bytes + work.relay_logical_payload_byte_hops
            > self._remaining.tx_bytes
        ):
            raise ValueError("payload exceeds remaining epoch credit")
        if (
            work.relay_logical_payload_byte_hops
            > self._remaining.relay_logical_byte_hops
        ):
            raise ValueError("relay payload exceeds remaining epoch credit")

    def _consume(self, work: WorkVector) -> None:
        self._remaining = RemainingResources(
            sensing=self._remaining.sensing - work.sensing_ops,
            compute_units=self._remaining.compute_units - work.compute_units,
            listen_us=self._remaining.listen_us - work.radio_listen_us,
            tx_bytes=(
                self._remaining.tx_bytes
                - work.origin_payload_bytes
                - work.relay_logical_payload_byte_hops
            ),
            relay_logical_byte_hops=(
                self._remaining.relay_logical_byte_hops
                - work.relay_logical_payload_byte_hops
            ),
        )

    def _battery_cost(self, work: WorkVector) -> int:
        costs = self.cost_model
        listen_quanta = (
            math.ceil(work.radio_listen_us / costs.listen_quantum_us)
            if work.radio_listen_us else 0
        )
        return (
            work.sensing_ops * costs.battery_per_sensing_op
            + work.compute_units * costs.battery_per_compute_unit
            + work.radio_wakeups * costs.battery_per_radio_wakeup
            + listen_quanta * costs.battery_per_listen_quantum
            + (
                work.origin_payload_bytes + work.relay_logical_payload_byte_hops
            ) * costs.battery_per_tx_byte
            + work.mode_switches * costs.battery_per_mode_switch
        )

    def _require_battery(self, cost: int, label: str) -> None:
        if cost > self._battery_units:
            raise ValueError(f"{label} exceeds remaining battery")

    @staticmethod
    def _full_budget(state: ResourceState) -> RemainingResources:
        return RemainingResources(
            sensing=state.sensing_budget,
            compute_units=state.compute_budget_units,
            listen_us=state.listen_budget_us,
            tx_bytes=state.tx_budget_bytes,
            relay_logical_byte_hops=state.relay_budget_logical_byte_hops,
        )


__all__ = [
    "ControllerSnapshot",
    "FastDecisionReservation",
    "PostSenseContext",
    "PreSenseContext",
    "ResourceController",
    "ResourceStepResult",
]
