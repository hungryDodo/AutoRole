"""Narrow node-local DTO and paid-H3 persistent signed-field policies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from autorole.experiment.persistent_signed_headroom_contract import (
    MESSAGE_ABLATION_ARM,
    ProtocolContract,
)
from autorole.experiment.persistent_signed_legal_control import (
    LegalAttemptStatus,
    legal_current_trigger,
)
from autorole.sim.episode_types import (
    ActionMask,
    FastDecision,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)
from autorole.sim.resource_accounting import ResourceCostModel


PaidArm = Literal[
    "paid_h3_persistent",
    "matched_direct",
    "fit_grid_static_reporters",
    "periodic_round_robin",
    "legal_local_delta_age",
    "paid_h3_no_messages",
]
PAID_ARMS: tuple[PaidArm, ...] = (
    "paid_h3_persistent",
    "matched_direct",
    "fit_grid_static_reporters",
    "periodic_round_robin",
    "legal_local_delta_age",
    "paid_h3_no_messages",
)


@dataclass(frozen=True)
class NodeActionLimits:
    can_sleep: bool
    can_sense: bool
    can_radio: bool
    can_transmit: bool
    can_relay: bool
    can_tiny_compute: bool
    max_listen_us: int
    max_payload_bytes: int
    max_hops: int

    @classmethod
    def from_mask(cls, mask: ActionMask) -> "NodeActionLimits":
        if not isinstance(mask, ActionMask):
            raise TypeError("mask must be ActionMask")
        return cls(
            can_sleep=mask.can_sleep,
            can_sense=mask.can_sense,
            can_radio=mask.can_radio,
            can_transmit=mask.can_transmit,
            can_relay=mask.can_relay,
            can_tiny_compute="tiny" in mask.compute_tiers,
            max_listen_us=mask.max_listen_us,
            max_payload_bytes=mask.max_payload_bytes,
            max_hops=mask.max_hops,
        )


@dataclass(frozen=True)
class PaidMessage:
    packet_step: int
    available_step: int
    semantic_slot: int
    packet_class: str
    sender: int
    receiver: int
    payload: bytes


@dataclass(frozen=True)
class PaidHopFeedback:
    packet_step: int
    available_step: int
    semantic_slot: int
    packet_class: str
    src: int
    dst: int
    node: int
    acknowledged: bool


@dataclass(frozen=True)
class NodePolicyInput:
    """One-node projection; deliberately cannot represent an all-node tuple."""

    node_id: int
    step: int
    phase: Literal["pre_sense", "post_sense"]
    battery_units: int
    previous_sample_q7: int | None
    previous_sample_age: int | None
    current_sample_q7: int | None
    local_reset: bool
    limits: NodeActionLimits
    messages: tuple[PaidMessage, ...]
    hop_feedback: tuple[PaidHopFeedback, ...]

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0:
            raise ValueError("node_id must be non-negative")
        if type(self.step) is not int or self.step < 0:
            raise ValueError("step must be non-negative")
        if self.phase not in ("pre_sense", "post_sense"):
            raise ValueError("phase is unsupported")
        if self.phase == "pre_sense" and self.current_sample_q7 is not None:
            raise ValueError("pre-sense policy input cannot expose current truth")
        if any(message.receiver != self.node_id for message in self.messages):
            raise ValueError("policy messages must target exactly this node")
        if any(feedback.node != self.node_id for feedback in self.hop_feedback):
            raise ValueError("policy feedback must target exactly this node")


def project_node_policy_input(
    context: PreSenseContext | PostSenseContext,
    *,
    include_messages: bool = True,
    include_feedback: bool = True,
) -> NodePolicyInput:
    """Project exactly one public context; tuples and episode objects fail closed."""

    if not isinstance(context, (PreSenseContext, PostSenseContext)):
        raise TypeError("context must be one node's PreSenseContext or PostSenseContext")
    if type(include_messages) is not bool or type(include_feedback) is not bool:
        raise ValueError("message and feedback visibility flags must be boolean")
    observation = context.observation
    messages = tuple(
        PaidMessage(
            row.packet_step, row.available_step, row.semantic_slot,
            row.packet_class, row.sender, row.receiver, bytes(row.payload),
        )
        for row in observation.messages
    ) if include_messages else ()
    feedback = tuple(
        PaidHopFeedback(
            row.packet_step, row.available_step, row.semantic_slot,
            row.packet_class, row.src, row.dst, row.node, row.acknowledged,
        )
        for row in observation.hop_feedback
    ) if include_feedback else ()
    return NodePolicyInput(
        node_id=observation.node_id,
        step=observation.step,
        phase=observation.phase,
        battery_units=observation.battery_units,
        previous_sample_q7=observation.previous_sample_q7,
        previous_sample_age=observation.previous_sample_age,
        current_sample_q7=observation.current_sample_q7,
        local_reset=observation.local_reset,
        limits=NodeActionLimits.from_mask(context.action_mask),
        messages=messages,
        hop_feedback=feedback,
    )


@dataclass(frozen=True)
class NodeRecurrentState:
    """Independent immutable recurrent state owned by exactly one node."""

    node_id: int
    held_reporter: bool = False
    role_epoch: int = -1
    reporter_lease_epochs: int = 0
    last_sample_q7: int | None = None
    last_sample_step: int | None = None
    latest_delta_q7: int = 0
    ewma_delta_q7: int = 0
    task_ack_successes: int = 0
    task_ack_failures: int = 0
    consecutive_ack_failures: int = 0
    paid_message_arrivals: int = 0
    local_reset_count: int = 0
    legal_last_attempt_q7: int | None = None
    previous_requested_intent: PowerIntent = PowerIntent.sleeping()

    def __post_init__(self) -> None:
        for name in (
            "node_id", "reporter_lease_epochs", "latest_delta_q7", "ewma_delta_q7",
            "task_ack_successes", "task_ack_failures", "consecutive_ack_failures",
            "paid_message_arrivals", "local_reset_count",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if type(self.held_reporter) is not bool or self.role_epoch < -1:
            raise ValueError("held reporter state is invalid")
        if self.legal_last_attempt_q7 is not None and (
            type(self.legal_last_attempt_q7) is not int
            or not -127 <= self.legal_last_attempt_q7 <= 127
        ):
            raise ValueError("legal_last_attempt_q7 must be signed Q7 or None")
        if not isinstance(self.previous_requested_intent, PowerIntent):
            raise ValueError("previous_requested_intent must be a PowerIntent")

    @classmethod
    def initial(cls, node_id: int) -> "NodeRecurrentState":
        return cls(node_id=node_id)


@dataclass(frozen=True)
class NodeRole:
    node_id: int
    epoch: int
    sink: bool
    reporter: bool
    scout: bool
    relay: bool

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0 or self.epoch < 0:
            raise ValueError("role node and epoch must be non-negative")
        if self.sink and (self.reporter or self.scout):
            raise ValueError("sink cannot also be a remote reporter or scout")
        if not self.sink and self.reporter == self.scout:
            raise ValueError("every remote must be exactly reporter or scout")


@dataclass(frozen=True)
class NodeRouteSlice:
    """The only topology information available to one node's policy."""

    node_id: int
    sink_node: int
    path_to_sink: tuple[int, ...]
    relay_backbone_member: bool

    def __post_init__(self) -> None:
        path = tuple(self.path_to_sink)
        if (
            not path or path[0] != self.node_id or path[-1] != self.sink_node
            or len(path) - 1 > 3
        ):
            raise ValueError("route slice must be one valid H<=3 path to the sink")
        if type(self.relay_backbone_member) is not bool:
            raise ValueError("relay_backbone_member must be boolean")
        object.__setattr__(self, "path_to_sink", path)


def recovery_default_role(
    *,
    node: int,
    epoch: int,
    arm: PaidArm,
    protocol: ProtocolContract,
    route: NodeRouteSlice,
) -> NodeRole:
    """Public reset role requiring no retained outcome-dependent state."""

    if arm not in PAID_ARMS:
        raise ValueError("unsupported paid arm")
    if route.node_id != node or route.sink_node != protocol.sink_node:
        raise ValueError("route slice does not match recovery node")
    sink = node == protocol.sink_node
    # The historical current-local control has no role-selection state: every
    # remote is publicly a reporter.  Recovery therefore restores that role
    # immediately, while its separate episode attempt ledger keeps gap/cap.
    reporter = not sink and arm == "legal_local_delta_age"
    return NodeRole(
        node_id=node,
        epoch=epoch,
        sink=sink,
        reporter=reporter,
        scout=not sink and not reporter,
        relay=True if sink else route.relay_backbone_member,
    )


def consume_pre_input(
    state: NodeRecurrentState, observation: NodePolicyInput
) -> NodeRecurrentState:
    if not isinstance(state, NodeRecurrentState) or observation.phase != "pre_sense":
        raise TypeError("consume_pre_input needs recurrent state and pre-sense input")
    if state.node_id != observation.node_id:
        raise ValueError("recurrent state cannot cross node identities")
    result = state
    if observation.local_reset:
        # Step zero is already clean before its first slow action.  A later
        # recovery clears all outcome-dependent state; there is no unaccounted
        # durable policy storage in this experiment.
        result = (
            replace(state, local_reset_count=state.local_reset_count + 1)
            if observation.step == 0
            else NodeRecurrentState(
                node_id=state.node_id,
                local_reset_count=state.local_reset_count + 1,
            )
        )
    successes = failures = 0
    for row in observation.hop_feedback:
        if row.packet_class == "task" and row.src == state.node_id:
            if row.acknowledged:
                successes += 1
            else:
                failures += 1
    consecutive = (
        result.consecutive_ack_failures + failures
        if failures else 0 if successes else result.consecutive_ack_failures
    )
    return replace(
        result,
        task_ack_successes=result.task_ack_successes + successes,
        task_ack_failures=result.task_ack_failures + failures,
        consecutive_ack_failures=consecutive,
        paid_message_arrivals=result.paid_message_arrivals + len(observation.messages),
    )


def consume_post_input(
    state: NodeRecurrentState, observation: NodePolicyInput
) -> NodeRecurrentState:
    if not isinstance(state, NodeRecurrentState) or observation.phase != "post_sense":
        raise TypeError("consume_post_input needs recurrent state and post-sense input")
    if state.node_id != observation.node_id:
        raise ValueError("recurrent state cannot cross node identities")
    sample = observation.current_sample_q7
    if sample is None:
        return state
    delta = 0 if state.last_sample_q7 is None else abs(sample - state.last_sample_q7)
    ewma = delta if state.last_sample_q7 is None else (3 * state.ewma_delta_q7 + delta + 2) // 4
    return replace(
        state,
        last_sample_q7=sample,
        last_sample_step=observation.step,
        latest_delta_q7=delta,
        ewma_delta_q7=ewma,
    )


def _periodic_reporter(node: int, epoch: int, protocol: ProtocolContract) -> bool:
    remote_count = protocol.node_count - 1
    return ((node - 1 - epoch * protocol.reporter_quota) % remote_count) < protocol.reporter_quota


def transition_epoch_role(
    state: NodeRecurrentState,
    *,
    epoch: int,
    arm: PaidArm,
    protocol: ProtocolContract,
    route: NodeRouteSlice,
    static_reporters: tuple[int, ...] | None = None,
) -> tuple[NodeRecurrentState, NodeRole]:
    """Choose one held epoch role without a case id, seed, peer state, or truth."""

    if arm not in PAID_ARMS or not isinstance(state, NodeRecurrentState):
        raise ValueError("unsupported paid arm or state")
    node = state.node_id
    if not 0 <= node < protocol.node_count or epoch < 0:
        raise ValueError("node or epoch is outside the frozen protocol")
    if route.node_id != node or route.sink_node != protocol.sink_node:
        raise ValueError("route slice does not match this node and protocol")
    if node == protocol.sink_node:
        role = NodeRole(node, epoch, True, False, False, True)
        return replace(state, role_epoch=epoch, held_reporter=False), role
    if arm == "fit_grid_static_reporters":
        if static_reporters is None or len(static_reporters) != protocol.reporter_quota:
            raise ValueError(
                "fit_grid_static_reporters requires one fit-selected reporter set"
            )
        reporter = node in static_reporters
    elif arm == "periodic_round_robin":
        reporter = _periodic_reporter(node, epoch, protocol)
    elif arm == "legal_local_delta_age":
        # Historical strongest legal control pays to observe current every step;
        # its current-local trigger is applied only at the post-sense cut.
        reporter = True
    elif arm == "matched_direct":
        reporter = state.latest_delta_q7 >= protocol.persistent_enter_delta_q7
    else:
        score = state.ewma_delta_q7 + protocol.retry_debt_q7 * state.consecutive_ack_failures
        if epoch == 0:
            reporter = _periodic_reporter(node, 0, protocol)
        elif state.held_reporter:
            reporter = (
                state.reporter_lease_epochs < protocol.minimum_reporter_lease_epochs
                or score >= protocol.persistent_exit_delta_q7
            )
        else:
            reporter = score >= protocol.persistent_enter_delta_q7
    lease = state.reporter_lease_epochs + 1 if reporter and state.held_reporter else int(reporter)
    updated = replace(
        state,
        held_reporter=reporter,
        role_epoch=epoch,
        reporter_lease_epochs=lease,
    )
    role = NodeRole(
        node_id=node,
        epoch=epoch,
        sink=False,
        reporter=reporter,
        scout=not reporter,
        relay=route.relay_backbone_member,
    )
    return updated, role


def resource_state_for_role(
    role: NodeRole, protocol: ProtocolContract
) -> ResourceState:
    full = role.sink or role.reporter
    sense_steps = protocol.cadence_steps if full else 1 if role.scout else 0
    radio_steps = protocol.cadence_steps if full or role.relay else 1 if role.scout else 0
    origin_bytes = protocol.cadence_steps if role.reporter else 1 if role.scout else 0
    relay_bytes = 256 if role.relay else 0
    tx_bytes = origin_bytes + relay_bytes
    return ResourceState(
        sensing_budget=sense_steps,
        compute_budget_units=sense_steps + relay_bytes,
        listen_budget_us=radio_steps * protocol.listen_window_us,
        tx_budget_bytes=tx_bytes,
        relay_budget_logical_byte_hops=relay_bytes,
        max_payload_bytes=protocol.task_payload_bytes if tx_bytes else 0,
        max_hops=protocol.max_hops if radio_steps else 0,
    )


def _probe_due(role: NodeRole, step: int, protocol: ProtocolContract) -> bool:
    return role.scout and step % protocol.cadence_steps == (
        role.node_id * protocol.probe_stride
    ) % protocol.cadence_steps


def power_intent_battery_cost(
    intent: PowerIntent,
    previous_requested_intent: PowerIntent,
    cost_model: ResourceCostModel,
) -> int:
    """Exact signed-policy projection of the controller's pre-sense cost."""

    if not isinstance(intent, PowerIntent) or not isinstance(
        previous_requested_intent, PowerIntent
    ):
        raise TypeError("intent history must contain PowerIntent values")
    if not isinstance(cost_model, ResourceCostModel):
        raise TypeError("cost_model must be ResourceCostModel")
    listen_quanta = (
        (intent.listen_us + cost_model.listen_quantum_us - 1)
        // cost_model.listen_quantum_us
        if intent.listen_us else 0
    )
    return (
        int(intent.sense) * cost_model.battery_per_sensing_op
        + cost_model.compute_units(intent.compute_tier)
        * cost_model.battery_per_compute_unit
        + int(intent.radio_on) * cost_model.battery_per_radio_wakeup
        + listen_quanta * cost_model.battery_per_listen_quantum
        + int(intent != previous_requested_intent)
        * cost_model.battery_per_mode_switch
    )


def power_intent_for(
    role: NodeRole,
    observation: NodePolicyInput,
    protocol: ProtocolContract,
    *,
    previous_requested_intent: PowerIntent,
    cost_model: ResourceCostModel,
) -> PowerIntent:
    if observation.phase != "pre_sense" or observation.node_id != role.node_id:
        raise ValueError("power intent requires this role's pre-sense input")
    due = _probe_due(role, observation.step, protocol)
    wants_sense = role.sink or role.reporter or due
    sense = wants_sense and observation.limits.can_sense
    wants_radio = role.sink or role.reporter or role.relay or due
    radio = wants_radio and observation.limits.can_radio
    listen = min(protocol.listen_window_us, observation.limits.max_listen_us) if radio else 0
    relay = role.relay and radio and listen > 0 and observation.limits.can_relay
    compute = "tiny" if sense and observation.limits.can_tiny_compute else "none"
    desired = (
        PowerIntent(
            sleep=False,
            sense=sense,
            compute_tier=compute,
            radio_on=radio,
            listen_us=listen,
            relay_ready=relay,
            hop_limit=(
                min(protocol.max_hops, observation.limits.max_hops) if radio else 0
            ),
        )
        if sense or radio or compute != "none" else PowerIntent.sleeping()
    )
    if power_intent_battery_cost(
        desired, previous_requested_intent, cost_model
    ) <= observation.battery_units:
        return desired
    sleeping = PowerIntent.sleeping()
    if (
        not observation.limits.can_sleep
        or power_intent_battery_cost(
            sleeping, previous_requested_intent, cost_model
        ) > observation.battery_units
    ):
        raise ValueError(
            "desired power intent and sleeping fallback exceed remaining battery"
        )
    return sleeping


def record_committed_power_intent(
    state: NodeRecurrentState, intent: PowerIntent
) -> NodeRecurrentState:
    """Advance own requested-intent history only after the episode commits it."""

    if not isinstance(state, NodeRecurrentState) or not isinstance(intent, PowerIntent):
        raise TypeError("committed power history requires state and PowerIntent")
    return replace(state, previous_requested_intent=intent)


def fast_decision_for(
    role: NodeRole,
    observation: NodePolicyInput,
    protocol: ProtocolContract,
    route: NodeRouteSlice,
    *,
    arm: PaidArm,
    state: NodeRecurrentState,
    legal_status: LegalAttemptStatus | None,
) -> FastDecision:
    if observation.phase != "post_sense" or observation.node_id != role.node_id:
        raise ValueError("fast decision requires this role's post-sense input")
    due = _probe_due(role, observation.step, protocol)
    sample = observation.current_sample_q7
    if state.node_id != role.node_id:
        raise ValueError("fast decision state cannot cross node identities")
    if route.node_id != role.node_id or route.sink_node != protocol.sink_node:
        raise ValueError("route slice does not match this role")
    path_hops = len(route.path_to_sink) - 1
    scheduled = role.reporter or due
    if arm == "legal_local_delta_age" and not role.sink and sample is not None:
        if legal_status is None or legal_status.node_id != role.node_id:
            raise ValueError("legal current-local control requires this node's regulator")
        scheduled = legal_current_trigger(
            sample_q7=sample,
            prior_attempt_q7=state.legal_last_attempt_q7,
            step=observation.step,
            status=legal_status,
            delta_q7=protocol.legal_current_delta_q7,
            refresh_age_steps=protocol.legal_refresh_age_steps,
            minimum_gap_steps=protocol.legal_minimum_attempt_gap_steps,
            attempt_cap=protocol.legal_attempt_cap,
        )
    if (
        role.sink or not scheduled or sample is None
        or not observation.limits.can_transmit
        or observation.limits.max_payload_bytes < protocol.task_payload_bytes
        or path_hops > observation.limits.max_hops
    ):
        return FastDecision.silent()
    return FastDecision(
        payload=bytes((sample & 0xFF,)),
        destination=protocol.sink_node,
        semantic_slot=role.node_id,
        packet_class="task",
        hop_limit=path_hops,
    )


def record_legal_attempt_value(
    state: NodeRecurrentState, sample_q7: int
) -> NodeRecurrentState:
    if type(sample_q7) is not int or not -127 <= sample_q7 <= 127:
        raise ValueError("legal attempt sample must be signed Q7")
    return replace(state, legal_last_attempt_q7=sample_q7)


def arm_includes_messages(arm: PaidArm) -> bool:
    if arm not in PAID_ARMS:
        raise ValueError("unsupported paid arm")
    return arm != MESSAGE_ABLATION_ARM


__all__ = [
    "PAID_ARMS", "NodeActionLimits", "NodePolicyInput", "NodeRecurrentState",
    "NodeRole", "NodeRouteSlice", "PaidArm", "arm_includes_messages", "consume_post_input",
    "consume_pre_input", "fast_decision_for", "power_intent_for",
    "project_node_policy_input", "resource_state_for_role", "transition_epoch_role",
    "power_intent_battery_cost", "record_committed_power_intent",
    "record_legal_attempt_value", "recovery_default_role",
]
