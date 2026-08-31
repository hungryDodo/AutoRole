"""Fixed node-local policies for the train-only direct spatial-sketch screen."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from autorole.experiment.persistent_signed_legal_control import (
    LegalAttemptStatus,
    legal_current_trigger,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    DirectCandidateContract,
    SpatialSketchContract,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    SpatialRolloutRuntime,
)
from autorole.sim.episode_types import (
    FastDecision,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)
from autorole.sim.resource_accounting import ResourceCostModel


DirectMode = Literal[
    "spatial_candidate",
    "matched_direct_same_cut",
    "fit_grid_static_reporters_same_cut",
    "periodic_round_robin_same_cut",
    "legal_local_delta_age_same_cut",
]
DIRECT_MODES: tuple[DirectMode, ...] = (
    "spatial_candidate",
    "matched_direct_same_cut",
    "fit_grid_static_reporters_same_cut",
    "periodic_round_robin_same_cut",
    "legal_local_delta_age_same_cut",
)


@dataclass(frozen=True)
class DirectNodeState:
    node_id: int
    latest_sample_q7: int | None = None
    latest_delta_q7: int = 0
    legal_last_attempt_q7: int | None = None
    previous_requested_intent: PowerIntent = PowerIntent.sleeping()

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0:
            raise ValueError("node_id must be non-negative")
        if self.latest_sample_q7 is not None and not -128 <= self.latest_sample_q7 <= 127:
            raise ValueError("latest_sample_q7 must be signed Q7")
        if type(self.latest_delta_q7) is not int or self.latest_delta_q7 < 0:
            raise ValueError("latest_delta_q7 must be non-negative")
        if self.legal_last_attempt_q7 is not None and not -128 <= self.legal_last_attempt_q7 <= 127:
            raise ValueError("legal_last_attempt_q7 must be signed Q7")
        if not isinstance(self.previous_requested_intent, PowerIntent):
            raise TypeError("previous_requested_intent must be PowerIntent")

    @classmethod
    def initial(cls, node_id: int) -> "DirectNodeState":
        return cls(node_id=node_id)

    def consume_pre(self, context: PreSenseContext) -> "DirectNodeState":
        observation = context.observation
        if observation.node_id != self.node_id or observation.phase != "pre_sense":
            raise ValueError("pre-sense context belongs to a different node or cut")
        if observation.current_sample_q7 is not None:
            raise ValueError("pre-sense context exposed current truth")
        if observation.local_reset and observation.step > 0:
            return DirectNodeState.initial(self.node_id)
        return self

    def consume_post(self, context: PostSenseContext) -> "DirectNodeState":
        observation = context.observation
        if observation.node_id != self.node_id or observation.phase != "post_sense":
            raise ValueError("post-sense context belongs to a different node or cut")
        sample = observation.current_sample_q7
        if sample is None:
            return self
        delta = 0 if self.latest_sample_q7 is None else abs(sample - self.latest_sample_q7)
        return replace(self, latest_sample_q7=sample, latest_delta_q7=delta)


@dataclass(frozen=True)
class DirectNodeRole:
    node_id: int
    epoch: int
    sink: bool
    reporter: bool
    relay: bool

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0 or self.epoch < 0:
            raise ValueError("role node and epoch must be non-negative")
        if self.sink and self.reporter:
            raise ValueError("the sink cannot be a remote reporter")


def periodic_reporter(
    node: int, epoch: int, contract: SpatialSketchContract
) -> bool:
    if not 1 <= node < contract.protocol.node_count or epoch < 0:
        raise ValueError("periodic reporter requires a known remote and epoch")
    remote_count = contract.protocol.node_count - 1
    quota = contract.direct_screen.reporter_quota
    return ((node - 1 - epoch * quota) % remote_count) < quota


def probe_due(role: DirectNodeRole, step: int, contract: SpatialSketchContract) -> bool:
    if type(step) is not int or step < 0:
        raise ValueError("step must be non-negative")
    return (
        not role.sink
        and not role.reporter
        and step % contract.direct_screen.cadence_steps
        == (role.node_id * contract.direct_screen.probe_stride)
        % contract.direct_screen.cadence_steps
    )


def role_for_epoch(
    state: DirectNodeState,
    *,
    epoch: int,
    mode: DirectMode,
    runtime: SpatialRolloutRuntime,
    contract: SpatialSketchContract,
    static_reporters: tuple[int, ...] | None,
) -> DirectNodeRole:
    if mode not in DIRECT_MODES or state.node_id >= runtime.node_count:
        raise ValueError("unsupported mode or node")
    node = state.node_id
    sink = node == contract.protocol.sink_node
    relay = bool(runtime.tree.children_of(node)) and not sink
    if sink:
        reporter = False
    elif mode == "fit_grid_static_reporters_same_cut":
        if static_reporters not in contract.direct_screen.static_candidate_reporters:
            raise ValueError("static mode requires one predeclared reporter set")
        reporter = node in static_reporters
    elif mode in ("spatial_candidate", "periodic_round_robin_same_cut"):
        reporter = periodic_reporter(node, epoch, contract)
    elif mode == "legal_local_delta_age_same_cut":
        reporter = True
    else:
        reporter = periodic_reporter(node, 0, contract) if epoch == 0 else (
            state.latest_delta_q7 >= contract.direct_screen.matched_direct_delta_q7
        )
    return DirectNodeRole(node, epoch, sink, reporter, relay)


def _source_steps(role: DirectNodeRole, contract: SpatialSketchContract) -> int:
    if role.sink or role.reporter:
        return contract.direct_screen.cadence_steps
    return 1


def resource_state_for_role(
    role: DirectNodeRole,
    contract: SpatialSketchContract,
    *,
    payload_bytes: int,
) -> ResourceState:
    """Conservative cadence envelope; realized work remains separately measured."""

    if type(payload_bytes) is not int or payload_bytes < 1:
        raise ValueError("payload_bytes must be positive")
    cadence = contract.direct_screen.cadence_steps
    if role.sink:
        return ResourceState(
            sensing_budget=cadence,
            compute_budget_units=cadence * contract.protocol.sink_decoder_logical_compute_units,
            listen_budget_us=cadence * contract.protocol.listen_window_us,
            tx_budget_bytes=0,
            relay_budget_logical_byte_hops=0,
            max_payload_bytes=0,
            max_hops=contract.protocol.max_hops,
        )
    source_steps = _source_steps(role, contract)
    origin_budget = source_steps * payload_bytes
    relay_budget = (
        (contract.protocol.node_count - 1) * cadence * payload_bytes
        if role.relay else 0
    )
    radio_steps = cadence if role.relay or role.reporter else 1
    return ResourceState(
        sensing_budget=source_steps,
        compute_budget_units=(
            source_steps * contract.resource_cost.tiny_compute_units
            + relay_budget * contract.resource_cost.relay_compute_units_per_logical_byte_hop
        ),
        listen_budget_us=radio_steps * contract.protocol.listen_window_us,
        tx_budget_bytes=origin_budget + relay_budget,
        relay_budget_logical_byte_hops=relay_budget,
        max_payload_bytes=payload_bytes,
        max_hops=contract.protocol.max_hops,
    )


def power_intent_battery_cost(
    intent: PowerIntent,
    previous: PowerIntent,
    cost: ResourceCostModel,
) -> int:
    if not isinstance(intent, PowerIntent) or not isinstance(previous, PowerIntent):
        raise TypeError("power cost requires current and previous PowerIntent")
    if not isinstance(cost, ResourceCostModel):
        raise TypeError("cost must be ResourceCostModel")
    quanta = (
        (intent.listen_us + cost.listen_quantum_us - 1) // cost.listen_quantum_us
        if intent.listen_us else 0
    )
    return (
        int(intent.sense) * cost.battery_per_sensing_op
        + cost.compute_units(intent.compute_tier) * cost.battery_per_compute_unit
        + int(intent.radio_on) * cost.battery_per_radio_wakeup
        + quanta * cost.battery_per_listen_quantum
        + int(intent != previous) * cost.battery_per_mode_switch
    )


def affordable_power_intent(
    role: DirectNodeRole,
    context: PreSenseContext,
    contract: SpatialSketchContract,
    *,
    previous_requested_intent: PowerIntent,
) -> PowerIntent:
    """Return the exact desired request, or a fully-priced sleep fallback."""

    observation, mask = context.observation, context.action_mask
    if observation.node_id != role.node_id or observation.phase != "pre_sense":
        raise ValueError("power intent requires this node's pre-sense cut")
    due = probe_due(role, observation.step, contract)
    wants_sense = role.sink or role.reporter or due
    tier = "rich" if role.sink else "tiny"
    sense = wants_sense and mask.can_sense and tier in mask.compute_tiers
    compute = tier if sense else "none"
    wants_radio = role.sink or role.reporter or role.relay or due
    radio = wants_radio and mask.can_radio
    listen = min(contract.protocol.listen_window_us, mask.max_listen_us) if radio else 0
    relay = role.relay and radio and listen > 0 and mask.can_relay
    desired = (
        PowerIntent(
            sleep=False,
            sense=sense,
            compute_tier=compute,
            radio_on=radio,
            listen_us=listen,
            relay_ready=relay,
            hop_limit=min(contract.protocol.max_hops, mask.max_hops) if radio else 0,
        )
        if sense or radio or compute != "none" else PowerIntent.sleeping()
    )
    if power_intent_battery_cost(
        desired, previous_requested_intent, contract.resource_cost
    ) <= observation.battery_units:
        return desired
    sleeping = PowerIntent.sleeping()
    if (
        not mask.can_sleep
        or power_intent_battery_cost(
            sleeping, previous_requested_intent, contract.resource_cost
        ) > observation.battery_units
    ):
        raise ValueError("desired intent and sleeping fallback exceed battery")
    return sleeping


def fast_decision_for(
    *,
    mode: DirectMode,
    role: DirectNodeRole,
    state: DirectNodeState,
    context: PostSenseContext,
    runtime: SpatialRolloutRuntime,
    contract: SpatialSketchContract,
    candidate: DirectCandidateContract | None,
    legal_status: LegalAttemptStatus | None,
) -> FastDecision:
    observation, mask = context.observation, context.action_mask
    if observation.node_id != role.node_id or observation.phase != "post_sense":
        raise ValueError("fast decision requires this node's post-sense cut")
    if role.sink:
        return FastDecision.silent()
    sample = observation.current_sample_q7
    scheduled = role.reporter or probe_due(role, observation.step, contract)
    if mode == "legal_local_delta_age_same_cut" and sample is not None:
        if legal_status is None or legal_status.node_id != role.node_id:
            raise ValueError("legal mode requires this node's attempt status")
        scheduled = legal_current_trigger(
            sample_q7=sample,
            prior_attempt_q7=state.legal_last_attempt_q7,
            step=observation.step,
            status=legal_status,
            delta_q7=contract.direct_screen.legal_current_delta_q7,
            refresh_age_steps=contract.direct_screen.legal_refresh_age_steps,
            minimum_gap_steps=contract.direct_screen.legal_minimum_attempt_gap_steps,
            attempt_cap=contract.direct_screen.legal_attempt_cap,
        )
    if not scheduled or sample is None or not mask.can_transmit:
        return FastDecision.silent()
    depth = runtime.tree.depths[role.node_id]
    if depth < 1 or depth > context.intent.hop_limit or depth > mask.max_hops:
        return FastDecision.silent()
    if mode == "spatial_candidate":
        if candidate is None or runtime.codec is None or runtime.decoder is None:
            raise ValueError("candidate mode requires its fixed codec and decoder")
        frame = runtime.codec.local_frame(
            node=role.node_id,
            source_step=observation.step,
            source_depth=depth,
            reset_epoch=0,
            contribution_age=0,
            components=runtime.decoder.local_components(role.node_id, sample),
        )
        payload = runtime.codec.encode(frame)
    else:
        if candidate is not None:
            raise ValueError("scalar controls cannot carry a spatial candidate")
        payload = bytes((sample & 0xFF,))
    if len(payload) > mask.max_payload_bytes:
        return FastDecision.silent()
    return FastDecision(
        payload=payload,
        destination=contract.protocol.sink_node,
        semantic_slot=role.node_id,
        packet_class="task",
        hop_limit=depth,
    )


__all__ = [
    "DIRECT_MODES", "DirectMode", "DirectNodeRole", "DirectNodeState",
    "affordable_power_intent", "fast_decision_for", "periodic_reporter",
    "power_intent_battery_cost", "probe_due", "resource_state_for_role",
    "role_for_epoch",
]
