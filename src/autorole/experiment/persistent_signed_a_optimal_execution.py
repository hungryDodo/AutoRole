"""Fully paid scalar rollout for the public A-optimal reporter table."""

from __future__ import annotations

from dataclasses import dataclass, replace
import weakref

from autorole.experiment.persistent_signed_a_optimal_contract import (
    SAME_TRACE_ARM,
    PublicAOptimalKernelContract,
    require_loaded_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_schedule import (
    AOptimalReporterSchedule,
    build_a_optimal_schedule,
)
from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    build_kernel_geometry,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_kernel_episode,
    build_public_kernel_world,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import SeedCase
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    ReleasedSpatialEvaluation,
    SealedSpatialEvaluator,
    SpatialRolloutRuntime,
    require_issued_spatial_evaluation,
)
from autorole.experiment.persistent_signed_spatial_sketch_policy import (
    DirectNodeRole,
    DirectNodeState,
    power_intent_battery_cost,
)
from autorole.sim.episode_types import (
    FastDecision,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class AOptimalTraceRelease:
    """One official candidate trace plus its public reporter table."""

    case_id: str
    contract_config_sha256: str
    schedule: AOptimalReporterSchedule
    released: ReleasedSpatialEvaluation

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or len(self.contract_config_sha256) != 64
            or not isinstance(self.schedule, AOptimalReporterSchedule)
            or not isinstance(self.released, ReleasedSpatialEvaluation)
        ):
            raise ValueError("A-optimal trace release has an invalid identity")


_ISSUED_TRACES: weakref.WeakSet[AOptimalTraceRelease] = weakref.WeakSet()


def require_issued_a_optimal_trace(value: object) -> AOptimalTraceRelease:
    if not isinstance(value, AOptimalTraceRelease) or value not in _ISSUED_TRACES:
        raise TypeError("A-optimal scoring requires an official trace capability")
    return value


def a_optimal_role(
    runtime: SpatialRolloutRuntime,
    schedule: AOptimalReporterSchedule,
    *,
    node: int,
    epoch: int,
) -> DirectNodeRole:
    if not isinstance(runtime, SpatialRolloutRuntime):
        raise TypeError("role construction requires SpatialRolloutRuntime")
    if schedule.spec.node_count != runtime.node_count:
        raise ValueError("schedule and runtime node counts differ")
    if type(node) is not int or not 0 <= node < runtime.node_count:
        raise ValueError("node is outside the runtime")
    sink = node == 0
    return DirectNodeRole(
        node_id=node,
        epoch=epoch,
        sink=sink,
        reporter=False if sink else schedule.is_reporter(node, epoch),
        relay=bool(runtime.tree.children_of(node)) and not sink,
    )


def a_optimal_resource_state(
    role: DirectNodeRole, contract: PublicAOptimalKernelContract
) -> ResourceState:
    if not isinstance(role, DirectNodeRole):
        raise TypeError("resource state requires DirectNodeRole")
    require_loaded_a_optimal_contract(contract)
    cadence = contract.schedule_spec.cadence_steps
    payload = contract.protocol.payload_bytes
    if role.sink:
        return ResourceState(
            sensing_budget=cadence,
            compute_budget_units=(
                cadence * contract.protocol.sink_decoder_logical_compute_units
            ),
            listen_budget_us=cadence * contract.protocol.listen_window_us,
            tx_budget_bytes=0,
            relay_budget_logical_byte_hops=0,
            max_payload_bytes=0,
            max_hops=contract.protocol.max_hops,
        )
    source_steps = cadence if role.reporter else 0
    origin_budget = source_steps * payload
    relay_budget = (
        (contract.protocol.node_count - 1) * cadence * payload
        if role.relay
        else 0
    )
    radio_steps = cadence if role.reporter or role.relay else 0
    tx_budget = origin_budget + relay_budget
    return ResourceState(
        sensing_budget=source_steps,
        compute_budget_units=(
            source_steps * contract.resource_cost.tiny_compute_units
            + relay_budget
            * contract.resource_cost.relay_compute_units_per_logical_byte_hop
        ),
        listen_budget_us=radio_steps * contract.protocol.listen_window_us,
        tx_budget_bytes=tx_budget,
        relay_budget_logical_byte_hops=relay_budget,
        max_payload_bytes=payload if tx_budget else 0,
        max_hops=contract.protocol.max_hops if radio_steps else 0,
    )


def a_optimal_power_intent(
    role: DirectNodeRole,
    context: PreSenseContext,
    contract: PublicAOptimalKernelContract,
    *,
    previous_requested_intent: PowerIntent,
) -> PowerIntent:
    require_loaded_a_optimal_contract(contract)
    observation, mask = context.observation, context.action_mask
    if observation.node_id != role.node_id or observation.phase != "pre_sense":
        raise ValueError("power intent requires this node's pre-sense context")
    wants_sense = role.sink or role.reporter
    tier = "rich" if role.sink else "tiny"
    sense = wants_sense and mask.can_sense and tier in mask.compute_tiers
    compute = tier if sense else "none"
    wants_radio = role.sink or role.reporter or role.relay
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
            hop_limit=(
                min(contract.protocol.max_hops, mask.max_hops) if radio else 0
            ),
        )
        if sense or radio or compute != "none"
        else PowerIntent.sleeping()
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
        )
        > observation.battery_units
    ):
        raise ValueError("desired A-optimal intent and sleep exceed battery")
    return sleeping


def a_optimal_fast_decision(
    role: DirectNodeRole,
    context: PostSenseContext,
    runtime: SpatialRolloutRuntime,
    contract: PublicAOptimalKernelContract,
) -> FastDecision:
    require_loaded_a_optimal_contract(contract)
    observation, mask = context.observation, context.action_mask
    if observation.node_id != role.node_id or observation.phase != "post_sense":
        raise ValueError("fast decision requires this node's post-sense context")
    sample = observation.current_sample_q7
    if role.sink or not role.reporter or sample is None or not mask.can_transmit:
        return FastDecision.silent()
    depth = runtime.tree.depths[role.node_id]
    if depth < 1 or depth > context.intent.hop_limit or depth > mask.max_hops:
        return FastDecision.silent()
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


def _rollout(
    contract: PublicAOptimalKernelContract,
    runtime: SpatialRolloutRuntime,
    evaluator: SealedSpatialEvaluator,
    schedule: AOptimalReporterSchedule,
    *,
    node_order: tuple[int, ...] | None,
) -> ReleasedSpatialEvaluation:
    runtime.require_contract(contract.config_sha256)
    evaluator.require_contract(contract.config_sha256)
    evaluator.require_policy(
        arm_name=SAME_TRACE_ARM,
        candidate=None,
        static_reporters=None,
    )
    order = tuple(range(runtime.node_count)) if node_order is None else tuple(node_order)
    if len(order) != runtime.node_count or set(order) != set(range(runtime.node_count)):
        raise ValueError("node_order must be one complete permutation")
    states = [DirectNodeState.initial(node) for node in range(runtime.node_count)]
    roles: list[DirectNodeRole | None] = [None] * runtime.node_count
    cadence = contract.schedule_spec.cadence_steps
    while runtime.phase != "complete":
        step = runtime.step
        if step % cadence == 0:
            epoch = step // cadence
            for node in order:
                roles[node] = a_optimal_role(
                    runtime, schedule, node=node, epoch=epoch
                )
            runtime.set_resource_states(
                tuple(
                    a_optimal_resource_state(role, contract)
                    for role in roles
                    if role is not None
                ),
                effective_step=step,
            )
        pre = runtime.begin_step()
        for node in order:
            states[node] = states[node].consume_pre(pre[node])
        intents = tuple(
            a_optimal_power_intent(
                roles[node],  # type: ignore[arg-type]
                pre[node],
                contract,
                previous_requested_intent=states[node].previous_requested_intent,
            )
            for node in range(runtime.node_count)
        )
        post = runtime.commit_power_intents(intents)
        for node, intent in enumerate(intents):
            states[node] = replace(states[node], previous_requested_intent=intent)
        for node in order:
            states[node] = states[node].consume_post(post[node])
        decisions = tuple(
            a_optimal_fast_decision(
                roles[node],  # type: ignore[arg-type]
                post[node],
                runtime,
                contract,
            )
            for node in range(runtime.node_count)
        )
        receipt = runtime.commit_fast_decisions(decisions)
        if receipt.step != step or receipt.next_step != step + 1:
            raise RuntimeError("A-optimal trace receipt is not consecutive")
    return evaluator.release_after_complete()


def execute_a_optimal_trace(
    contract: PublicAOptimalKernelContract,
    case: SeedCase,
    *,
    node_order: tuple[int, ...] | None = None,
) -> AOptimalTraceRelease:
    """Execute one frozen screen case; no fit/fresh/admission path exists."""

    require_loaded_a_optimal_contract(contract)
    contract.require_screen_authority()
    if not any(case is row for row in contract.screen_cases):
        raise ValueError("A-optimal execution accepts only frozen screen cases")
    world, _graph, tree, roster = build_public_kernel_world(contract, case)
    if roster != "tune":
        raise RuntimeError("A-optimal screen case has the wrong roster")
    geometry = build_kernel_geometry(contract, contract.candidates[0], world)
    schedule = build_a_optimal_schedule(geometry, contract.schedule_spec)
    runtime, evaluator = build_kernel_episode(
        contract, case, arm_name=SAME_TRACE_ARM
    )
    if runtime.tree.tree_sha256 != tree.tree_sha256:
        raise RuntimeError("public and materialized A-optimal trees differ")
    released = _rollout(
        contract,
        runtime,
        evaluator,
        schedule,
        node_order=node_order,
    )
    released = require_issued_spatial_evaluation(released)
    result = AOptimalTraceRelease(
        case_id=case.case_id,
        contract_config_sha256=contract.config_sha256,
        schedule=schedule,
        released=released,
    )
    _ISSUED_TRACES.add(result)
    return result


__all__ = [
    "AOptimalTraceRelease",
    "a_optimal_fast_decision",
    "a_optimal_power_intent",
    "a_optimal_resource_state",
    "a_optimal_role",
    "execute_a_optimal_trace",
    "require_issued_a_optimal_trace",
]
