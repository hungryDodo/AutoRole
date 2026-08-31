"""Paid node-local rollout and bounded train-only experiment execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import inspect
import json
from typing import Callable

from autorole.experiment.persistent_signed_headroom_contract import SignedHeadroomContract
from autorole.experiment.persistent_signed_headroom_episode import (
    SealedSignedEvaluator,
    SignedRolloutRuntime,
    build_signed_episode,
)
from autorole.experiment.persistent_signed_headroom_evaluation import (
    ArmCaseResult,
    EngineeringSmokeResult,
    evaluate_paid_arm,
    evaluate_engineering_message_replay,
    evaluate_engineering_smoke,
    evaluate_replayed_message_ablation,
)
from autorole.experiment.persistent_signed_headroom_diagnostics import (
    FutureAwareDiagnosticResult,
    PrivilegedDiagnosticResult,
    evaluate_future_aware,
    evaluate_privileged_union,
)
from autorole.experiment.persistent_signed_legal_control import (
    LegalAttemptRegulator,
)
from autorole.experiment.persistent_signed_headroom_gate import (
    evaluate_train_gate,
    select_fit_grid_static_reporters,
)
from autorole.experiment.persistent_signed_headroom_policy import (
    PAID_ARMS,
    NodePolicyInput,
    NodeRecurrentState,
    NodeRole,
    NodeRouteSlice,
    PaidArm,
    arm_includes_messages,
    consume_post_input,
    consume_pre_input,
    fast_decision_for,
    power_intent_for,
    project_node_policy_input,
    recovery_default_role,
    record_committed_power_intent,
    record_legal_attempt_value,
    resource_state_for_role,
    transition_epoch_role,
)


ActorTransition = Callable[
    [NodeRecurrentState, NodePolicyInput], NodeRecurrentState
]
ADMISSION_EXECUTION_ARMS: tuple[PaidArm, ...] = (
    "paid_h3_persistent",
    "matched_direct",
    "fit_grid_static_reporters",
    "periodic_round_robin",
    "legal_local_delta_age",
)


def default_actor_transition(
    state: NodeRecurrentState, observation: NodePolicyInput
) -> NodeRecurrentState:
    """Only callback used by retained execution; its signature has no runtime."""

    return (
        consume_pre_input(state, observation)
        if observation.phase == "pre_sense"
        else consume_post_input(state, observation)
    )


def _validate_actor_transition(callback: ActorTransition) -> None:
    if not inspect.isfunction(callback):
        raise TypeError("actor transition must be a plain function")
    if callback.__closure__:
        raise ValueError("actor transition closures are forbidden")
    signature = inspect.signature(callback)
    if len(signature.parameters) != 2:
        raise ValueError("actor transition must accept only state and one-node input")


def _route_slices(runtime: SignedRolloutRuntime) -> tuple[NodeRouteSlice, ...]:
    plan = runtime.topology
    return tuple(
        NodeRouteSlice(
            node_id=node,
            sink_node=plan.sink_node,
            path_to_sink=plan.path(node),
            relay_backbone_member=node in plan.relay_nodes,
        )
        for node in range(runtime.node_count)
    )


class SinkPredictionAccumulator:
    """Single fixed-consumer sample hold updated only at node-0 actor cuts."""

    __slots__ = ("node_count", "sink_node", "values")

    def __init__(self, node_count: int, sink_node: int) -> None:
        self.node_count = node_count
        self.sink_node = sink_node
        self.values = [0] * node_count

    def reset(self) -> None:
        """Clear all volatile decoder state at a node-0 local reset."""

        self.values = [0] * self.node_count

    def accept_pre(self, observation: NodePolicyInput) -> None:
        if observation.phase != "pre_sense" or observation.node_id != self.sink_node:
            raise ValueError("sink cache accepts only node-0 pre-sense input")
        for message in observation.messages:
            if message.packet_class != "task":
                continue
            if (
                message.available_step > observation.step
                or message.packet_step >= observation.step
                or message.receiver != self.sink_node
                or message.semantic_slot != message.sender
                or not 0 <= message.sender < self.node_count
                or len(message.payload) != 1
            ):
                raise ValueError("task mailbox row violates the frozen decoder contract")
            byte = message.payload[0]
            self.values[message.sender] = byte if byte < 128 else byte - 256

    def accept_post(self, observation: NodePolicyInput) -> None:
        if observation.phase != "post_sense" or observation.node_id != self.sink_node:
            raise ValueError("sink cache accepts only node-0 post-sense input")
        if observation.current_sample_q7 is not None:
            self.values[self.sink_node] = observation.current_sample_q7

    def frozen_values(self) -> tuple[int, ...]:
        return tuple(self.values)


@dataclass(frozen=True)
class PaidEpisodeOutput:
    result: ArmCaseResult
    message_ablation: ArmCaseResult | None
    privileged_union: PrivilegedDiagnosticResult | None
    future_aware: FutureAwareDiagnosticResult | None


@dataclass(frozen=True)
class EngineeringEpisodeOutput:
    result: EngineeringSmokeResult
    message_ablation: EngineeringSmokeResult | None


def _execute_episode(
    contract: SignedHeadroomContract,
    runtime: SignedRolloutRuntime,
    evaluator: SealedSignedEvaluator,
    *,
    arm: PaidArm,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
    include_privileged_union: bool = False,
    engineering: bool,
) -> PaidEpisodeOutput | EngineeringEpisodeOutput:
    """Execute one whole arm while every callback sees exactly one node DTO."""

    if arm not in PAID_ARMS:
        raise ValueError("only paid node-local arms may execute through this path")
    if arm == "paid_h3_no_messages":
        raise ValueError(
            "paid_h3_no_messages must replay the candidate action/transport trace"
        )
    actor_transition = default_actor_transition
    _validate_actor_transition(actor_transition)
    runtime.require_contract_config(contract.config_sha256)
    evaluator.require_contract_config(contract.config_sha256)
    protocol = contract.protocol
    if runtime.node_count != protocol.node_count or runtime.steps != protocol.steps:
        raise ValueError("runtime shape differs from the frozen protocol")
    order = tuple(range(runtime.node_count)) if node_order is None else tuple(node_order)
    if set(order) != set(range(runtime.node_count)) or len(order) != runtime.node_count:
        raise ValueError("node_order must be a complete permutation")
    routes = _route_slices(runtime)
    states = [NodeRecurrentState.initial(node) for node in range(runtime.node_count)]
    roles: list[NodeRole | None] = [None] * runtime.node_count
    cache = SinkPredictionAccumulator(runtime.node_count, protocol.sink_node)
    legal_regulator = LegalAttemptRegulator(runtime.node_count)
    replay_messages = arm == "paid_h3_persistent"
    masked_cache = (
        SinkPredictionAccumulator(runtime.node_count, protocol.sink_node)
        if replay_messages else None
    )
    include_messages = arm_includes_messages(arm)
    while runtime.phase != "complete":
        step = runtime.step
        if step % protocol.cadence_steps == 0:
            epoch = step // protocol.cadence_steps
            for node in order:
                states[node], roles[node] = transition_epoch_role(
                    states[node],
                    epoch=epoch,
                    arm=arm,
                    protocol=protocol,
                    route=routes[node],
                    static_reporters=static_reporters,
                )
            runtime.set_resource_states(
                tuple(
                    resource_state_for_role(role, protocol)
                    for role in roles
                    if role is not None
                ),
                effective_step=step,
            )
        pre = runtime.begin_step()
        pre_inputs: list[NodePolicyInput | None] = [None] * runtime.node_count
        for node in order:
            observation = project_node_policy_input(
                pre[node], include_messages=include_messages
            )
            updated = actor_transition(states[node], observation)
            if not isinstance(updated, NodeRecurrentState) or updated.node_id != node:
                raise ValueError("actor transition must return this node's recurrent state")
            states[node] = updated
            pre_inputs[node] = observation
            if observation.local_reset and step > 0:
                roles[node] = recovery_default_role(
                    node=node,
                    epoch=step // protocol.cadence_steps,
                    arm=arm,
                    protocol=protocol,
                    route=routes[node],
                )
        sink_pre = pre_inputs[protocol.sink_node]
        assert isinstance(sink_pre, NodePolicyInput)
        # Recovery reset is a distinct local event and must clear the decoder
        # even when this step later cannot issue due to resource/fault state.
        if sink_pre.local_reset:
            cache.reset()
            if masked_cache is not None:
                masked_cache.reset()
        intents = tuple(
            power_intent_for(
                roles[node], pre_inputs[node], protocol,  # type: ignore[arg-type]
                previous_requested_intent=(
                    states[node].previous_requested_intent
                ),
                cost_model=contract.resource_cost,
            )
            for node in range(runtime.node_count)
        )
        post = runtime.commit_power_intents(intents)
        for node, intent in enumerate(intents):
            states[node] = record_committed_power_intent(states[node], intent)
        post_inputs: list[NodePolicyInput | None] = [None] * runtime.node_count
        for node in order:
            observation = project_node_policy_input(
                post[node], include_messages=include_messages
            )
            updated = actor_transition(states[node], observation)
            if not isinstance(updated, NodeRecurrentState) or updated.node_id != node:
                raise ValueError("actor transition must return this node's recurrent state")
            states[node] = updated
            post_inputs[node] = observation
        sink_post = project_node_policy_input(
            post[protocol.sink_node], include_messages=include_messages
        )
        if runtime.consumer_issue_available:
            cache.accept_pre(sink_pre)
            cache.accept_post(sink_post)
            runtime.freeze_prediction(cache.frozen_values())
            if masked_cache is not None:
                masked_cache.accept_pre(replace(sink_pre, messages=()))
                masked_cache.accept_post(sink_post)
                runtime.freeze_message_replay(masked_cache.frozen_values())
        else:
            # The evaluator-owned registry holds the last committed row.  The
            # decoder is deliberately not called while node 0 cannot issue.
            runtime.freeze_unavailable_prediction()
            if masked_cache is not None:
                runtime.freeze_unavailable_message_replay()
        decisions = tuple(
            fast_decision_for(
                roles[node], post_inputs[node], protocol, routes[node],  # type: ignore[arg-type]
                arm=arm,
                state=states[node],
                legal_status=(
                    legal_regulator.status(node)
                    if arm == "legal_local_delta_age" else None
                ),
            )
            for node in range(runtime.node_count)
        )
        receipt = runtime.commit_fast_decisions(decisions)
        if arm == "legal_local_delta_age":
            for node, decision in enumerate(decisions):
                if not decision.transmit:
                    continue
                sample = post_inputs[node].current_sample_q7  # type: ignore[union-attr]
                if sample is None:
                    raise RuntimeError("legal attempt lacks its paid current sample")
                legal_regulator.record(
                    node,
                    step,
                    gap=protocol.legal_minimum_attempt_gap_steps,
                    cap=protocol.legal_attempt_cap,
                )
                states[node] = record_legal_attempt_value(states[node], sample)
        if receipt.step != step or receipt.next_step != step + 1:
            raise RuntimeError("causal step receipt is not consecutive")
    if engineering:
        released_smoke = evaluator.release_for_engineering_smoke()
        replay_result = (
            evaluate_engineering_message_replay(
                contract.arm("paid_h3_no_messages"),
                released_smoke,
            )
            if released_smoke.message_replay_predictions is not None else None
        )
        return EngineeringEpisodeOutput(
            evaluate_engineering_smoke(contract.arm(arm), released_smoke),
            replay_result,
        )
    released = evaluator.release_after_complete()
    result = evaluate_paid_arm(contract, contract.arm(arm), released)
    diagnostic = (
        evaluate_privileged_union(contract, released, source_paid_arm=arm)
        if include_privileged_union else None
    )
    future = (
        evaluate_future_aware(contract, released)
        if include_privileged_union else None
    )
    replay_result = (
        evaluate_replayed_message_ablation(contract, released)
        if released.message_replay_predictions is not None else None
    )
    return PaidEpisodeOutput(
        result=result,
        message_ablation=replay_result,
        privileged_union=diagnostic,
        future_aware=future,
    )


def execute_paid_episode(
    contract: SignedHeadroomContract,
    runtime: SignedRolloutRuntime,
    evaluator: SealedSignedEvaluator,
    *,
    arm: PaidArm,
    static_reporters: tuple[int, ...] | None = None,
    actor_transition: ActorTransition = default_actor_transition,
    node_order: tuple[int, ...] | None = None,
    include_privileged_union: bool = False,
) -> PaidEpisodeOutput:
    contract.require_actual_authority()
    if actor_transition is not default_actor_transition:
        raise ValueError(
            "scored execution fixes actor_transition to default_actor_transition"
        )
    result = _execute_episode(
        contract,
        runtime,
        evaluator,
        arm=arm,
        static_reporters=static_reporters,
        node_order=node_order,
        include_privileged_union=include_privileged_union,
        engineering=False,
    )
    assert isinstance(result, PaidEpisodeOutput)
    return result


def execute_engineering_smoke(
    contract: SignedHeadroomContract,
    runtime: SignedRolloutRuntime,
    evaluator: SealedSignedEvaluator,
    *,
    arm: PaidArm,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
) -> EngineeringEpisodeOutput:
    result = _execute_episode(
        contract,
        runtime,
        evaluator,
        arm=arm,
        static_reporters=static_reporters,
        node_order=node_order,
        include_privileged_union=False,
        engineering=True,
    )
    assert isinstance(result, EngineeringEpisodeOutput)
    return result


def _execute_case(
    contract: SignedHeadroomContract,
    case,
    arm: PaidArm,
    *,
    static_reporters: tuple[int, ...] | None = None,
    union: bool = False,
) -> PaidEpisodeOutput:
    runtime, evaluator = build_signed_episode(contract, case)
    return execute_paid_episode(
        contract,
        runtime,
        evaluator,
        arm=arm,
        static_reporters=static_reporters,
        include_privileged_union=union,
    )


def run_complete_train_experiment(
    contract: SignedHeadroomContract,
) -> dict[str, object]:
    """Fixed fit then six-case admission; never constructs a fresh roster."""

    contract.require_actual_authority()
    fit_results: dict[tuple[int, ...], tuple[ArmCaseResult, ...]] = {}
    for reporters in contract.protocol.static_candidate_reporters:
        fit_results[reporters] = tuple(
            _execute_case(
                contract,
                case,
                "fit_grid_static_reporters",
                static_reporters=reporters,
            ).result
            for case in contract.fit_cases
        )
    selected_static = select_fit_grid_static_reporters(contract, fit_results)
    admission_results = []
    diagnostics = []
    for case in contract.admission_cases:
        for arm in ADMISSION_EXECUTION_ARMS:
            output = _execute_case(
                contract,
                case,
                arm,
                static_reporters=(
                    selected_static if arm == "fit_grid_static_reporters" else None
                ),
                union=arm == "paid_h3_persistent",
            )
            admission_results.append(output.result)
            if output.message_ablation is not None:
                admission_results.append(output.message_ablation)
            if output.privileged_union is not None:
                diagnostics.append(output.privileged_union)
            if output.future_aware is not None:
                diagnostics.append(output.future_aware)
    gate = evaluate_train_gate(contract, tuple(admission_results))
    document = {
        "schema": "autorole.persistent-signed-paid-h3-train-result.v1",
        "scope": "train_only_no_fresh_evaluation",
        "learner_used": False,
        "hardware_used": False,
        "contract": contract.manifest(),
        "fit": {
            "case_ids": [case.case_id for case in contract.fit_cases],
            "selection_scope": "five_predeclared_grid_sets_on_fit_roster_only",
            "predeclared_grid_reporter_sets": [
                list(row) for row in contract.protocol.static_candidate_reporters
            ],
            "fit_selected_reporters": list(selected_static),
            "results": {
                ",".join(map(str, reporters)): [row.to_dict() for row in rows]
                for reporters, rows in fit_results.items()
            },
        },
        "admission_results": [row.to_dict() for row in admission_results],
        "ablation_sources": {
            "paid_h3_no_messages": {
                "source_arm": "paid_h3_persistent",
                "mechanism": "exact_candidate_trace_with_payload_content_hidden",
            },
            "paid_h3_no_persistence": {
                "source_arm": "matched_direct",
                "mechanism": (
                    "same_information_direct_control_result_reused_no_separate_rollout"
                ),
            },
        },
        "privileged_diagnostics": [asdict(row) for row in diagnostics],
        "gate": gate,
    }
    json.dumps(document, sort_keys=True, allow_nan=False)
    return document


__all__ = [
    "ADMISSION_EXECUTION_ARMS", "ActorTransition", "EngineeringEpisodeOutput",
    "PaidEpisodeOutput",
    "SinkPredictionAccumulator",
    "default_actor_transition",
    "execute_engineering_smoke", "execute_paid_episode",
    "run_complete_train_experiment",
]
