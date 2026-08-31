"""Paid node-local execution for the direct spatial-sketch tune screen."""

from __future__ import annotations

from dataclasses import dataclass, replace

from autorole.experiment.persistent_signed_legal_control import (
    LegalAttemptRegulator,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    DirectCandidateContract,
    SeedCase,
    SpatialSketchContract,
    require_loaded_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    ReleasedSpatialEvaluation,
    SealedSpatialEvaluator,
    SpatialRolloutRuntime,
)
from autorole.experiment.persistent_signed_spatial_sketch_evaluation import (
    SpatialArmResult,
    evaluate_spatial_arm,
)
from autorole.experiment.persistent_signed_spatial_sketch_runtime import build_spatial_episode
from autorole.experiment.persistent_signed_spatial_sketch_policy import (
    DIRECT_MODES,
    DirectMode,
    DirectNodeRole,
    DirectNodeState,
    affordable_power_intent,
    fast_decision_for,
    resource_state_for_role,
    role_for_epoch,
)


CONTROL_MODES: tuple[DirectMode, ...] = (
    "matched_direct_same_cut",
    "fit_grid_static_reporters_same_cut",
    "periodic_round_robin_same_cut",
    "legal_local_delta_age_same_cut",
)
DIRECT_ARM_NAME = "selected_spatial_sketch_direct_same_cut"


@dataclass(frozen=True)
class EngineeringDirectSmoke:
    case_id: str
    mode: DirectMode
    candidate_name: str | None
    completed_steps: int
    scientific_evidence: bool = False
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.mode not in DIRECT_MODES
            or self.completed_steps != 64
            or self.scientific_evidence
            or self.admission_eligible
        ):
            raise ValueError("engineering smoke is not one complete ineligible episode")


def _validate_execution_request(
    contract: SpatialSketchContract,
    runtime: SpatialRolloutRuntime,
    evaluator: SealedSpatialEvaluator,
    *,
    mode: DirectMode,
    candidate: DirectCandidateContract | None,
    static_reporters: tuple[int, ...] | None,
    scientific: bool,
) -> None:
    require_loaded_spatial_sketch_contract(contract)
    if scientific:
        contract.require_tune_screen_authority()
    runtime.require_contract(contract.config_sha256)
    evaluator.require_contract(contract.config_sha256)
    if mode not in DIRECT_MODES:
        raise ValueError("mode is outside the frozen direct-screen roster")
    if mode == "spatial_candidate":
        if candidate is None or not any(
            candidate is row for row in contract.direct_candidates
        ):
            raise ValueError("candidate mode requires one frozen candidate object")
    elif candidate is not None:
        raise ValueError("control modes cannot carry a spatial candidate")
    if mode == "fit_grid_static_reporters_same_cut":
        if static_reporters not in contract.direct_screen.static_candidate_reporters:
            raise ValueError("static mode requires one frozen reporter set")
    elif static_reporters is not None:
        raise ValueError("only static mode accepts a reporter set")
    evaluator.require_policy(
        arm_name=(
            DIRECT_ARM_NAME
            if mode == "spatial_candidate" else mode
        ),
        candidate=candidate,
        static_reporters=static_reporters,
    )


def _payload_bytes(
    contract: SpatialSketchContract,
    candidate: DirectCandidateContract | None,
) -> int:
    return (
        contract.direct_screen.control_payload_bytes
        if candidate is None else candidate.wire_payload_bytes
    )


def _execute_direct_rollout(
    contract: SpatialSketchContract,
    runtime: SpatialRolloutRuntime,
    evaluator: SealedSpatialEvaluator,
    *,
    mode: DirectMode,
    candidate: DirectCandidateContract | None = None,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
    scientific: bool,
) -> ReleasedSpatialEvaluation | None:
    """Execute one whole arm; no callback can receive the episode or truth tapes."""

    _validate_execution_request(
        contract, runtime, evaluator, mode=mode, candidate=candidate,
        static_reporters=static_reporters, scientific=scientific,
    )
    order = tuple(range(runtime.node_count)) if node_order is None else tuple(node_order)
    if len(order) != runtime.node_count or set(order) != set(range(runtime.node_count)):
        raise ValueError("node_order must be one complete node permutation")
    states = [DirectNodeState.initial(node) for node in range(runtime.node_count)]
    roles: list[DirectNodeRole | None] = [None] * runtime.node_count
    legal = LegalAttemptRegulator(runtime.node_count)
    payload_bytes = _payload_bytes(contract, candidate)
    cadence = contract.direct_screen.cadence_steps
    while runtime.phase != "complete":
        step = runtime.step
        if step % cadence == 0:
            epoch = step // cadence
            for node in order:
                roles[node] = role_for_epoch(
                    states[node], epoch=epoch, mode=mode, runtime=runtime,
                    contract=contract, static_reporters=static_reporters,
                )
            runtime.set_resource_states(
                tuple(
                    resource_state_for_role(role, contract, payload_bytes=payload_bytes)
                    for role in roles
                    if role is not None
                ),
                effective_step=step,
            )
        pre = runtime.begin_step()
        for node in order:
            prior = states[node]
            states[node] = prior.consume_pre(pre[node])
            if pre[node].observation.local_reset and step > 0:
                roles[node] = role_for_epoch(
                    states[node], epoch=step // cadence, mode=mode, runtime=runtime,
                    contract=contract, static_reporters=static_reporters,
                )
        intents = tuple(
            affordable_power_intent(
                roles[node], pre[node], contract,  # type: ignore[arg-type]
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
            fast_decision_for(
                mode=mode,
                role=roles[node],  # type: ignore[arg-type]
                state=states[node],
                context=post[node],
                runtime=runtime,
                contract=contract,
                candidate=candidate,
                legal_status=(
                    legal.status(node)
                    if mode == "legal_local_delta_age_same_cut" else None
                ),
            )
            for node in range(runtime.node_count)
        )
        receipt = runtime.commit_fast_decisions(decisions)
        if mode == "legal_local_delta_age_same_cut":
            for node, decision in enumerate(decisions):
                if not decision.transmit:
                    continue
                sample = post[node].observation.current_sample_q7
                if sample is None:
                    raise RuntimeError("legal attempt lacks its paid current sample")
                legal.record(
                    node,
                    step,
                    gap=contract.direct_screen.legal_minimum_attempt_gap_steps,
                    cap=contract.direct_screen.legal_attempt_cap,
                )
                states[node] = replace(states[node], legal_last_attempt_q7=sample)
        if receipt.step != step or receipt.next_step != step + 1:
            raise RuntimeError("causal episode receipt is not consecutive")
    return evaluator.release_after_complete() if scientific else None


def _execute_scientific_direct_episode(
    contract: SpatialSketchContract,
    runtime: SpatialRolloutRuntime,
    evaluator: SealedSpatialEvaluator,
    *,
    mode: DirectMode,
    candidate: DirectCandidateContract | None = None,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
) -> ReleasedSpatialEvaluation:
    released = _execute_direct_rollout(
        contract,
        runtime,
        evaluator,
        mode=mode,
        candidate=candidate,
        static_reporters=static_reporters,
        node_order=node_order,
        scientific=True,
    )
    assert isinstance(released, ReleasedSpatialEvaluation)
    return released


def execute_direct_case(
    contract: SpatialSketchContract,
    case: SeedCase,
    *,
    mode: DirectMode,
    candidate: DirectCandidateContract | None = None,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
) -> SpatialArmResult:
    contract.require_tune_screen_authority()
    if not any(
        case is row for row in contract.fit_cases + contract.tune_cases
    ):
        raise ValueError("direct tune execution accepts only fit/tune cases")
    arm_name = (
        DIRECT_ARM_NAME
        if mode == "spatial_candidate" else mode
    )
    runtime, evaluator = build_spatial_episode(
        contract, case, arm_name=arm_name, candidate=candidate,
        static_reporters=static_reporters,
    )
    released = _execute_scientific_direct_episode(
        contract, runtime, evaluator, mode=mode, candidate=candidate,
        static_reporters=static_reporters, node_order=node_order,
    )
    return evaluate_spatial_arm(contract, released)


def execute_engineering_direct_case(
    contract: SpatialSketchContract,
    case: SeedCase,
    *,
    mode: DirectMode,
    candidate: DirectCandidateContract | None = None,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
) -> EngineeringDirectSmoke:
    """Exercise all causal cuts without releasing or scoring evaluator truth."""

    require_loaded_spatial_sketch_contract(contract)
    arm_name = DIRECT_ARM_NAME if mode == "spatial_candidate" else mode
    runtime, evaluator = build_spatial_episode(
        contract,
        case,
        arm_name=arm_name,
        candidate=candidate,
        static_reporters=static_reporters,
    )
    released = _execute_direct_rollout(
        contract,
        runtime,
        evaluator,
        mode=mode,
        candidate=candidate,
        static_reporters=static_reporters,
        node_order=node_order,
        scientific=False,
    )
    if released is not None or runtime.phase != "complete":
        raise RuntimeError("engineering rollout released truth or remained incomplete")
    return EngineeringDirectSmoke(
        case_id=case.case_id,
        mode=mode,
        candidate_name=None if candidate is None else candidate.name,
        completed_steps=runtime.steps,
    )


__all__ = [
    "CONTROL_MODES", "EngineeringDirectSmoke", "execute_direct_case",
    "execute_engineering_direct_case",
]
