"""Paid scalar-message execution shared by kernel and sample-hold decoding."""

from __future__ import annotations

from dataclasses import dataclass, replace
import weakref

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    KernelFilterContract,
    SeedCase,
    require_loaded_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_legal_control import LegalAttemptRegulator
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_kernel_episode,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    ReleasedSpatialEvaluation,
    SealedSpatialEvaluator,
    SpatialRolloutRuntime,
)
from autorole.experiment.persistent_signed_spatial_sketch_policy import (
    DirectMode,
    DirectNodeRole,
    DirectNodeState,
    affordable_power_intent,
    fast_decision_for,
    resource_state_for_role,
    role_for_epoch,
)


KernelTraceMode = DirectMode


@dataclass(frozen=True)
class KernelEngineeringSmoke:
    case_id: str
    mode: str
    completed_steps: int
    scientific_evidence: bool = False
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.mode not in CONTROL_ORDER
            or self.completed_steps != 64
            or self.scientific_evidence
            or self.admission_eligible
        ):
            raise ValueError("kernel engineering smoke must remain complete/ineligible")


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class KernelTraceRelease:
    """Capability issued only after the official scalar runtime completes."""

    case_id: str
    mode: str
    contract_config_sha256: str
    released: ReleasedSpatialEvaluation

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.mode not in CONTROL_ORDER
            or len(self.contract_config_sha256) != 64
            or not isinstance(self.released, ReleasedSpatialEvaluation)
        ):
            raise ValueError("kernel trace release has an invalid identity")


_ISSUED_TRACE_RELEASES: weakref.WeakSet[KernelTraceRelease] = weakref.WeakSet()


def require_issued_kernel_trace(value: object) -> KernelTraceRelease:
    if not isinstance(value, KernelTraceRelease) or value not in _ISSUED_TRACE_RELEASES:
        raise TypeError("kernel scoring requires an official trace-release capability")
    return value


def _validate(
    contract: KernelFilterContract,
    runtime: SpatialRolloutRuntime,
    evaluator: SealedSpatialEvaluator,
    *,
    mode: KernelTraceMode,
    static_reporters: tuple[int, ...] | None,
    scientific: bool,
) -> None:
    require_loaded_kernel_filter_contract(contract)
    if mode not in CONTROL_ORDER:
        raise ValueError("kernel trace must be one frozen scalar-message control")
    if scientific:
        contract.require_tune_authority()
    if mode == "fit_grid_static_reporters_same_cut":
        if static_reporters not in contract.direct_screen.static_candidate_reporters:
            raise ValueError("static trace requires one frozen reporter set")
    elif static_reporters is not None:
        raise ValueError("only the static trace accepts reporter identities")
    runtime.require_contract(contract.config_sha256)
    evaluator.require_contract(contract.config_sha256)
    evaluator.require_policy(
        arm_name=mode,
        candidate=None,
        static_reporters=static_reporters,
    )


def _rollout(
    contract: KernelFilterContract,
    runtime: SpatialRolloutRuntime,
    evaluator: SealedSpatialEvaluator,
    *,
    mode: KernelTraceMode,
    static_reporters: tuple[int, ...] | None,
    node_order: tuple[int, ...] | None,
    scientific: bool,
) -> ReleasedSpatialEvaluation | None:
    """Run one policy using only per-node contexts and independent node state."""

    _validate(
        contract,
        runtime,
        evaluator,
        mode=mode,
        static_reporters=static_reporters,
        scientific=scientific,
    )
    order = tuple(range(runtime.node_count)) if node_order is None else tuple(node_order)
    if len(order) != runtime.node_count or set(order) != set(range(runtime.node_count)):
        raise ValueError("node_order must be one complete node permutation")
    states = [DirectNodeState.initial(node) for node in range(runtime.node_count)]
    roles: list[DirectNodeRole | None] = [None] * runtime.node_count
    legal = LegalAttemptRegulator(runtime.node_count)
    cadence = contract.direct_screen.cadence_steps
    while runtime.phase != "complete":
        step = runtime.step
        if step % cadence == 0:
            epoch = step // cadence
            for node in order:
                roles[node] = role_for_epoch(
                    states[node],
                    epoch=epoch,
                    mode=mode,
                    runtime=runtime,
                    contract=contract,  # type: ignore[arg-type]
                    static_reporters=static_reporters,
                )
            runtime.set_resource_states(
                tuple(
                    resource_state_for_role(
                        role,
                        contract,  # type: ignore[arg-type]
                        payload_bytes=contract.protocol.payload_bytes,
                    )
                    for role in roles
                    if role is not None
                ),
                effective_step=step,
            )
        pre = runtime.begin_step()
        for node in order:
            states[node] = states[node].consume_pre(pre[node])
            if pre[node].observation.local_reset and step > 0:
                roles[node] = role_for_epoch(
                    states[node],
                    epoch=step // cadence,
                    mode=mode,
                    runtime=runtime,
                    contract=contract,  # type: ignore[arg-type]
                    static_reporters=static_reporters,
                )
        intents = tuple(
            affordable_power_intent(
                roles[node],  # type: ignore[arg-type]
                pre[node],
                contract,  # type: ignore[arg-type]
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
                contract=contract,  # type: ignore[arg-type]
                candidate=None,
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
            raise RuntimeError("kernel trace receipt is not consecutive")
    return evaluator.release_after_complete() if scientific else None


def execute_kernel_trace(
    contract: KernelFilterContract,
    case: SeedCase,
    *,
    mode: KernelTraceMode,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
) -> KernelTraceRelease:
    """Execute one fit/tune trace and return its single sealed release."""

    contract.require_tune_authority()
    if not any(case is row for row in contract.fit_cases + contract.tune_cases):
        raise ValueError("kernel tune execution accepts only fit/tune cases")
    runtime, evaluator = build_kernel_episode(
        contract,
        case,
        arm_name=mode,
        static_reporters=static_reporters,
    )
    released = _rollout(
        contract,
        runtime,
        evaluator,
        mode=mode,
        static_reporters=static_reporters,
        node_order=node_order,
        scientific=True,
    )
    assert isinstance(released, ReleasedSpatialEvaluation)
    result = KernelTraceRelease(
        case_id=case.case_id,
        mode=mode,
        contract_config_sha256=contract.config_sha256,
        released=released,
    )
    _ISSUED_TRACE_RELEASES.add(result)
    return result


def execute_kernel_engineering_smoke(
    contract: KernelFilterContract,
    case: SeedCase,
    *,
    mode: KernelTraceMode,
    static_reporters: tuple[int, ...] | None = None,
    node_order: tuple[int, ...] | None = None,
) -> KernelEngineeringSmoke:
    """Exercise causal cuts under pending authority without releasing truth."""

    require_loaded_kernel_filter_contract(contract)
    runtime, evaluator = build_kernel_episode(
        contract,
        case,
        arm_name=mode,
        static_reporters=static_reporters,
    )
    released = _rollout(
        contract,
        runtime,
        evaluator,
        mode=mode,
        static_reporters=static_reporters,
        node_order=node_order,
        scientific=False,
    )
    if released is not None or runtime.phase != "complete":
        raise RuntimeError("engineering kernel trace released truth or stayed incomplete")
    return KernelEngineeringSmoke(case.case_id, mode, runtime.steps)


__all__ = [
    "KernelEngineeringSmoke", "KernelTraceMode", "KernelTraceRelease",
    "execute_kernel_engineering_smoke", "execute_kernel_trace",
    "require_issued_kernel_trace",
]
