"""Executable paid-H3 event headroom arms; scientific invocation is externally gated."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

import numpy as np

from autorole.experiment.persistent_event_region_headroom import (
    EVENT_RESOURCE_COST_MODEL,
    RESULT_ARMS,
    ROLE_ACTIONS,
    TARGET_ARM,
    EventHeadroomContract,
    LocalPlannerFeature,
    TrainCase,
    apply_role_cadence,
    local_planner_feature,
)
from autorole.experiment.persistent_event_region_headroom_evaluation import (
    collect_work_accounting,
    score_event_case,
)
from autorole.experiment.persistent_event_region_headroom_dry import (
    EngineeringSmokeResult,
    dry_run_plan,
)
from autorole.experiment.persistent_event_region_headroom_gate import (
    ArmCaseResult,
    PredictionAvailability,
    TaskDenominators,
    evaluate_admission,
)
from autorole.experiment.persistent_event_region_headroom_fit import (
    FittedReference,
    fit_reference,
    validate_fitted_reference as _validate_fitted,
)
from autorole.experiment.persistent_event_region_headroom_diagnostics import (
    CausalGlobalDiagnostic,
    run_future_aware_global,
)
from autorole.experiment.persistent_event_region_headroom_episode import (
    FrozenEventPrediction,
    build_event_handles,
)
from autorole.experiment.persistent_event_region_headroom_replay import (
    PaidActionReplay,
    ReplayStep,
    action_trace_sha256,
    assert_no_message_replay_equivalence,
    transport_trace_sha256,
)
from autorole.experiment.persistent_event_region_headroom_policy import (
    LocalDeliveryHistory,
)
from autorole.sim.episode_types import (
    ActionMask, FastDecision, PowerIntent, validate_power_intent,
)


PredictionRow = FrozenEventPrediction


def _power_intent_battery_cost(intent: PowerIntent, previous: PowerIntent) -> int:
    """Price one event pre-sense request exactly like ResourceController."""

    if not isinstance(intent, PowerIntent) or not isinstance(previous, PowerIntent):
        raise TypeError("event battery pricing requires two PowerIntent values")
    costs = EVENT_RESOURCE_COST_MODEL
    listen_quanta = (
        math.ceil(intent.listen_us / costs.listen_quantum_us) if intent.listen_us else 0
    )
    return (
        int(intent.sense) * costs.battery_per_sensing_op
        + costs.compute_units(intent.compute_tier) * costs.battery_per_compute_unit
        + int(intent.radio_on) * costs.battery_per_radio_wakeup
        + listen_quanta * costs.battery_per_listen_quantum
        + int(intent != previous) * costs.battery_per_mode_switch
    )


class LocalNodeActor:
    """One node's independent mutable state; no case, tape, or peer cache is stored."""

    def __init__(
        self,
        node_id: int,
        arm: str,
        *,
        threshold_q7: int,
        static_reporters: tuple[int, ...],
        route_hops_to_sink: int,
    ) -> None:
        if arm not in RESULT_ARMS[:-1] or not 0 <= node_id < 20:
            raise ValueError("actor arm or node is outside the frozen roster")
        if route_hops_to_sink not in (0, 1, 2, 3):
            raise ValueError("actor requires a legal H<=3 route")
        self.node_id = node_id
        self.arm = arm
        self.threshold_q7 = threshold_q7
        self.static_reporters = tuple(static_reporters)
        self.route_hops_to_sink = route_hops_to_sink
        self.role: str | None = None
        self.last_sent_q7: int | None = None
        self.delivery_history = LocalDeliveryHistory(node_id)
        self._previous_requested_intent = PowerIntent.sleeping()
        self._pending_power: tuple[int, PowerIntent] | None = None

    def choose_power(
        self, feature: LocalPlannerFeature, mask: ActionMask
    ) -> PowerIntent:
        self._validate_feature(feature)
        if feature.phase != "pre_sense":
            raise ValueError("power action requires a pre-sense feature")
        if not isinstance(mask, ActionMask):
            raise TypeError("actor mask must be ActionMask")
        if feature.local_reset:
            self.role, self.last_sent_q7 = "sentinel", None
            self._previous_requested_intent = PowerIntent.sleeping()
            self._pending_power = None
        if self.arm == "legal_heuristic":
            self.delivery_history.observe_pre(feature)
        candidate = self._candidate(feature)
        persistent = self.arm == TARGET_ARM
        self.role = apply_role_cadence(
            candidate, self.role, step=feature.step, cadence_steps=8,
            persistent=persistent,
        )
        if self.role == "sleep" and mask.can_sleep:
            desired = PowerIntent.sleeping()
        else:
            sense = self.role in ("sentinel", "reporter") and mask.can_sense
            tier = "tiny" if "tiny" in mask.compute_tiers else "none"
            radio = mask.can_radio and mask.max_listen_us > 0
            listen = min(100000, mask.max_listen_us) if radio else 0
            hops = min(3, mask.max_hops) if radio else 0
            relay = (
                self.node_id != 0 and radio and listen > 0 and hops > 0
                and mask.can_relay and self.role != "sleep"
            )
            desired = (
                PowerIntent.sleeping()
                if not (sense or tier != "none" or radio)
                else PowerIntent(
                    sleep=False, sense=sense, compute_tier=tier, radio_on=radio,
                    listen_us=listen, relay_ready=relay, hop_limit=hops,
                )
            )
        return self._affordable_power(feature, mask, desired)

    def commit_power(self, step: int, intent: PowerIntent) -> None:
        """Advance requested-intent history only after the all-node power cut."""

        if type(step) is not int or step < 0 or not isinstance(intent, PowerIntent):
            raise TypeError("committed power requires a step and PowerIntent")
        if self._pending_power != (step, intent):
            raise ValueError("committed power does not match this actor's pending intent")
        self._previous_requested_intent = intent
        self._pending_power = None

    def choose_fast(
        self,
        feature: LocalPlannerFeature,
        mask: ActionMask,
        intent: PowerIntent,
    ) -> FastDecision:
        self._validate_feature(feature)
        if feature.phase != "post_sense":
            raise ValueError("fast action requires a post-sense feature")
        sample = feature.current_sample_q7
        should_send = self.role == "reporter"
        if self.arm != "legal_heuristic" and self.role == "sentinel" and sample is not None:
            should_send = sample >= self.threshold_q7 or (
                self.last_sent_q7 is not None
                and abs(sample - self.last_sent_q7) >= 16
            )
        if (
            self.node_id == 0 or sample is None or not should_send
            or not intent.radio_on or not mask.can_transmit
            or mask.max_payload_bytes < 4
            or self.route_hops_to_sink < 1
            or self.route_hops_to_sink > min(intent.hop_limit, mask.max_hops)
        ):
            return FastDecision.silent()
        return FastDecision(
            payload=bytes((1, self.node_id, sample & 0xFF, 0)), destination=0,
            semantic_slot=self.node_id, packet_class="task",
            hop_limit=self.route_hops_to_sink,
        )

    def commit_fast(self, step: int, decision: FastDecision) -> None:
        """Advance local send history only after the episode accepted the batch."""

        if not isinstance(decision, FastDecision):
            raise TypeError("committed fast action must be FastDecision")
        if decision.transmit:
            assert decision.payload is not None
            encoded = int(decision.payload[2])
            self.last_sent_q7 = encoded if encoded < 128 else encoded - 256
        if self.arm == "legal_heuristic":
            self.delivery_history.note_fast_decision(step, decision)

    def _candidate(self, feature: LocalPlannerFeature) -> str:
        if feature.battery_units < 16:
            return "sleep"
        if self.arm == "train_best_static":
            return "reporter" if self.node_id in self.static_reporters else "relay"
        if self.arm == "periodic":
            return "reporter" if (feature.step + self.node_id) % 4 == 0 else "relay"
        previous = feature.previous_sample_q7
        negative_ack = any(not row.acknowledged for row in feature.hop_feedback)
        if self.arm == "legal_heuristic":
            if self.node_id != 0 and self.delivery_history.should_report(
                previous, self.threshold_q7,
            ):
                return "reporter"
            return "sentinel"
        if previous is not None and previous >= self.threshold_q7:
            return "reporter"
        if negative_ack:
            return "relay"
        return "sentinel" if (feature.step + self.node_id) % 3 == 0 else "relay"

    def _affordable_power(
        self, feature: LocalPlannerFeature, mask: ActionMask, desired: PowerIntent,
    ) -> PowerIntent:
        validate_power_intent(desired, mask)
        chosen = desired
        if _power_intent_battery_cost(
            desired, self._previous_requested_intent
        ) > feature.battery_units:
            chosen = PowerIntent.sleeping()
            validate_power_intent(chosen, mask)
            if _power_intent_battery_cost(
                chosen, self._previous_requested_intent
            ) > feature.battery_units:
                raise ValueError(
                    "event actor has no affordable power intent before current truth"
                )
        self._pending_power = (feature.step, chosen)
        return chosen

    def _validate_feature(self, feature: LocalPlannerFeature) -> None:
        if not isinstance(feature, LocalPlannerFeature) or feature.node_id != self.node_id:
            raise TypeError("actor accepts only its own LocalPlannerFeature")


class SinkDecoder:
    """Fixed node-0 consumer of its sample and actually arrived report payloads."""

    def __init__(self, positions_m: np.ndarray, threshold_q7: int) -> None:
        positions = np.asarray(positions_m, dtype=np.float64)
        if positions.shape != (20, 2):
            raise ValueError("decoder positions must have shape [20, 2]")
        self._positions = np.frombuffer(positions.tobytes(), dtype=np.float64).reshape(20, 2)
        self._threshold = threshold_q7
        self._values: list[tuple[int, int] | None] = [None] * 20
        self._default_center = tuple(float(value) for value in np.mean(positions, axis=0))
        self._center = self._default_center

    def reset(self) -> None:
        """Clear every volatile sink cache independently of issue feasibility."""

        self._values = [None] * 20
        self._center = self._default_center

    def predict(self, feature: LocalPlannerFeature) -> PredictionRow:
        if not isinstance(feature, LocalPlannerFeature) or (
            feature.node_id != 0 or feature.phase != "post_sense"
        ):
            raise TypeError("decoder accepts only node-0 post-sense LocalPlannerFeature")
        if feature.local_reset:
            self.reset()
        if feature.current_sample_q7 is not None:
            self._values[0] = (feature.current_sample_q7, feature.step)
        for message in feature.messages:
            if len(message.payload) != 4 or message.payload[0] != 1:
                continue
            node = int(message.payload[1])
            value = int(message.payload[2])
            value = value if value < 128 else value - 256
            if 0 <= node < 20:
                self._values[node] = (value, message.packet_step)
        probabilities = []
        for value in self._values:
            if value is None:
                probabilities.append(0.0)
                continue
            sample, sample_step = value
            raw = min(max((sample - self._threshold + 32) / 64.0, 0.0), 1.0)
            probabilities.append(raw * (0.90 ** max(feature.step - sample_step, 0)))
        total = math.fsum(probabilities)
        if total > 0.0:
            center = np.sum(
                self._positions * np.asarray(probabilities)[:, None], axis=0
            ) / total
            self._center = tuple(float(value) for value in center)
        return PredictionRow(
            target_step=feature.step, issued_cut=f"post_sense:{feature.step}",
            consumer=0, consumer_available=True, issued=True, application_age=0,
            presence_probability=max(probabilities),
            region_probability=tuple(probabilities), center_m=self._center,
        )


@dataclass(frozen=True)
class PrivilegedUnionInput:
    step: int
    features: tuple[LocalPlannerFeature, ...]

    def __post_init__(self) -> None:
        if len(self.features) != 20 or any(
            row.step != self.step or row.phase != "post_sense"
            or row.node_id != node for node, row in enumerate(self.features)
        ):
            raise ValueError("privileged union requires one same-cut row per node")


def run_paid_arm(
    contract: EventHeadroomContract,
    case: TrainCase,
    fitted: FittedReference,
    arm: str,
) -> tuple[ArmCaseResult, dict[str, object]]:
    contract.require_actual_authority()
    if arm == "no_messages":
        raise ValueError("no_messages is released only by the audited target/replay pair")
    summary, raw, _ = _run_paid_arm(
        contract, case, fitted, arm, action_replay=None,
    )
    return summary, raw


def _run_paid_arm(
    contract: EventHeadroomContract,
    case: TrainCase,
    fitted: FittedReference,
    arm: str,
    *,
    action_replay: PaidActionReplay | None,
) -> tuple[ArmCaseResult, dict[str, object], PaidActionReplay | None]:
    _validate_fitted(contract, fitted)
    if arm not in RESULT_ARMS or case.split != "admission":
        raise ValueError("paid execution requires an admission case and paid result arm")
    replaying = arm == "no_messages"
    if replaying != (action_replay is not None):
        raise ValueError("no_messages uniquely requires the target action replay")
    if action_replay is not None:
        action_replay.require_binding(contract.document_sha256, case.case_id)
    rollout, evaluator = build_event_handles(contract, case)
    threshold, reporters = fitted.actor_parameters()
    actors = () if replaying else tuple(
        LocalNodeActor(
            node, arm, threshold_q7=threshold, static_reporters=reporters,
            route_hops_to_sink=rollout.route_hops_to_sink[node],
        )
        for node in range(20)
    )
    decoder = SinkDecoder(rollout.positions_m, threshold)
    recorded_steps: list[ReplayStep] = []
    while rollout.phase != "complete":
        pre = rollout.begin_step()
        if pre[0].observation.local_reset:
            decoder.reset()
        replay_step = None if action_replay is None else action_replay.steps[rollout.step]
        if replay_step is None:
            intents = tuple(
                actor.choose_power(
                    local_planner_feature(pre[node].observation), pre[node].action_mask,
                ) for node, actor in enumerate(actors)
            )
        else:
            intents = replay_step.intents
        post = rollout.commit_power_intents(intents)
        if not replaying:
            for actor, intent in zip(actors, intents, strict=True):
                actor.commit_power(rollout.step, intent)
        sink_feature = local_planner_feature(
            post[0].observation, messages_enabled=not replaying,
        )
        rollout.freeze_consumer_prediction(lambda: decoder.predict(sink_feature))
        if replay_step is None:
            decisions = tuple(
                actor.choose_fast(
                    local_planner_feature(post[node].observation), post[node].action_mask,
                    intents[node],
                ) for node, actor in enumerate(actors)
            )
        else:
            decisions = replay_step.decisions
        if not replaying:
            recorded_steps.append(ReplayStep(rollout.step, intents, decisions))
        receipt = rollout.commit_fast_decisions(decisions)
        if not replaying:
            for actor, decision in zip(actors, decisions, strict=True):
                actor.commit_fast(receipt.step, decision)
    released = evaluator.release()
    if released.contract_sha256 != contract.document_sha256 or released.case_id != case.case_id:
        raise ValueError("released evaluation is not bound to this contract/case")
    predictions = released.predictions
    score = score_event_case(contract, released)
    accounting = collect_work_accounting(released)
    produced_replay = None
    if arm == TARGET_ARM:
        produced_replay = PaidActionReplay(
            contract.document_sha256, case.case_id, tuple(recorded_steps)
        )
    executed_steps = (
        action_replay.steps if action_replay is not None else tuple(recorded_steps)
    )
    action_sha256 = action_trace_sha256(executed_steps)
    transport_sha256 = transport_trace_sha256(released.results)
    summary = ArmCaseResult(
        arm=arm, case_id=case.case_id,
        contract_sha256=contract.document_sha256,
        environment_sha256=released.environment_sha256,
        episode_spec_sha256=released.episode_spec_sha256,
        action_trace_sha256=action_sha256,
        transport_trace_sha256=transport_sha256,
        censor_deadline_us=released.step_duration_us,
        primary_loss=float(score["primary_loss"]),
        denominators=TaskDenominators(**score["full_denominators"]),
        prediction_availability=PredictionAvailability(
            target_steps=int(score["task_availability"]["target_steps"]),
            issued_steps=int(score["task_availability"]["issued_steps"]),
            failed_target_steps=int(
                score["task_availability"]["failed_target_steps"]
            ),
            application_age=tuple(score["task_availability"]["application_age"]),
            p99_application_age=int(
                score["task_availability"]["p99_application_age"]
            ),
            maximum_application_age=int(
                score["task_availability"]["maximum_application_age"]
            ),
        ),
        requested_work=tuple(accounting["requested_gate_axes"].items()),
        realized_work=tuple(accounting["realized_gate_axes"].items()),
        planned_work=tuple(accounting["planned_gate_axes"].items()),
        physical_work=tuple(accounting["physical_gate_axes"].items()),
        failure_censored_latency_us=tuple(accounting["failure_censored_latency_us"]),
        submitted_routes=int(accounting["submitted_routes"]),
        delivered_routes=int(accounting["delivered_routes"]),
    )
    raw = {
        "arm": arm, "case_id": case.case_id, "score": score,
        "accounting": accounting,
        "predictions": [asdict(row) for row in predictions],
        "episode_manifest": released.environment_manifest,
        "actor_boundary": "twenty independent single-node LocalPlannerFeature states",
        "action_trace_sha256": action_sha256,
        "transport_trace_sha256": transport_sha256,
        "message_intervention": (
            "none" if not replaying else
            "target actions/routes replayed; delivered payload content hidden at decoder; ACK kept"
        ),
    }
    json.dumps(raw, sort_keys=True, allow_nan=False)
    return summary, raw, produced_replay


def run_privileged_union(
    contract: EventHeadroomContract, case: TrainCase, fitted: FittedReference
) -> CausalGlobalDiagnostic:
    """Separately typed free-union ceiling that cannot produce ArmCaseResult."""

    contract.require_actual_authority()
    _validate_fitted(contract, fitted)
    rollout, evaluator = build_event_handles(contract, case)
    threshold, reporters = fitted.actor_parameters()
    actors = tuple(
        LocalNodeActor(
            node, TARGET_ARM, threshold_q7=threshold, static_reporters=reporters,
            route_hops_to_sink=rollout.route_hops_to_sink[node],
        ) for node in range(20)
    )
    center = tuple(float(value) for value in np.mean(rollout.positions_m, axis=0))
    default_center = center
    while rollout.phase != "complete":
        pre = rollout.begin_step()
        if pre[0].observation.local_reset:
            center = default_center
        intents = tuple(
            actor.choose_power(local_planner_feature(pre[node].observation), pre[node].action_mask)
            for node, actor in enumerate(actors)
        )
        post = rollout.commit_power_intents(intents)
        for actor, intent in zip(actors, intents, strict=True):
            actor.commit_power(rollout.step, intent)

        def produce_union_prediction() -> PredictionRow:
            nonlocal center
            union = PrivilegedUnionInput(
                rollout.step,
                tuple(local_planner_feature(value.observation) for value in post),
            )
            probabilities = tuple(
                0.0 if feature.current_sample_q7 is None else min(max(
                    (feature.current_sample_q7 - threshold + 32) / 64.0, 0.0
                ), 1.0) for feature in union.features
            )
            total = math.fsum(probabilities)
            if total:
                weighted = np.sum(
                    rollout.positions_m * np.asarray(probabilities)[:, None], axis=0
                ) / total
                center = tuple(float(value) for value in weighted)
            return PredictionRow(
                target_step=union.step, issued_cut=f"post_sense:{union.step}",
                consumer=0, consumer_available=True, issued=True,
                application_age=0, presence_probability=max(probabilities),
                region_probability=probabilities, center_m=center,
            )

        rollout.freeze_consumer_prediction(produce_union_prediction)
        decisions = tuple(
            actor.choose_fast(
                local_planner_feature(post[node].observation), post[node].action_mask,
                intents[node],
            ) for node, actor in enumerate(actors)
        )
        receipt = rollout.commit_fast_decisions(decisions)
        for actor, decision in zip(actors, decisions, strict=True):
            actor.commit_fast(receipt.step, decision)
    released = evaluator.release()
    if released.contract_sha256 != contract.document_sha256 or released.case_id != case.case_id:
        raise ValueError("released evaluation is not bound to this contract/case")
    score = score_event_case(contract, released)
    return CausalGlobalDiagnostic(case.case_id, score)


def run_headroom_experiment(contract: EventHeadroomContract) -> dict[str, object]:
    contract.require_actual_authority()
    fitted = fit_reference(contract)
    summaries: list[ArmCaseResult] = []
    raw = []
    causal_diagnostics = []
    future_diagnostics = []
    for case in contract.admission_cases:
        target, target_detail, replay = _run_paid_arm(
            contract, case, fitted, TARGET_ARM, action_replay=None,
        )
        if replay is None:
            raise RuntimeError("target arm failed to produce its immutable replay")
        summaries.append(target); raw.append(target_detail)
        for arm in RESULT_ARMS[1:-1]:
            summary, detail = run_paid_arm(contract, case, fitted, arm)
            summaries.append(summary); raw.append(detail)
        no_messages, no_messages_detail, _ = _run_paid_arm(
            contract, case, fitted, "no_messages", action_replay=replay,
        )
        assert_no_message_replay_equivalence(target_detail, no_messages_detail)
        summaries.append(no_messages); raw.append(no_messages_detail)
        causal_diagnostics.append(run_privileged_union(contract, case, fitted))
        future_diagnostics.append(run_future_aware_global(contract, case))
    result = {
        "schema": "autorole.persistent-event-region-headroom-result.v1",
        "contract_id": contract.contract_id,
        "contract_sha256": contract.document_sha256,
        "fit": asdict(fitted),
        "admission": evaluate_admission(contract, summaries),
        "paid_results": raw,
        "diagnostics": {
            "causal_global_union": [asdict(row) for row in causal_diagnostics],
            "future_aware_global": [asdict(row) for row in future_diagnostics],
        },
        "boundary": {
            "train_only": True, "learner": False, "fresh_cases_opened": False,
            "hardware": False, "diagnostics_can_pass_admission": False,
            "observability_gradient": (
                "future_aware_global > causal_global_union > paid_h3_persistent"
            ),
            "matched_direct_is_persistence_intervention_and_whole_control": True,
        },
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


__all__ = [
    "EngineeringSmokeResult", "FittedReference", "LocalNodeActor", "PredictionRow",
    "PrivilegedUnionInput", "SinkDecoder", "dry_run_plan", "fit_reference",
    "run_headroom_experiment", "run_paid_arm", "run_privileged_union",
]
