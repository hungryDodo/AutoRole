"""Strong node-local causal-history control inherited from the closed S8 evidence."""

from __future__ import annotations

from autorole.experiment.persistent_event_region_headroom_dto import LocalPlannerFeature
from autorole.sim.episode_types import FastDecision


NOMINAL_DELIVERY = 0.96
FAULT_DELIVERY = 0.08
FAULT_HAZARD = 0.003
REPROBE_TRIGGER_AGE = 6
MAXIMUM_PROBE_GAP = 8
S8_INDEX_ID = "autorole_s8_fault_aware_localization_headroom_v1"
S8_CONTRACT_PATH = "evidence/archive/configs/experiments/s8_fault_aware_localization_headroom_v1.json"
S8_CONTRACT_SHA256 = "5e54f9aecbcc50f4926a4a435331c93fdd6542fb63d4fba4e9f0a52c448f6552"


class LocalDeliveryHistory:
    """One node's delayed-hop posterior and bounded-probe state; never shared."""

    def __init__(self, node_id: int) -> None:
        if type(node_id) is not int or not 0 <= node_id < 20:
            raise ValueError("local delivery history requires one valid node")
        self.node_id = node_id
        self.reset()

    def reset(self) -> None:
        self.fault_posterior = 0.0
        self.probe_age = REPROBE_TRIGGER_AGE
        self._last_step = -1
        self._pending_packet_steps: set[int] = set()
        self._processed_feedback_keys: set[tuple[object, ...]] = set()

    @property
    def expected_delivery(self) -> float:
        return (
            (1.0 - self.fault_posterior) * NOMINAL_DELIVERY
            + self.fault_posterior * FAULT_DELIVERY
        )

    def observe_pre(self, feature: LocalPlannerFeature) -> None:
        if (
            not isinstance(feature, LocalPlannerFeature)
            or feature.node_id != self.node_id
            or feature.phase != "pre_sense"
        ):
            raise TypeError("history accepts only its node's pre-sense DTO")
        if feature.step <= self._last_step:
            raise ValueError("history steps must be strictly increasing")
        if feature.local_reset:
            self.reset()
            self._last_step = feature.step
            return
        elapsed = feature.step if self._last_step < 0 else feature.step - self._last_step
        if self._last_step >= 0:
            self.probe_age = min(self.probe_age + elapsed, MAXIMUM_PROBE_GAP)
        for feedback in feature.hop_feedback:
            if self._matches_exact_previous_hop(feedback, feature.step):
                self._bayes_update(feedback.acknowledged)
                self._pending_packet_steps.remove(feedback.packet_step)
                self._processed_feedback_keys.add(self._feedback_key(feedback))
        self._pending_packet_steps.intersection_update({feature.step - 1})
        for _ in range(elapsed):
            self.fault_posterior += (
                (1.0 - self.fault_posterior) * FAULT_HAZARD
            )
        self._last_step = feature.step

    def should_report(self, previous_q7: int | None, threshold_q7: int) -> bool:
        if type(threshold_q7) is not int or not 0 <= threshold_q7 <= 127:
            raise ValueError("legal score threshold must be frozen Q7")
        if self.probe_age >= REPROBE_TRIGGER_AGE:
            return True
        signal = 0.0 if previous_q7 is None else max(previous_q7, 0) / 127.0
        score = signal * self.expected_delivery
        fitted_threshold = (threshold_q7 / 127.0) * NOMINAL_DELIVERY
        return score >= fitted_threshold

    def note_fast_decision(self, step: int, decision: FastDecision) -> None:
        if type(step) is not int or step != self._last_step:
            raise ValueError("fast decision must match the observed local step")
        if not isinstance(decision, FastDecision):
            raise TypeError("history requires one immutable FastDecision")
        if (
            decision.transmit
            and decision.packet_class == "task"
            and decision.semantic_slot == self.node_id
            and decision.destination == 0
        ):
            self._pending_packet_steps.add(step)
            self.probe_age = 0

    def _matches_exact_previous_hop(self, feedback, step: int) -> bool:
        return bool(
            feedback.packet_step == step - 1
            and feedback.packet_step in self._pending_packet_steps
            and feedback.semantic_slot == self.node_id
            and feedback.packet_class == "task"
            and feedback.src == self.node_id
            and feedback.dst == 0
            and feedback.node == self.node_id
            and feedback.path_hop == 0
            and feedback.available_step == step
            and feedback.age_steps == 0
            and self._feedback_key(feedback) not in self._processed_feedback_keys
        )

    @staticmethod
    def _feedback_key(feedback) -> tuple[object, ...]:
        return (
            feedback.packet_step, feedback.semantic_slot, feedback.packet_class,
            feedback.src, feedback.dst, feedback.node, feedback.next_hop,
            feedback.path_hop, feedback.available_step,
        )

    def _bayes_update(self, acknowledged: bool) -> None:
        prior = self.fault_posterior
        fault_likelihood = FAULT_DELIVERY if acknowledged else 1.0 - FAULT_DELIVERY
        nominal_likelihood = NOMINAL_DELIVERY if acknowledged else 1.0 - NOMINAL_DELIVERY
        evidence = prior * fault_likelihood + (1.0 - prior) * nominal_likelihood
        self.fault_posterior = prior * fault_likelihood / evidence


__all__ = [
    "FAULT_DELIVERY", "FAULT_HAZARD", "LocalDeliveryHistory",
    "MAXIMUM_PROBE_GAP", "NOMINAL_DELIVERY", "REPROBE_TRIGGER_AGE",
    "S8_CONTRACT_PATH", "S8_CONTRACT_SHA256", "S8_INDEX_ID",
]
