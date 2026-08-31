"""Narrow immutable single-node policy DTOs for event-region headroom."""

from __future__ import annotations

from dataclasses import dataclass

from autorole.sim.episode_types import (
    CausalHopFeedback,
    CausalMessage,
    LocalCausalObservation,
)


@dataclass(frozen=True)
class PlannerMessage:
    packet_step: int
    semantic_slot: int
    packet_class: str
    sender: int
    receiver: int
    available_step: int
    age_steps: int
    payload: bytes

    def __post_init__(self) -> None:
        integers = (
            "packet_step", "semantic_slot", "sender", "receiver",
            "available_step", "age_steps",
        )
        if (
            self.packet_class not in ("task", "control")
            or type(self.payload) is not bytes or not self.payload
            or any(type(getattr(self, name)) is not int or getattr(self, name) < 0
                   for name in integers)
            or self.available_step <= self.packet_step
        ):
            raise ValueError("planner message must preserve one causal immutable packet")


@dataclass(frozen=True)
class PlannerHopFeedback:
    packet_step: int
    semantic_slot: int
    packet_class: str
    src: int
    dst: int
    node: int
    next_hop: int
    path_hop: int
    acknowledged: bool
    available_step: int
    age_steps: int

    def __post_init__(self) -> None:
        integers = (
            "packet_step", "semantic_slot", "src", "dst", "node", "next_hop",
            "path_hop", "available_step", "age_steps",
        )
        if (
            self.packet_class not in ("task", "control")
            or type(self.acknowledged) is not bool
            or any(type(getattr(self, name)) is not int or getattr(self, name) < 0
                   for name in integers)
            or self.available_step <= self.packet_step or self.path_hop > 2
        ):
            raise ValueError("planner feedback must preserve one causal keyed hop")


@dataclass(frozen=True)
class LocalPlannerFeature:
    """Narrow per-node feature DTO; no world, tape, peer context, or fault field."""

    node_id: int
    step: int
    phase: str
    battery_units: int
    previous_sample_q7: int | None
    previous_sample_age: int | None
    current_sample_q7: int | None
    local_reset: bool
    messages: tuple[PlannerMessage, ...]
    hop_feedback: tuple[PlannerHopFeedback, ...]

    def __post_init__(self) -> None:
        messages, feedback = tuple(self.messages), tuple(self.hop_feedback)
        q7 = (self.previous_sample_q7, self.current_sample_q7)
        if (
            type(self.node_id) is not int or not 0 <= self.node_id < 20
            or type(self.step) is not int or self.step < 0
            or self.phase not in ("pre_sense", "post_sense")
            or type(self.battery_units) is not int or self.battery_units < 0
            or type(self.local_reset) is not bool
            or (self.phase == "pre_sense" and self.current_sample_q7 is not None)
            or any(value is not None and (type(value) is not int or not -128 <= value <= 127)
                   for value in q7)
            or (self.previous_sample_q7 is None) != (self.previous_sample_age is None)
            or (self.previous_sample_age is not None and (
                type(self.previous_sample_age) is not int or self.previous_sample_age < 0
            ))
            or any(not isinstance(value, PlannerMessage) for value in messages)
            or any(not isinstance(value, PlannerHopFeedback) for value in feedback)
        ):
            raise ValueError("local planner feature violates its single-node causal cut")
        if any(
            row.receiver != self.node_id or row.available_step > self.step
            or row.age_steps != self.step - row.available_step for row in messages
        ) or any(
            row.node != self.node_id or row.available_step > self.step
            or row.age_steps != self.step - row.available_step for row in feedback
        ):
            raise ValueError("planner mailbox/feedback must be causally available to this node")
        message_keys = tuple(
            (row.packet_step, row.semantic_slot, row.packet_class, row.sender, row.receiver)
            for row in messages
        )
        feedback_keys = tuple(
            (
                row.packet_step, row.semantic_slot, row.packet_class, row.src,
                row.dst, row.node, row.next_hop, row.path_hop,
            ) for row in feedback
        )
        if len(message_keys) != len(set(message_keys)) or len(feedback_keys) != len(
            set(feedback_keys)
        ):
            raise ValueError("planner DTO cannot contain duplicate causal keys")
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "hop_feedback", feedback)


def local_planner_feature(
    observation: LocalCausalObservation, *, messages_enabled: bool = True,
) -> LocalPlannerFeature:
    if not isinstance(observation, LocalCausalObservation):
        raise TypeError("planner input must be one LocalCausalObservation")
    if type(messages_enabled) is not bool:
        raise ValueError("messages_enabled must be boolean")
    messages = () if not messages_enabled else tuple(
        PlannerMessage(
            value.packet_step, value.semantic_slot, value.packet_class, value.sender,
            value.receiver, value.available_step, value.age_steps, value.payload,
        ) for value in observation.messages
    )
    feedback = tuple(
        PlannerHopFeedback(
            value.packet_step, value.semantic_slot, value.packet_class, value.src,
            value.dst, value.node, value.next_hop, value.path_hop,
            value.acknowledged, value.available_step, value.age_steps,
        ) for value in observation.hop_feedback
    )
    return LocalPlannerFeature(
        observation.node_id, observation.step, observation.phase,
        observation.battery_units, observation.previous_sample_q7,
        observation.previous_sample_age, observation.current_sample_q7,
        observation.local_reset, messages, feedback,
    )


__all__ = [
    "LocalPlannerFeature", "PlannerHopFeedback", "PlannerMessage",
    "local_planner_feature",
]
