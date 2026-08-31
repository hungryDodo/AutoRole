"""Immutable causal action and observation types for resource-controlled episodes.

The types in this module deliberately separate the decision made before a current
sensor value can be observed from the decision made afterwards.  They contain no
event truth, peer truth, or realized transport outcome fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from autorole.sim.resource_accounting import (
    LogicalApplicationWork,
    RemainingResources,
    WorkAccounting,
)


ComputeTier = Literal["none", "tiny", "rich"]
ObservationPhase = Literal["pre_sense", "post_sense"]
PacketClass = Literal["task", "control"]
COMPUTE_TIERS: tuple[ComputeTier, ...] = ("none", "tiny", "rich")


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _q7(value: object, name: str) -> int:
    if type(value) is not int or not -128 <= value <= 127:
        raise ValueError(f"{name} must be a signed Q7 integer")
    return value


@dataclass(frozen=True)
class ResourceState:
    """Slow, epoch-held resource envelope for one homogeneous node.

    Budgets are replenished only by the resource controller at a slow cadence.
    The names describe resources rather than semantic roles; role terminology is
    justified only after persistence, specialization, and causal value are shown.
    """

    sensing_budget: int
    compute_budget_units: int
    listen_budget_us: int
    tx_budget_bytes: int
    relay_budget_logical_byte_hops: int
    max_payload_bytes: int
    max_hops: int

    def __post_init__(self) -> None:
        for name in (
            "sensing_budget",
            "compute_budget_units",
            "listen_budget_us",
            "tx_budget_bytes",
            "relay_budget_logical_byte_hops",
            "max_payload_bytes",
            "max_hops",
        ):
            _integer(getattr(self, name), name)
        if self.max_hops > 3:
            raise ValueError("max_hops must be in [0, 3]")
        if self.max_payload_bytes > self.tx_budget_bytes:
            raise ValueError("max_payload_bytes cannot exceed tx_budget_bytes")
        if self.relay_budget_logical_byte_hops > self.tx_budget_bytes:
            raise ValueError("relay logical budget cannot exceed tx_budget_bytes")
        if self.max_hops == 0 and (
            self.tx_budget_bytes or self.relay_budget_logical_byte_hops
        ):
            raise ValueError("a zero-hop resource state cannot budget radio payloads")


@dataclass(frozen=True)
class PowerIntent:
    """Power/resource decision committed before the current sample is exposed."""

    sleep: bool
    sense: bool = False
    compute_tier: ComputeTier = "none"
    radio_on: bool = False
    listen_us: int = 0
    relay_ready: bool = False
    hop_limit: int = 0

    def __post_init__(self) -> None:
        if type(self.sleep) is not bool:
            raise ValueError("sleep must be boolean")
        for name in ("sense", "radio_on", "relay_ready"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.compute_tier not in COMPUTE_TIERS:
            raise ValueError(f"compute_tier must be one of {COMPUTE_TIERS}")
        _integer(self.listen_us, "listen_us")
        _integer(self.hop_limit, "hop_limit")
        if self.hop_limit > 3:
            raise ValueError("hop_limit must be in [0, 3]")
        if self.sleep and (
            self.sense
            or self.compute_tier != "none"
            or self.radio_on
            or self.listen_us
            or self.relay_ready
            or self.hop_limit
        ):
            raise ValueError("sleep intent cannot request sensing, compute, or radio work")
        if self.listen_us and not self.radio_on:
            raise ValueError("listen_us requires radio_on")
        if self.relay_ready and (not self.radio_on or not self.listen_us):
            raise ValueError("relay_ready requires a nonzero receive window")
        if self.hop_limit and not self.radio_on:
            raise ValueError("a positive hop_limit requires radio_on")
        if self.relay_ready and self.hop_limit == 0:
            raise ValueError("relay_ready requires a positive hop_limit")

    @classmethod
    def sleeping(cls) -> "PowerIntent":
        return cls(sleep=True)


@dataclass(frozen=True)
class FastDecision:
    """Post-sense origin-send decision within a prior power intent.

    Relaying is not an origin action: ``PowerIntent.relay_ready`` commits receive
    availability before sensing, and transport later reports actual forwarding.
    """

    payload: bytes | None = None
    destination: int | None = None
    semantic_slot: int | None = None
    packet_class: PacketClass | None = None
    hop_limit: int = 0

    def __post_init__(self) -> None:
        _integer(self.hop_limit, "hop_limit")
        if self.hop_limit > 3:
            raise ValueError("hop_limit must be in [0, 3]")
        if self.payload is None:
            if any(value is not None for value in (
                self.destination, self.semantic_slot, self.packet_class
            )) or self.hop_limit:
                raise ValueError("a silent decision cannot carry packet metadata")
            return
        if type(self.payload) is not bytes or not self.payload:
            raise ValueError("payload must be nonempty immutable bytes")
        _integer(self.destination, "destination")
        _integer(self.semantic_slot, "semantic_slot")
        if self.packet_class not in ("task", "control"):
            raise ValueError("packet_class must be task or control")
        if self.hop_limit == 0:
            raise ValueError("a packet requires a positive hop_limit")

    @property
    def transmit(self) -> bool:
        return self.payload is not None

    @property
    def payload_bytes(self) -> int:
        return 0 if self.payload is None else len(self.payload)

    @classmethod
    def silent(cls) -> "FastDecision":
        return cls()


@dataclass(frozen=True)
class CausalMessage:
    """One semantically keyed payload released after its delivery step."""

    packet_step: int
    semantic_slot: int
    packet_class: PacketClass
    sender: int
    receiver: int
    available_step: int
    age_steps: int
    payload: bytes

    def __post_init__(self) -> None:
        for name in (
            "packet_step", "semantic_slot", "sender", "receiver",
            "available_step", "age_steps",
        ):
            _integer(getattr(self, name), name)
        if self.packet_class not in ("task", "control"):
            raise ValueError("packet_class must be task or control")
        if self.sender == self.receiver:
            raise ValueError("a mailbox packet must cross node identities")
        if self.available_step <= self.packet_step:
            raise ValueError("a mailbox packet cannot be visible in its send step")
        if type(self.payload) is not bytes or not self.payload:
            raise ValueError("payload must be nonempty immutable bytes")

    @property
    def payload_q7(self) -> tuple[int, ...]:
        """Decode application bytes as signed int8 values without changing bytes."""

        return tuple(value if value < 128 else value - 256 for value in self.payload)


@dataclass(frozen=True)
class CausalHopFeedback:
    """One causally available hop ACK/timeout, never end-to-end delivery truth."""

    packet_step: int
    semantic_slot: int
    packet_class: PacketClass
    src: int
    dst: int
    node: int
    next_hop: int
    path_hop: int
    acknowledged: bool
    available_step: int
    age_steps: int

    def __post_init__(self) -> None:
        for name in (
            "packet_step", "semantic_slot", "src", "dst", "node", "next_hop",
            "path_hop", "available_step", "age_steps",
        ):
            _integer(getattr(self, name), name)
        if self.packet_class not in ("task", "control"):
            raise ValueError("packet_class must be task or control")
        if self.path_hop > 2:
            raise ValueError("path_hop must be in [0, 2] for H<=3")
        if type(self.acknowledged) is not bool:
            raise ValueError("acknowledged must be boolean")
        if self.available_step <= self.packet_step:
            raise ValueError("hop feedback cannot be visible in its packet step")


@dataclass(frozen=True)
class LocalCausalObservation:
    """Actor-visible local state at one explicit causal decision cut."""

    node_id: int
    step: int
    phase: ObservationPhase
    resource_state: ResourceState
    battery_units: int
    previous_sample_q7: int | None
    previous_sample_age: int | None
    hop_feedback: tuple[CausalHopFeedback, ...] = ()
    messages: tuple[CausalMessage, ...] = ()
    local_reset: bool = False
    sample_requested: bool = False
    current_sample_q7: int | None = None

    def __post_init__(self) -> None:
        _integer(self.node_id, "node_id")
        _integer(self.step, "step")
        _integer(self.battery_units, "battery_units")
        if self.phase not in ("pre_sense", "post_sense"):
            raise ValueError("phase must be pre_sense or post_sense")
        if self.previous_sample_q7 is not None:
            _q7(self.previous_sample_q7, "previous_sample_q7")
            if self.previous_sample_age is None:
                raise ValueError("a previous sample requires an age")
        elif self.previous_sample_age is not None:
            raise ValueError("previous_sample_age requires a previous sample")
        if self.previous_sample_age is not None:
            _integer(self.previous_sample_age, "previous_sample_age")
        if type(self.sample_requested) is not bool:
            raise ValueError("sample_requested must be boolean")
        if type(self.local_reset) is not bool:
            raise ValueError("local_reset must be boolean")
        if self.current_sample_q7 is not None:
            _q7(self.current_sample_q7, "current_sample_q7")
        messages = tuple(self.messages)
        if any(not isinstance(message, CausalMessage) for message in messages):
            raise ValueError("messages must contain only CausalMessage values")
        object.__setattr__(self, "messages", messages)
        message_keys = tuple(
            (
                item.packet_step, item.semantic_slot, item.packet_class,
                item.sender, item.receiver,
            )
            for item in messages
        )
        if len(message_keys) != len(set(message_keys)):
            raise ValueError("messages contain duplicate semantic packet keys")
        if any(
            item.receiver != self.node_id
            or item.available_step > self.step
            or item.age_steps != self.step - item.available_step
            for item in messages
        ):
            raise ValueError("messages must target this node with exact causal age")
        feedback = tuple(self.hop_feedback)
        if any(not isinstance(item, CausalHopFeedback) for item in feedback):
            raise ValueError("hop_feedback must contain CausalHopFeedback values")
        keys = tuple(
            (
                item.packet_step, item.semantic_slot, item.packet_class,
                item.src, item.dst, item.node, item.path_hop,
            )
            for item in feedback
        )
        if len(keys) != len(set(keys)):
            raise ValueError("hop_feedback contains duplicate semantic hop keys")
        if any(
            item.node != self.node_id
            or item.available_step > self.step
            or item.age_steps != self.step - item.available_step
            for item in feedback
        ):
            raise ValueError("hop feedback must be available with exact causal age")
        object.__setattr__(self, "hop_feedback", feedback)
        if self.phase == "pre_sense" and (
            self.sample_requested or self.current_sample_q7 is not None
        ):
            raise ValueError("pre_sense observation cannot expose current sampling state")
        if self.current_sample_q7 is not None and not self.sample_requested:
            raise ValueError("a current sample requires a requested sample")


@dataclass(frozen=True)
class ActionMask:
    """Resource-only action limits; latent fault state is intentionally absent."""

    can_sleep: bool
    can_sense: bool
    compute_tiers: tuple[ComputeTier, ...]
    can_radio: bool
    can_transmit: bool
    can_relay: bool
    max_listen_us: int
    max_payload_bytes: int
    max_hops: int

    def __post_init__(self) -> None:
        for name in (
            "can_sleep", "can_sense", "can_radio", "can_transmit", "can_relay"
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        tiers = tuple(self.compute_tiers)
        if not tiers or len(set(tiers)) != len(tiers) or any(
            tier not in COMPUTE_TIERS for tier in tiers
        ):
            raise ValueError("compute_tiers must be a non-empty unique tier tuple")
        object.__setattr__(self, "compute_tiers", tiers)
        _integer(self.max_listen_us, "max_listen_us")
        _integer(self.max_payload_bytes, "max_payload_bytes")
        _integer(self.max_hops, "max_hops")
        if self.max_hops > 3:
            raise ValueError("max_hops must be in [0, 3]")
        if self.can_relay and not self.can_transmit:
            raise ValueError("relay mask requires transmit permission")


@dataclass(frozen=True)
class FaultState:
    """Evaluator/runtime fault state that never appears in actor observations."""

    node_available: bool = True
    sensor_available: bool = True
    compute_available: bool = True
    radio_available: bool = True

    def __post_init__(self) -> None:
        for name in (
            "node_available", "sensor_available", "compute_available", "radio_available"
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")

    @classmethod
    def node_outage(cls) -> "FaultState":
        return cls(
            node_available=False,
            sensor_available=False,
            compute_available=False,
            radio_available=False,
        )


@dataclass(frozen=True)
class ControllerSnapshot:
    node_id: int
    next_step: int
    cadence_steps: int
    resource_state: ResourceState
    remaining: RemainingResources
    battery_units: int
    battery_capacity_units: int
    fault_state: FaultState
    previous_sample_q7: int | None
    previous_sample_step: int | None


@dataclass(frozen=True)
class PreSenseContext:
    observation: LocalCausalObservation
    action_mask: ActionMask


@dataclass(frozen=True)
class PostSenseContext:
    observation: LocalCausalObservation
    action_mask: ActionMask
    intent: PowerIntent


@dataclass(frozen=True)
class FastDecisionReservation:
    """Immutable controller-issued lock held across one transport execution."""

    node_id: int
    step: int
    decision: FastDecision
    reserved_work: LogicalApplicationWork


@dataclass(frozen=True)
class ResourceStepResult:
    pre_sense: LocalCausalObservation
    post_sense: LocalCausalObservation
    intent: PowerIntent
    decision: FastDecision
    fault_state: FaultState
    accounting: WorkAccounting
    battery_before: int
    battery_after: int


def validate_power_intent(intent: PowerIntent, mask: ActionMask) -> None:
    """Fail closed when a pre-sense request exceeds its actor-visible mask."""

    if not isinstance(intent, PowerIntent) or not isinstance(mask, ActionMask):
        raise TypeError("intent and mask must be PowerIntent and ActionMask")
    if intent.sleep and not mask.can_sleep:
        raise ValueError("sleep is masked")
    if intent.sense and not mask.can_sense:
        raise ValueError("sensing is masked")
    if intent.compute_tier not in mask.compute_tiers:
        raise ValueError("compute tier is masked")
    if intent.radio_on and not mask.can_radio:
        raise ValueError("radio is masked")
    if intent.listen_us > mask.max_listen_us:
        raise ValueError("listen window exceeds the action mask")
    if intent.relay_ready and not mask.can_relay:
        raise ValueError("relay readiness is masked")
    if intent.hop_limit > mask.max_hops:
        raise ValueError("hop limit exceeds the action mask")


def validate_fast_decision(
    decision: FastDecision,
    intent: PowerIntent,
    mask: ActionMask,
) -> None:
    """Validate a post-sense action against its already-committed power intent."""

    if not isinstance(decision, FastDecision):
        raise TypeError("decision must be FastDecision")
    if not isinstance(intent, PowerIntent) or not isinstance(mask, ActionMask):
        raise TypeError("intent and mask must be PowerIntent and ActionMask")
    if decision.transmit and (not mask.can_transmit or not intent.radio_on):
        raise ValueError("transmit was not enabled before sensing")
    if decision.payload_bytes > mask.max_payload_bytes:
        raise ValueError("payload exceeds the action mask")
    if decision.hop_limit > min(mask.max_hops, intent.hop_limit):
        raise ValueError("post-sense hops exceed the committed hop limit")


__all__ = [
    "ActionMask",
    "COMPUTE_TIERS",
    "CausalHopFeedback",
    "CausalMessage",
    "ComputeTier",
    "ControllerSnapshot",
    "FastDecision",
    "FastDecisionReservation",
    "FaultState",
    "LocalCausalObservation",
    "ObservationPhase",
    "PacketClass",
    "PostSenseContext",
    "PowerIntent",
    "PreSenseContext",
    "ResourceState",
    "ResourceStepResult",
    "validate_fast_decision",
    "validate_power_intent",
]
