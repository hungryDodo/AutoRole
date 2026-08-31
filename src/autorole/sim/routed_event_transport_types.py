"""Value types for causal, physically routed event-network batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from autorole.sim.resource_accounting import LogicalApplicationWork


PacketClass = Literal["task", "control"]
RouteStatus = Literal[
    "delivered",
    "delivered_unconfirmed",
    "dropped",
    "deadline_expired",
    "outside_horizon",
    "unreachable",
    "source_asleep",
    "relay_blocked",
]


def _non_negative_integer(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, order=True)
class SemanticPacketKey:
    """Arm-independent identity for one logical application packet.

    ``semantic_slot`` names protocol meaning, not an arm-local issue ordinal.
    The packet class is encoded into the event backend's integer logical slot,
    so task and control packets cannot alias.
    """

    step: int
    semantic_slot: int
    src: int
    dst: int
    packet_class: PacketClass = "task"

    def __post_init__(self) -> None:
        for name in ("step", "semantic_slot", "src", "dst"):
            _non_negative_integer(getattr(self, name), name)
        if self.packet_class not in ("task", "control"):
            raise ValueError("packet_class must be 'task' or 'control'")

    @property
    def logical_packet(self) -> int:
        class_code = 0 if self.packet_class == "task" else 1
        return 2 * self.semantic_slot + class_code

    def packet_id(self, path_hop: int) -> str:
        hop = _non_negative_integer(path_hop, "path_hop")
        class_code = "t" if self.packet_class == "task" else "c"
        return (
            f"routed-s{self.step}-{class_code}{self.semantic_slot}-"
            f"{self.src}-{self.dst}-h{hop}"
        )


@dataclass(frozen=True)
class RoutedPacketRequest:
    """One origin packet and its end-to-end physical-route horizon.

    ``hop_limit`` belongs to the origin request: it limits the total fixed route
    length.  Intermediate nodes do not contribute another hop limit; each one
    must independently enable ``NodeRadioState.relay`` for the packet to proceed.
    """

    key: SemanticPacketKey
    payload: bytes
    hop_limit: int
    deadline_us: int | None = None
    admitted_relays: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.key, SemanticPacketKey):
            raise TypeError("key must be SemanticPacketKey")
        object.__setattr__(self, "payload", bytes(self.payload))
        if type(self.hop_limit) is not int or self.hop_limit not in (0, 1, 2, 3):
            raise ValueError("hop_limit must be one of 0, 1, 2, or 3")
        if self.deadline_us is not None:
            _non_negative_integer(self.deadline_us, "deadline_us")
        relays = frozenset(self.admitted_relays)
        for relay in relays:
            _non_negative_integer(relay, "admitted relay")
        object.__setattr__(self, "admitted_relays", relays)


@dataclass(frozen=True)
class DirectedLinkAvailability:
    """Actor-hidden availability gate for directed physical links at one step.

    Routing remains fixed on the physical graph.  A listed directed link drops
    frames sent over that direction; the reverse direction is independent, so
    data and ACK availability can differ.  Inputs are copied into a ``frozenset``
    to prevent a caller from mutating a gate after batch admission.
    """

    step: int
    unavailable_links: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self) -> None:
        _non_negative_integer(self.step, "step")
        try:
            links = frozenset(tuple(link) for link in self.unavailable_links)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "unavailable_links must contain directed node pairs"
            ) from error
        for link in links:
            if len(link) != 2:
                raise ValueError(
                    "unavailable_links must contain directed node pairs"
                )
            source, destination = link
            _non_negative_integer(source, "unavailable link source")
            _non_negative_integer(destination, "unavailable link destination")
            if source == destination:
                raise ValueError("an unavailable directed link cannot be a self edge")
        object.__setattr__(self, "unavailable_links", links)

    def permits(self, source: int, destination: int) -> bool:
        return (source, destination) not in self.unavailable_links


@dataclass(frozen=True)
class NodeRadioState:
    """Radio state held for one transport batch.

    An awake node may transmit while not listening. Receiving data or an ACK
    requires both ``awake`` and ``listening``. Forwarding additionally requires
    ``relay``. The contiguous listen window begins at the batch start.  Relay
    eligibility is a per-node gate; the origin request's ``hop_limit`` alone
    bounds the complete route.
    """

    awake: bool
    listening: bool
    relay: bool
    listen_window_us: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not bool for value in (
            self.awake, self.listening, self.relay
        )):
            raise ValueError("radio state fields must be booleans")
        _non_negative_integer(self.listen_window_us, "listen_window_us")
        if self.listening and not self.awake:
            raise ValueError("a sleeping node cannot enable listening")
        if self.listening != (self.listen_window_us > 0):
            raise ValueError(
                "listening must correspond to a positive listen_window_us"
            )

    @property
    def can_receive(self) -> bool:
        return self.awake and self.listening and self.listen_window_us > 0

    @property
    def can_relay(self) -> bool:
        return self.can_receive and self.relay


@dataclass(frozen=True)
class DeliveredPayload:
    key: SemanticPacketKey
    receiver: int
    payload: bytes
    received_at_us: int


@dataclass(frozen=True)
class SenderFeedback:
    """Causal hop ACK/timeout feedback, released only at ``available_step``."""

    key: SemanticPacketKey
    node: int
    next_hop: int
    path_hop: int
    acknowledged: bool
    available_step: int
    observed_at_us: int
    packet_status: str


@dataclass(frozen=True)
class NodeTransportWork:
    node: int
    originated_task_payload_byte_hops: int
    originated_control_payload_byte_hops: int
    relayed_payload_byte_hops: int
    tx_frame_bytes: int
    rx_frame_bytes: int
    tx_airtime_us: int
    rx_airtime_us: int
    idle_listen_us: int
    data_tx_attempts: int
    retry_attempts: int


@dataclass(frozen=True)
class PacketRouteResult:
    key: SemanticPacketKey
    path: tuple[int, ...]
    admitted_relays: frozenset[int]
    status: RouteStatus
    payload_bytes: int
    planned_hops: int
    planned_frame_byte_hops: int
    executed_hops: int
    attempts: int
    retries: int
    receiver_delivered: bool
    all_hops_acknowledged: bool
    receiver_delivery_time_us: int | None
    completed_at_us: int


@dataclass(frozen=True)
class RoutedBatchResult:
    step: int
    scenario_hash: str
    routes: tuple[PacketRouteResult, ...]
    deliveries: tuple[DeliveredPayload, ...]
    scheduled_sender_feedback: tuple[SenderFeedback, ...]
    work: tuple[NodeTransportWork, ...]
    logical_work: tuple[LogicalApplicationWork, ...]
    trace: tuple[dict[str, object], ...]

    def __post_init__(self) -> None:
        if len(self.logical_work) != len(self.work) or any(
            row.node != node for node, row in enumerate(self.logical_work)
        ):
            raise ValueError(
                "logical_work must contain one canonically ordered row per node"
            )

    def route(self, key: SemanticPacketKey) -> PacketRouteResult:
        matches = tuple(route for route in self.routes if route.key == key)
        if len(matches) != 1:
            raise KeyError("batch does not contain exactly one matching route")
        return matches[0]

    def work_for(self, node: int) -> NodeTransportWork:
        if type(node) is not int or not 0 <= node < len(self.work):
            raise ValueError("node is outside the batch")
        return self.work[node]

    def logical_work_for(self, node: int) -> LogicalApplicationWork:
        if type(node) is not int or not 0 <= node < len(self.logical_work):
            raise ValueError("node is outside the batch")
        work = self.logical_work[node]
        if work.node != node:
            raise RuntimeError("logical work rows are not canonically node ordered")
        return work

    @property
    def planned_frame_byte_hops(self) -> int:
        return sum(route.planned_frame_byte_hops for route in self.routes)


__all__ = [
    "DeliveredPayload",
    "DirectedLinkAvailability",
    "LogicalApplicationWork",
    "NodeRadioState",
    "NodeTransportWork",
    "PacketClass",
    "PacketRouteResult",
    "RouteStatus",
    "RoutedBatchResult",
    "RoutedPacketRequest",
    "SemanticPacketKey",
    "SenderFeedback",
]
