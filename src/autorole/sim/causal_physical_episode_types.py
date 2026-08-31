"""Immutable public values for shared-world causal episode execution."""

from __future__ import annotations

from dataclasses import dataclass

from autorole.sim.episode_types import (
    FastDecisionReservation,
    PostSenseContext,
    PreSenseContext,
    ResourceStepResult,
)
from autorole.sim.resource_accounting import (
    LogicalApplicationWork,
    WorkVector,
)
from autorole.sim.routed_event_transport_types import (
    NodeTransportWork,
    RoutedBatchResult,
)


def _positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class CausalEpisodeSpec:
    """Fixed causal clock and transport-feedback timing for one episode."""

    step_duration_us: int = 100_000
    ack_delay_steps: int = 1

    def __post_init__(self) -> None:
        _positive_integer(self.step_duration_us, "step_duration_us")
        _positive_integer(self.ack_delay_steps, "ack_delay_steps")


@dataclass(frozen=True)
class EpisodeNodeLedger:
    """Four distinct accounting layers; values are never added across layers.

    Battery and resource-controller units are abstract logical action credits,
    not calibrated energy. Retry/frame/ACK/RX costs remain in ``transport``.
    """

    node: int
    requested_resource: WorkVector
    realized_resource: WorkVector
    reserved_logical: LogicalApplicationWork
    realized_logical: LogicalApplicationWork
    transport: NodeTransportWork

    def __post_init__(self) -> None:
        if type(self.node) is not int or self.node < 0:
            raise ValueError("node must be a non-negative integer")
        for value in (self.reserved_logical, self.realized_logical):
            if value.node != self.node:
                raise ValueError("logical-work rows must match the ledger node")
        if self.transport.node != self.node:
            raise ValueError("transport work must match the ledger node")
        if (
            self.realized_logical.origin_payload_bytes
            > self.reserved_logical.origin_payload_bytes
            or self.realized_logical.relay_payload_byte_hops
            > self.reserved_logical.relay_payload_byte_hops
        ):
            raise ValueError("realized logical work exceeds reserved logical work")
        if (
            self.requested_resource.origin_payload_bytes
            != self.reserved_logical.origin_payload_bytes
            or self.requested_resource.relay_logical_payload_byte_hops
            != self.reserved_logical.relay_payload_byte_hops
        ):
            raise ValueError("requested resource work differs from its reservation")
        if (
            self.realized_resource.origin_payload_bytes
            != self.realized_logical.origin_payload_bytes
            or self.realized_resource.relay_logical_payload_byte_hops
            != self.realized_logical.relay_payload_byte_hops
        ):
            raise ValueError("settled resource work differs from transport logical work")


@dataclass(frozen=True)
class CausalStepReceipt:
    """Actor-safe proof that one step committed, containing no hidden outcome."""

    step: int
    next_step: int
    episode_complete: bool

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ValueError("step must be a non-negative integer")
        if self.next_step != self.step + 1:
            raise ValueError("next_step must immediately follow step")
        if type(self.episode_complete) is not bool:
            raise ValueError("episode_complete must be boolean")


@dataclass(frozen=True)
class CausalEpisodeStepResult:
    step: int
    pre_sense: tuple[PreSenseContext, ...]
    post_sense: tuple[PostSenseContext, ...]
    reservations: tuple[FastDecisionReservation, ...]
    resources: tuple[ResourceStepResult, ...]
    batch: RoutedBatchResult
    node_ledgers: tuple[EpisodeNodeLedger, ...]
    harvest_after_step: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ValueError("step must be a non-negative integer")
        count = len(self.pre_sense)
        rows = (
            self.post_sense,
            self.reservations,
            self.resources,
            self.batch.work,
            self.batch.logical_work,
            self.node_ledgers,
            self.harvest_after_step,
        )
        if count == 0 or any(len(row) != count for row in rows):
            raise ValueError("episode result must contain one row per node")
        if self.batch.step != self.step:
            raise ValueError("batch and episode steps differ")
        for node in range(count):
            reservation = self.reservations[node]
            logical = self.batch.logical_work_for(node)
            transport = self.batch.work_for(node)
            resource = self.resources[node]
            ledger = self.node_ledgers[node]
            pre = self.pre_sense[node].observation
            post = self.post_sense[node].observation
            if (
                (pre.node_id, pre.step, pre.phase)
                != (node, self.step, "pre_sense")
                or (post.node_id, post.step, post.phase)
                != (node, self.step, "post_sense")
            ):
                raise ValueError("causal contexts are not canonically node/time ordered")
            if (
                reservation.node_id != node
                or reservation.step != self.step
                or reservation.reserved_work.node != node
                or reservation.reserved_work.origin_payload_bytes
                != reservation.decision.payload_bytes
            ):
                raise ValueError("reservations are not canonically node ordered")
            if (
                transport.node != node
                or resource.accounting.node_id != node
                or resource.accounting.step != self.step
            ):
                raise ValueError("resource results are not canonically node ordered")
            if (
                resource.pre_sense != self.pre_sense[node].observation
                or resource.post_sense != self.post_sense[node].observation
                or resource.intent != self.post_sense[node].intent
                or resource.decision != reservation.decision
            ):
                raise ValueError("resource result does not match its causal contexts")
            if (
                ledger.node != node
                or ledger.requested_resource != resource.accounting.requested
                or ledger.realized_resource != resource.accounting.realized
                or ledger.reserved_logical != reservation.reserved_work
                or ledger.realized_logical != logical
                or ledger.transport != transport
            ):
                raise ValueError("node ledger is not joined to transport logical work")
        if any(type(value) is not int or value < 0 for value in self.harvest_after_step):
            raise ValueError("harvest rows must be non-negative integers")


__all__ = [
    "CausalEpisodeSpec",
    "CausalEpisodeStepResult",
    "CausalStepReceipt",
    "EpisodeNodeLedger",
]
