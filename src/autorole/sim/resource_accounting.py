"""Immutable per-node resource work and cost-accounting types."""

from __future__ import annotations

from dataclasses import dataclass


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class ResourceCostModel:
    """Integer work-to-battery contract for deterministic controller tests."""

    tiny_compute_units: int = 1
    rich_compute_units: int = 4
    relay_compute_units_per_logical_byte_hop: int = 1
    battery_per_sensing_op: int = 2
    battery_per_compute_unit: int = 1
    battery_per_radio_wakeup: int = 1
    listen_quantum_us: int = 1_000
    battery_per_listen_quantum: int = 1
    battery_per_tx_byte: int = 1
    battery_per_mode_switch: int = 1

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _integer(getattr(self, name), name)
        if self.tiny_compute_units == 0 or self.rich_compute_units == 0:
            raise ValueError("compute tiers must consume positive compute units")
        if self.rich_compute_units < self.tiny_compute_units:
            raise ValueError("rich compute cannot cost less than tiny compute")
        if self.listen_quantum_us == 0:
            raise ValueError("listen_quantum_us must be positive")

    def compute_units(self, tier: str) -> int:
        if tier == "none":
            return 0
        if tier == "tiny":
            return self.tiny_compute_units
        if tier == "rich":
            return self.rich_compute_units
        raise ValueError("unknown compute tier")


@dataclass(frozen=True)
class WorkVector:
    """Disjoint logical work; frame overhead and retries stay in transport."""

    sensing_ops: int = 0
    compute_units: int = 0
    sleep_steps: int = 0
    radio_wakeups: int = 0
    radio_listen_us: int = 0
    origin_payload_bytes: int = 0
    relay_logical_payload_byte_hops: int = 0
    mode_switches: int = 0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _integer(getattr(self, name), name)

    def __add__(self, other: object) -> "WorkVector":
        if not isinstance(other, WorkVector):
            return NotImplemented
        return WorkVector(**{
            name: getattr(self, name) + getattr(other, name)
            for name in self.__dataclass_fields__
        })

    @classmethod
    def zero(cls) -> "WorkVector":
        return cls()


@dataclass(frozen=True)
class WorkAccounting:
    node_id: int
    step: int
    requested: WorkVector
    realized: WorkVector

    def __post_init__(self) -> None:
        _integer(self.node_id, "node_id")
        _integer(self.step, "step")
        if not isinstance(self.requested, WorkVector) or not isinstance(
            self.realized, WorkVector
        ):
            raise TypeError("requested and realized must be WorkVector values")


@dataclass(frozen=True)
class RemainingResources:
    sensing: int
    compute_units: int
    listen_us: int
    tx_bytes: int
    relay_logical_byte_hops: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _integer(getattr(self, name), name)


@dataclass(frozen=True)
class LogicalRelayWork:
    """Logical forwarded payload work, counting each path hop exactly once.

    Retries, frame bytes, ACKs, and airtime are deliberately excluded and remain
    exclusively in the transport ledger.
    """

    payload_byte_hops: int = 0

    def __post_init__(self) -> None:
        _integer(self.payload_byte_hops, "payload_byte_hops")


@dataclass(frozen=True)
class LogicalApplicationWork:
    """Deduplicated application work realized by one node in one batch.

    Origin bytes count only when the first path hop was actually attempted.
    Relay bytes count each actually attempted intermediate path hop once.  Neither
    field includes retries, frame overhead, ACKs, or airtime.
    """

    node: int
    origin_payload_bytes: int = 0
    relay_payload_byte_hops: int = 0

    def __post_init__(self) -> None:
        for name in (
            "node", "origin_payload_bytes", "relay_payload_byte_hops"
        ):
            _integer(getattr(self, name), name)


__all__ = [
    "LogicalApplicationWork",
    "LogicalRelayWork",
    "RemainingResources",
    "ResourceCostModel",
    "WorkAccounting",
    "WorkVector",
]
