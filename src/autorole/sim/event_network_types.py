from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from autorole.graph.topology import Topology


PacketStatus = Literal["delivered", "delivered_unconfirmed", "dropped", "deadline_expired"]


@dataclass(frozen=True)
class NetworkScenario:
    node_count: int
    directed_links: tuple[tuple[int, int], ...]
    seed: int = 0
    run_id: str = "event-network"
    start_time_us: int = 0
    directed_link_distances_m: tuple[tuple[int, int, float], ...] = ()
    coordinate_sha256: str | None = None

    def __post_init__(self) -> None:
        links = tuple(
            sorted({
                (int(source), int(destination))
                for source, destination in self.directed_links
            })
        )
        object.__setattr__(self, "node_count", int(self.node_count))
        object.__setattr__(self, "directed_links", links)
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "run_id", str(self.run_id))
        object.__setattr__(self, "start_time_us", int(self.start_time_us))
        distance_map: dict[tuple[int, int], float] = {}
        for source_value, destination_value, distance_value in self.directed_link_distances_m:
            edge = (int(source_value), int(destination_value))
            distance = float(distance_value)
            if edge in distance_map:
                raise ValueError("directed_link_distances_m contains a duplicate edge")
            distance_map[edge] = distance
        object.__setattr__(
            self,
            "directed_link_distances_m",
            tuple((source, destination, distance_map[(source, destination)])
                  for source, destination in sorted(distance_map)),
        )
        if self.coordinate_sha256 is not None:
            text = str(self.coordinate_sha256)
            if len(text) != 64:
                raise ValueError("coordinate_sha256 must be a hexadecimal SHA-256")
            try:
                canonical = bytes.fromhex(text).hex()
            except ValueError as error:
                raise ValueError("coordinate_sha256 must be a hexadecimal SHA-256") from error
            if len(canonical) != 64:
                raise ValueError("coordinate_sha256 must be a hexadecimal SHA-256")
            object.__setattr__(self, "coordinate_sha256", canonical)

    def validate(self) -> None:
        if self.node_count <= 0:
            raise ValueError("node_count must be positive")
        if self.start_time_us < 0:
            raise ValueError("start_time_us must be non-negative")
        if not self.run_id:
            raise ValueError("run_id must not be empty")
        for source, destination in self.directed_links:
            if not 0 <= source < self.node_count or not 0 <= destination < self.node_count:
                raise ValueError("directed_links contain an unknown node")
            if source == destination:
                raise ValueError("self links are not supported")
        distances = {
            (source, destination): distance
            for source, destination, distance in self.directed_link_distances_m
        }
        if distances:
            if self.coordinate_sha256 is None:
                raise ValueError("physical link distances require coordinate_sha256")
            if set(distances) != set(self.directed_links):
                raise ValueError("physical link distances must cover every directed link exactly")
            if any(not math.isfinite(distance) or distance <= 0.0
                   for distance in distances.values()):
                raise ValueError("physical link distances must be finite and positive")
        elif self.coordinate_sha256 is not None:
            raise ValueError("coordinate_sha256 requires physical link distances")

    @classmethod
    def from_topology(
        cls,
        topology: Topology,
        *,
        seed: int = 0,
        run_id: str = "event-network",
        start_time_us: int = 0,
    ) -> "NetworkScenario":
        links = {
            (int(source), receiver)
            for receiver in range(topology.num_nodes)
            for source in topology.neighbors[receiver]
            if int(source) >= 0
        }
        return cls(
            topology.num_nodes,
            tuple(sorted(links)),
            seed=seed,
            run_id=run_id,
            start_time_us=start_time_us,
        )

    @classmethod
    def from_physical_radio_graph(
        cls,
        graph,
        *,
        seed: int = 0,
        run_id: str = "event-network",
        start_time_us: int = 0,
    ) -> "NetworkScenario":
        from autorole.sim.physical_world import PhysicalRadioGraph

        if not isinstance(graph, PhysicalRadioGraph):
            raise TypeError("graph must be PhysicalRadioGraph")
        links = tuple(
            (source, destination)
            for source, destination, _ in graph.directed_link_distances_m
        )
        return cls(
            graph.topology.num_nodes,
            links,
            seed=seed,
            run_id=run_id,
            start_time_us=start_time_us,
            directed_link_distances_m=graph.directed_link_distances_m,
            coordinate_sha256=graph.coordinate_sha256,
        )


@dataclass(frozen=True)
class RadioProfile:
    bitrate_bps: int = 250_000
    frame_overhead_bytes: int = 9
    ack_bytes: int = 5
    propagation_delay_us: int = 1
    ack_turnaround_us: int = 192
    interframe_gap_us: int = 0
    retry_backoff_us: int = 320
    max_retries: int = 2

    def validate(self) -> None:
        if self.bitrate_bps <= 0:
            raise ValueError("bitrate_bps must be positive")
        numeric = (
            self.frame_overhead_bytes,
            self.ack_bytes,
            self.propagation_delay_us,
            self.ack_turnaround_us,
            self.interframe_gap_us,
            self.retry_backoff_us,
            self.max_retries,
        )
        if any(value < 0 for value in numeric):
            raise ValueError("radio sizes, delays and retry count must be non-negative")

    def data_airtime_us(self, payload_bytes: int) -> int:
        return _airtime_us(payload_bytes + self.frame_overhead_bytes, self.bitrate_bps)

    def ack_airtime_us(self) -> int:
        return _airtime_us(self.ack_bytes, self.bitrate_bps)


@dataclass(frozen=True)
class BurstLossConfig:
    """Two-state Gilbert-style loss sampled independently for each directed link."""

    good_drop_probability: float = 0.0
    bad_drop_probability: float = 1.0
    good_to_bad_probability: float = 0.0
    bad_to_good_probability: float = 1.0
    initial_bad: bool = False

    def validate(self) -> None:
        probabilities = (
            self.good_drop_probability,
            self.bad_drop_probability,
            self.good_to_bad_probability,
            self.bad_to_good_probability,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("burst-loss probabilities must be in [0, 1]")


@dataclass(frozen=True)
class TxRequest:
    packet_id: str
    time_us: int
    src: int
    dst: int
    payload: bytes
    ack: bool = True
    deadline_us: int | None = None
    channel: int | None = None
    tx_power_dbm: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "packet_id", str(self.packet_id))
        object.__setattr__(self, "time_us", int(self.time_us))
        object.__setattr__(self, "src", int(self.src))
        object.__setattr__(self, "dst", int(self.dst))
        object.__setattr__(self, "payload", bytes(self.payload))
        object.__setattr__(self, "ack", bool(self.ack))
        if self.deadline_us is not None:
            object.__setattr__(self, "deadline_us", int(self.deadline_us))
        if self.channel is not None:
            object.__setattr__(self, "channel", int(self.channel))
        if self.tx_power_dbm is not None:
            object.__setattr__(self, "tx_power_dbm", float(self.tx_power_dbm))
        if not self.packet_id:
            raise ValueError("packet_id must not be empty")
        if self.time_us < 0:
            raise ValueError("time_us must be non-negative")
        if self.deadline_us is not None and self.deadline_us < self.time_us:
            raise ValueError("deadline_us must not precede time_us")


@dataclass(frozen=True)
class RxEvent:
    packet_id: str
    src: int
    dst: int
    status: PacketStatus
    time_us: int
    received_at_us: int | None
    latency_us: int
    payload: bytes | None
    payload_bytes: int
    attempts: int
    retries: int
    airtime_us: int
    drop_reason: str | None = None


def _airtime_us(frame_bytes: int, bitrate_bps: int) -> int:
    if frame_bytes <= 0:
        return 0
    return int(math.ceil(frame_bytes * 8_000_000 / bitrate_bps))


__all__ = [
    "BurstLossConfig",
    "NetworkScenario",
    "PacketStatus",
    "RadioProfile",
    "RxEvent",
    "TxRequest",
]
