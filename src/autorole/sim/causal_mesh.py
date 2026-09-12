"""Scalable causal H-hop views and routed network accounting.

This module is a deliberately thin composition layer.  It reuses the project's
named graph topologies and microsecond event-network backend instead of defining
another radio model.  The old five-node S8 and Route-A implementations remain
unchanged; callers can use this simulator for exploratory N/H sweeps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from autorole.graph.topology import Topology, copy_symmetric_topology, named_topology
from autorole.sim.event_network import (
    BurstLossConfig,
    DetailedEventNetworkBackend,
    NetworkScenario,
    RadioProfile,
    TxRequest,
)
from autorole.sim.keyed_link_outcomes import KeyedLinkOutcomes, KeyedPacketIdentity
from autorole.sim.physical_world import PhysicalRadioGraph


Horizon = Literal[0, 1, 2, 3, "adaptive"]
TopologyName = Literal["line", "star", "ring", "mesh", "random_connected"]
RouteStatus = Literal[
    "local",
    "delivered",
    "delivered_unconfirmed",
    "dropped",
    "deadline_expired",
    "outside_horizon",
    "unreachable",
]


@dataclass(frozen=True)
class CausalNeighborhoodView:
    observer: int
    source_step: int
    horizon: int
    node_ids: tuple[int, ...]
    hop_distances: tuple[int, ...]
    values: np.ndarray


@dataclass(frozen=True)
class RoutedPacket:
    packet_index: int
    src: int
    dst: int
    horizon: int
    payload_bytes: int
    path: tuple[int, ...]
    status: RouteStatus
    started_at_us: int
    completed_at_us: int
    planned_hops: int
    executed_hops: int
    successful_hops: int
    attempts: int
    retries: int
    tx_byte_hops: int
    rx_byte_hops: int
    rx_listening_us: int
    latency_us: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class NetworkAccounting:
    logical_packets: int
    delivered_packets: int
    dropped_packets: int
    planned_hops: int
    executed_hops: int
    successful_hops: int
    packet_attempts: int
    retry_attempts: int
    tx_byte_hops: int
    rx_byte_hops: int
    rx_listening_us: int
    latency_total_us: int
    latency_p50_us: int
    latency_p95_us: int
    latency_p99_us: int
    latency_max_us: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class CausalMeshSimulator:
    """N-node topology with prior-only views and graph-edge route charging.

    Fixed horizons are exactly 0--3.  ``"adaptive"`` is an action surface: the
    caller must supply the integer ``adaptive_hops`` selected from its legal
    local state.  That keeps the simulator from silently consulting future or
    global task information when choosing a communication radius.
    Exact disconnected graphs require ``allow_disconnected=True``; no missing
    links are invented and unreachable routes still fail without radio attempts.
    """

    def __init__(
        self,
        *,
        node_count: int,
        topology: TopologyName | None = "ring",
        exact_topology: Topology | None = None,
        physical_radio_graph: PhysicalRadioGraph | None = None,
        max_neighbors: int | None = None,
        seed: int = 0,
        radio: RadioProfile | None = None,
        burst_loss: BurstLossConfig | None = None,
        run_id: str | None = None,
        transport_seed: int | None = None,
        keyed_transport: bool = False,
        allow_disconnected: bool = False,
    ) -> None:
        if type(allow_disconnected) is not bool:
            raise ValueError('allow_disconnected must be boolean')
        if type(node_count) is not int or node_count < 2:
            raise ValueError("node_count must be an integer >= 2")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if transport_seed is not None and (
            type(transport_seed) is not int or transport_seed < 0
        ):
            raise ValueError("transport_seed must be a non-negative integer or None")
        if type(keyed_transport) is not bool:
            raise ValueError("keyed_transport must be a boolean")
        if physical_radio_graph is not None:
            if topology is not None or exact_topology is not None:
                raise ValueError(
                    "pass exactly one of topology, exact_topology, or physical_radio_graph"
                )
            if max_neighbors is not None:
                raise ValueError("max_neighbors is derived from physical_radio_graph")
            exact_topology = physical_radio_graph.topology
        if exact_topology is None:
            if topology not in ("line", "star", "ring", "mesh", "random_connected"):
                raise ValueError("unknown topology")
        elif topology is not None:
            raise ValueError("pass either topology or exact_topology, not both")
        elif max_neighbors is not None:
            raise ValueError("max_neighbors is derived from exact_topology")
        self.node_count = node_count
        self.topology_name = (
            "physical" if physical_radio_graph is not None
            else "exact" if exact_topology is not None
            else topology
        )
        self.seed = seed
        self.transport_seed = seed if transport_seed is None else transport_seed
        self.keyed_transport = keyed_transport
        if exact_topology is not None:
            self.topology = copy_symmetric_topology(
                exact_topology, expected_nodes=node_count, require_connected=not allow_disconnected
            )
        else:
            if max_neighbors is None:
                if topology in ("star", "mesh"):
                    max_neighbors = node_count - 1
                elif topology == "random_connected":
                    max_neighbors = min(4, node_count - 1)
                else:
                    max_neighbors = min(2, node_count - 1)
            self.topology = named_topology(
                node_count,
                topology,
                max_neighbors=max_neighbors,
                seed=seed,
            )
        self.radio = radio or RadioProfile()
        self.burst_loss = burst_loss or BurstLossConfig()
        self._trace: list[dict[str, object]] = []
        scenario_args = {
            "seed": self.transport_seed,
            "run_id": run_id or f"causal-mesh-n{node_count}-{self.topology_name}-s{seed}",
        }
        scenario = (
            NetworkScenario.from_physical_radio_graph(physical_radio_graph, **scenario_args)
            if physical_radio_graph is not None
            else NetworkScenario.from_topology(self.topology, **scenario_args)
        )
        self.scenario = scenario
        self._backend = DetailedEventNetworkBackend(
            scenario,
            self.radio,
            self.burst_loss,
            trace_sink=self._trace.append,
            keyed_outcomes=(
                KeyedLinkOutcomes(self.transport_seed) if keyed_transport else None
            ),
        )
        self._routes: list[RoutedPacket] = []

    @property
    def routes(self) -> tuple[RoutedPacket, ...]:
        return tuple(self._routes)

    @property
    def trace(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(row) for row in self._trace)

    @property
    def scenario_hash(self) -> str:
        return self._backend.scenario_hash

    def resolve_horizon(
        self,
        horizon: Horizon | int | str,
        *,
        adaptive_hops: int | None = None,
    ) -> int:
        if horizon == "adaptive":
            if type(adaptive_hops) is not int or adaptive_hops not in (0, 1, 2, 3):
                raise ValueError("adaptive_hops must be one of 0, 1, 2, or 3")
            return adaptive_hops
        if type(horizon) is not int or horizon not in (0, 1, 2, 3):
            raise ValueError("horizon must be 0, 1, 2, or 3, or 'adaptive'")
        if adaptive_hops is not None:
            raise ValueError("adaptive_hops is valid only for the adaptive horizon")
        return horizon

    def nodes_within_hops(
        self,
        observer: int,
        horizon: Horizon | int | str,
        *,
        adaptive_hops: int | None = None,
    ) -> tuple[int, ...]:
        self._validate_node(observer, "observer")
        resolved = self.resolve_horizon(horizon, adaptive_hops=adaptive_hops)
        distances = self._hop_distances(observer)
        return tuple(
            sorted(
                (node for node, distance in enumerate(distances)
                 if distance <= resolved and distance < self.node_count + 1),
                key=lambda node: (distances[node], node),
            )
        )

    def causal_view(
        self,
        history: np.ndarray,
        *,
        observer: int,
        step: int,
        horizon: Horizon | int | str,
        adaptive_hops: int | None = None,
        lag_steps: int = 1,
    ) -> CausalNeighborhoodView:
        """Return a graph-bounded oracle snapshot from an explicitly earlier step.

        For a legal policy, ``history`` must itself contain only values previously
        delivered to the observer; this helper enforces time and graph bounds but
        intentionally does not invent transport for raw global history.
        """

        values = np.asarray(history)
        if values.ndim < 2 or values.shape[1] != self.node_count:
            raise ValueError("history must have shape [steps, node_count, ...]")
        if type(step) is not int or not 0 <= step < values.shape[0]:
            raise ValueError("step is outside history")
        if type(lag_steps) is not int or lag_steps < 1:
            raise ValueError("lag_steps must be a positive integer")
        source_step = step - lag_steps
        if source_step < 0:
            raise ValueError("causal view has no prior step at the requested lag")
        resolved = self.resolve_horizon(horizon, adaptive_hops=adaptive_hops)
        nodes = self.nodes_within_hops(observer, resolved)
        distances = self._hop_distances(observer)
        snapshot = np.array(values[source_step, list(nodes)], copy=True)
        snapshot.setflags(write=False)
        return CausalNeighborhoodView(
            observer=observer,
            source_step=source_step,
            horizon=resolved,
            node_ids=nodes,
            hop_distances=tuple(distances[node] for node in nodes),
            values=snapshot,
        )

    def route_payload(
        self,
        src: int,
        dst: int,
        *,
        payload_bytes: int,
        horizon: Horizon | int | str,
        adaptive_hops: int | None = None,
        requested_at_us: int | None = None,
        deadline_us: int | None = None,
        logical_step: int | None = None,
        logical_packet: int = 0,
    ) -> RoutedPacket:
        """Route one logical payload and record all actual data/ACK hop work.

        In keyed mode, ``logical_step`` and ``logical_packet`` identify the same
        semantic packet in every paired policy arm.  ``logical_packet`` must not be
        assigned from an arm-local send counter.
        """

        self._validate_node(src, "src")
        self._validate_node(dst, "dst")
        if type(payload_bytes) is not int or payload_bytes < 0:
            raise ValueError("payload_bytes must be a non-negative integer")
        if self.keyed_transport:
            if type(logical_step) is not int or logical_step < 0:
                raise ValueError(
                    "keyed transport requires a non-negative logical_step"
                )
            if type(logical_packet) is not int or logical_packet < 0:
                raise ValueError("logical_packet must be a non-negative integer")
        elif logical_step is not None:
            raise ValueError("logical_step is valid only for keyed transport")
        resolved = self.resolve_horizon(horizon, adaptive_hops=adaptive_hops)
        path = self._shortest_path(src, dst)
        started_at = self._backend.now_us if requested_at_us is None else int(requested_at_us)
        if started_at < self._backend.now_us:
            raise ValueError("requested_at_us cannot precede simulator time")
        if deadline_us is not None and deadline_us < started_at:
            raise ValueError("deadline_us cannot precede requested_at_us")
        packet_index = len(self._routes)
        if path is None:
            return self._record_empty_route(
                packet_index, src, dst, resolved, payload_bytes, (), "unreachable", started_at
            )
        planned_hops = len(path) - 1
        if planned_hops == 0:
            return self._record_empty_route(
                packet_index, src, dst, resolved, payload_bytes, path, "local", started_at
            )
        if planned_hops > resolved:
            return self._record_empty_route(
                packet_index,
                src,
                dst,
                resolved,
                payload_bytes,
                path,
                "outside_horizon",
                started_at,
            )

        attempts = retries = executed_hops = successful_hops = 0
        tx_byte_hops = rx_byte_hops = listening_us = 0
        route_status: RouteStatus = "delivered"
        saw_unconfirmed = False
        payload = bytes(payload_bytes)
        for hop_index, (left, right) in enumerate(zip(path, path[1:])):
            event_start = len(self._trace)
            request = TxRequest(
                packet_id=f"route-{packet_index}-hop-{hop_index}",
                time_us=max(started_at, self._backend.now_us),
                src=left,
                dst=right,
                payload=payload,
                ack=True,
                deadline_us=deadline_us,
            )
            if self.keyed_transport:
                identity = KeyedPacketIdentity(
                    logical_step=logical_step,
                    logical_packet=logical_packet,
                    packet_src=src,
                    packet_dst=dst,
                    path_hop=hop_index,
                    link_src=left,
                    link_dst=right,
                )
                self._backend.submit(
                    request, outcome_keys={request.packet_id: identity}
                )
            else:
                self._backend.submit(request)
            outcomes = self._backend.run_until_idle()
            if len(outcomes) != 1:
                raise RuntimeError("one physical hop must produce exactly one outcome")
            outcome = outcomes[0]
            events = self._trace[event_start:]
            data_tx = sum(row["event"] == "tx_start" for row in events)
            ack_tx = sum(row["event"] == "ack_start" for row in events)
            data_rx = sum(
                row["event"] in ("data_received", "rx_duplicate") for row in events
            )
            ack_rx = sum(row["event"] == "ack_received" for row in events)
            data_frame_bytes = payload_bytes + self.radio.frame_overhead_bytes
            tx_byte_hops += data_tx * data_frame_bytes + ack_tx * self.radio.ack_bytes
            rx_byte_hops += data_rx * data_frame_bytes + ack_rx * self.radio.ack_bytes
            listening_us += (
                data_tx * self.radio.data_airtime_us(payload_bytes)
                + ack_tx * self.radio.ack_airtime_us()
            )
            attempts += outcome.attempts
            retries += outcome.retries
            executed_hops += 1
            if outcome.received_at_us is not None:
                successful_hops += 1
            if outcome.status == "delivered_unconfirmed":
                saw_unconfirmed = True
            elif outcome.status not in ("delivered",):
                route_status = (
                    "deadline_expired"
                    if outcome.status == "deadline_expired"
                    else "dropped"
                )
                break
        if route_status == "delivered" and saw_unconfirmed:
            route_status = "delivered_unconfirmed"
        completed_at = self._backend.now_us
        route = RoutedPacket(
            packet_index=packet_index,
            src=src,
            dst=dst,
            horizon=resolved,
            payload_bytes=payload_bytes,
            path=path,
            status=route_status,
            started_at_us=started_at,
            completed_at_us=completed_at,
            planned_hops=planned_hops,
            executed_hops=executed_hops,
            successful_hops=successful_hops,
            attempts=attempts,
            retries=retries,
            tx_byte_hops=tx_byte_hops,
            rx_byte_hops=rx_byte_hops,
            rx_listening_us=listening_us,
            latency_us=completed_at - started_at,
        )
        self._routes.append(route)
        return route

    def accounting(self) -> NetworkAccounting:
        delivered_statuses = {"local", "delivered", "delivered_unconfirmed"}
        latencies = sorted(route.latency_us for route in self._routes)
        return NetworkAccounting(
            logical_packets=len(self._routes),
            delivered_packets=sum(route.status in delivered_statuses for route in self._routes),
            dropped_packets=sum(route.status not in delivered_statuses for route in self._routes),
            planned_hops=sum(route.planned_hops for route in self._routes),
            executed_hops=sum(route.executed_hops for route in self._routes),
            successful_hops=sum(route.successful_hops for route in self._routes),
            packet_attempts=sum(route.attempts for route in self._routes),
            retry_attempts=sum(route.retries for route in self._routes),
            tx_byte_hops=sum(route.tx_byte_hops for route in self._routes),
            rx_byte_hops=sum(route.rx_byte_hops for route in self._routes),
            rx_listening_us=sum(route.rx_listening_us for route in self._routes),
            latency_total_us=sum(latencies),
            latency_p50_us=self._percentile(latencies, 0.50),
            latency_p95_us=self._percentile(latencies, 0.95),
            latency_p99_us=self._percentile(latencies, 0.99),
            latency_max_us=latencies[-1] if latencies else 0,
        )

    def _record_empty_route(
        self,
        packet_index: int,
        src: int,
        dst: int,
        horizon: int,
        payload_bytes: int,
        path: tuple[int, ...],
        status: RouteStatus,
        started_at: int,
    ) -> RoutedPacket:
        route = RoutedPacket(
            packet_index,
            src,
            dst,
            horizon,
            payload_bytes,
            path,
            status,
            started_at,
            started_at,
            max(len(path) - 1, 0),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        self._routes.append(route)
        return route

    def _hop_distances(self, source: int) -> tuple[int, ...]:
        unknown = self.node_count + 1
        distances = [unknown] * self.node_count
        distances[source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in self._neighbors(node):
                if distances[neighbor] == unknown:
                    distances[neighbor] = distances[node] + 1
                    queue.append(neighbor)
        return tuple(distances)

    def _shortest_path(self, src: int, dst: int) -> tuple[int, ...] | None:
        parent: dict[int, int | None] = {src: None}
        queue = deque([src])
        while queue and dst not in parent:
            node = queue.popleft()
            for neighbor in self._neighbors(node):
                if neighbor not in parent:
                    parent[neighbor] = node
                    queue.append(neighbor)
        if dst not in parent:
            return None
        path = [dst]
        while path[-1] != src:
            previous = parent[path[-1]]
            if previous is None:
                raise RuntimeError("shortest-path parent chain ended early")
            path.append(previous)
        return tuple(reversed(path))

    def _neighbors(self, node: int) -> tuple[int, ...]:
        return tuple(sorted(int(value) for value in self.topology.neighbors[node] if value >= 0))

    def _validate_node(self, node: int, name: str) -> None:
        if type(node) is not int or not 0 <= node < self.node_count:
            raise ValueError(f"{name} must identify a node in this simulator")

    @staticmethod
    def _percentile(values: list[int], quantile: float) -> int:
        if not values:
            return 0
        return values[int(quantile * (len(values) - 1))]


__all__ = [
    "CausalMeshSimulator",
    "CausalNeighborhoodView",
    "Horizon",
    "NetworkAccounting",
    "RoutedPacket",
    "RouteStatus",
    "TopologyName",
]
