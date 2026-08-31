"""Causal multi-hop transport over one immutable physical radio graph.

This is the content-carrying transport seam for new physical tasks.  It keeps
legacy ``CausalMeshSimulator.route_payload`` unchanged while reusing the same
event backend for frame airtime, half-duplex serialization, ACKs, retries and
deadlines.  Requests are canonicalized before each hop wave, making a batch
independent of caller iteration order.

Receiver delivery is evaluator state.  A policy can obtain hop-local ACK or
timeout feedback only through :meth:`pop_sender_feedback`, after the configured
causal step delay.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence

from autorole.sim.event_network import (
    BurstLossConfig,
    DetailedEventNetworkBackend,
    NetworkScenario,
    RadioProfile,
    TxRequest,
)
from autorole.sim.keyed_link_outcomes import (
    KeyedFrameSample,
    KeyedLinkOutcomes,
    KeyedPacketIdentity,
)
from autorole.sim.physical_world import PhysicalRadioGraph
from autorole.sim.routed_event_transport_support import (
    _HopWorkContext,
    account_logical_application_work,
    account_transport_work,
    assert_batch_bounds,
)
from autorole.sim.routed_event_transport_types import (
    DeliveredPayload,
    DirectedLinkAvailability,
    LogicalApplicationWork,
    NodeRadioState,
    NodeTransportWork,
    PacketClass,
    PacketRouteResult,
    RouteStatus,
    RoutedBatchResult,
    RoutedPacketRequest,
    SemanticPacketKey,
    SenderFeedback,
)


@dataclass
class _RouteProgress:
    request: RoutedPacketRequest
    path: tuple[int, ...]
    deadline_us: int
    next_hop: int = 0
    status: RouteStatus | None = None
    executed_hops: int = 0
    attempts: int = 0
    retries: int = 0
    saw_unconfirmed: bool = False
    receiver_delivery_time_us: int | None = None
    completed_at_us: int = 0


class _RadioGatedKeyedOutcomes:
    """Overlay deterministic receiver/ACK radio gates on keyed link draws."""

    SCHEMA = "autorole.routed-radio-gates.v1"

    def __init__(self, transport_seed: int) -> None:
        self.transport_seed = transport_seed
        self._base = KeyedLinkOutcomes(transport_seed)
        self._blocked_data: set[KeyedPacketIdentity] = set()
        self._blocked_ack: set[KeyedPacketIdentity] = set()

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "schema": self.SCHEMA,
            "transport_seed": self.transport_seed,
            "base": self._base.descriptor,
            "gate_scope": "per_logical_path_hop",
        }

    def set_gates(
        self,
        identity: KeyedPacketIdentity,
        *,
        data_receiver_enabled: bool,
        ack_receiver_enabled: bool,
    ) -> None:
        if not data_receiver_enabled:
            self._blocked_data.add(identity)
        if not ack_receiver_enabled:
            self._blocked_ack.add(identity)

    def sample(
        self,
        identity: KeyedPacketIdentity,
        *,
        retry_attempt: int,
        frame_type: str,
        burst_loss,
    ) -> KeyedFrameSample:
        blocked = (
            identity in self._blocked_data
            if frame_type == "data"
            else identity in self._blocked_ack
        )
        if blocked:
            return KeyedFrameSample(
                lost=True,
                bad_before=True,
                bad_after=True,
                drop_probability=1.0,
                transition_probability=0.0,
            )
        return self._base.sample(
            identity,
            retry_attempt=retry_attempt,
            frame_type=frame_type,
            burst_loss=burst_loss,
        )


class RoutedEventTransport:
    """Execute stable H<=3 routes and retain causal sender feedback."""

    def __init__(
        self,
        graph: PhysicalRadioGraph,
        *,
        transport_seed: int,
        radio: RadioProfile | None = None,
        burst_loss: BurstLossConfig | None = None,
        ack_delay_steps: int = 1,
    ) -> None:
        if not isinstance(graph, PhysicalRadioGraph):
            raise TypeError("graph must be PhysicalRadioGraph")
        if type(transport_seed) is not int or transport_seed < 0:
            raise ValueError("transport_seed must be a non-negative integer")
        if type(ack_delay_steps) is not int or ack_delay_steps < 1:
            raise ValueError("ack_delay_steps must be a positive integer")
        self.graph = graph
        self.transport_seed = transport_seed
        self.radio = radio or RadioProfile()
        self.burst_loss = burst_loss or BurstLossConfig()
        self.radio.validate()
        self.burst_loss.validate()
        self.ack_delay_steps = ack_delay_steps
        self._adjacency = self._build_adjacency(graph)
        self._physical_links = frozenset(
            (source, destination)
            for source, destination, _ in graph.directed_link_distances_m
        )
        self._pending_feedback: list[SenderFeedback] = []
        self._used_keys: set[SemanticPacketKey] = set()

    @property
    def node_count(self) -> int:
        return self.graph.world_spec.node_count

    def fixed_path(self, src: int, dst: int) -> tuple[int, ...] | None:
        """Return the lexicographically stable shortest physical route."""

        self._validate_node(src, "src")
        self._validate_node(dst, "dst")
        parent: dict[int, int | None] = {src: None}
        queue = deque((src,))
        while queue and dst not in parent:
            node = queue.popleft()
            for neighbor in self._adjacency[node]:
                if neighbor not in parent:
                    parent[neighbor] = node
                    queue.append(neighbor)
        if dst not in parent:
            return None
        path = [dst]
        while path[-1] != src:
            previous = parent[path[-1]]
            if previous is None:
                raise RuntimeError("physical route parent chain ended early")
            path.append(previous)
        return tuple(reversed(path))

    def execute_batch(
        self,
        requests: Iterable[RoutedPacketRequest],
        *,
        step: int,
        radio_states: Sequence[NodeRadioState],
        start_time_us: int,
        deadline_us: int,
        link_availability: DirectedLinkAvailability | None = None,
    ) -> RoutedBatchResult:
        """Execute one canonical packet batch without exposing feedback early.

        A request's ``hop_limit`` bounds its full origin-selected route.  Every
        intermediate node is separately gated by its ``relay`` radio state; relay
        nodes do not apply another hop limit.
        """

        self._validate_batch_clock(step, start_time_us, deadline_us)
        states = tuple(radio_states)
        if len(states) != self.node_count or any(
            not isinstance(state, NodeRadioState) for state in states
        ):
            raise ValueError("radio_states must contain one NodeRadioState per node")
        batch_duration_us = deadline_us - start_time_us
        if any(state.listen_window_us > batch_duration_us for state in states):
            raise ValueError("node listen_window_us cannot exceed the batch duration")
        availability = (
            DirectedLinkAvailability(step=step)
            if link_availability is None
            else link_availability
        )
        if not isinstance(availability, DirectedLinkAvailability):
            raise TypeError(
                "link_availability must be DirectedLinkAvailability or None"
            )
        if availability.step != step:
            raise ValueError("link availability step must match the transport batch")
        unknown_links = availability.unavailable_links.difference(
            self._physical_links
        )
        if unknown_links:
            raise ValueError(
                "link availability may gate only directed physical graph edges"
            )
        items = tuple(requests)
        if any(not isinstance(item, RoutedPacketRequest) for item in items):
            raise TypeError("requests must contain RoutedPacketRequest values")
        keys = tuple(item.key for item in items)
        if len(keys) != len(set(keys)):
            raise ValueError("one batch contains duplicate semantic packet keys")
        if set(keys).intersection(self._used_keys):
            raise ValueError("semantic packet key was already executed")
        for item in items:
            if item.key.step != step:
                raise ValueError("packet key step must match the transport batch step")
            self._validate_node(item.key.src, "packet src")
            self._validate_node(item.key.dst, "packet dst")
            resolved_deadline = deadline_us if item.deadline_us is None else item.deadline_us
            if not start_time_us <= resolved_deadline <= deadline_us:
                raise ValueError(
                    "packet deadline must be within the transport batch"
                )
        resolved_paths = {
            item.key: self.fixed_path(item.key.src, item.key.dst) for item in items
        }
        for item in items:
            path = resolved_paths[item.key]
            intermediate = () if path is None else path[1:-1]
            admitted_prefix = frozenset(intermediate[: len(item.admitted_relays)])
            if item.admitted_relays != admitted_prefix:
                raise ValueError(
                    "admitted_relays must be a continuous fixed-path prefix"
                )
        ordered = tuple(sorted(items, key=lambda item: item.key))
        self._used_keys.update(keys)

        trace: list[dict[str, object]] = []
        outcomes = _RadioGatedKeyedOutcomes(self.transport_seed)
        scenario = NetworkScenario.from_physical_radio_graph(
            self.graph,
            seed=self.transport_seed,
            run_id=f"routed-event-step-{step}-{self.graph.graph_sha256[:12]}",
            start_time_us=start_time_us,
        )
        backend = DetailedEventNetworkBackend(
            scenario,
            self.radio,
            self.burst_loss,
            trace_sink=trace.append,
            keyed_outcomes=outcomes,
        )
        progress_rows: dict[SemanticPacketKey, _RouteProgress] = {}
        deliveries: list[DeliveredPayload] = []
        new_feedback: list[SenderFeedback] = []
        frontier: list[_RouteProgress] = []
        for item in ordered:
            path = resolved_paths[item.key]
            route = _RouteProgress(
                request=item,
                path=() if path is None else path,
                deadline_us=deadline_us if item.deadline_us is None else item.deadline_us,
                completed_at_us=start_time_us,
            )
            progress_rows[item.key] = route
            if path is None:
                route.status = "unreachable"
            elif not states[item.key.src].awake:
                route.status = "source_asleep"
            elif len(path) - 1 > item.hop_limit:
                route.status = "outside_horizon"
            elif len(path) == 1:
                route.status = "delivered"
                route.receiver_delivery_time_us = start_time_us
                deliveries.append(DeliveredPayload(
                    item.key, item.key.dst, item.payload, start_time_us
                ))
            else:
                frontier.append(route)

        contexts: dict[str, _HopWorkContext] = {}
        while frontier:
            submissions: list[TxRequest] = []
            identities: dict[str, KeyedPacketIdentity] = {}
            submitted_routes: dict[str, _RouteProgress] = {}
            for route in sorted(frontier, key=lambda row: row.request.key):
                hop = route.next_hop
                left, right = route.path[hop : hop + 2]
                hop_deadline_us = route.deadline_us
                if states[right].can_receive:
                    hop_deadline_us = min(
                        hop_deadline_us,
                        start_time_us + states[right].listen_window_us,
                    )
                if states[left].can_receive:
                    hop_deadline_us = min(
                        hop_deadline_us,
                        start_time_us + states[left].listen_window_us,
                    )
                if backend.now_us > hop_deadline_us:
                    route.status = "deadline_expired"
                    route.completed_at_us = backend.now_us
                    continue
                packet_id = route.request.key.packet_id(hop)
                identity = KeyedPacketIdentity(
                    logical_step=step,
                    logical_packet=route.request.key.logical_packet,
                    packet_src=route.request.key.src,
                    packet_dst=route.request.key.dst,
                    path_hop=hop,
                    link_src=left,
                    link_dst=right,
                )
                outcomes.set_gates(
                    identity,
                    data_receiver_enabled=(
                        states[right].can_receive
                        and availability.permits(left, right)
                    ),
                    ack_receiver_enabled=(
                        states[left].can_receive
                        and availability.permits(right, left)
                    ),
                )
                submissions.append(TxRequest(
                    packet_id=packet_id,
                    time_us=backend.now_us,
                    src=left,
                    dst=right,
                    payload=route.request.payload,
                    ack=True,
                    deadline_us=hop_deadline_us,
                ))
                identities[packet_id] = identity
                submitted_routes[packet_id] = route
                contexts[packet_id] = _HopWorkContext(
                    route.request.key, hop, len(route.request.payload)
                )
            if not submissions:
                break
            backend.submit(submissions, outcome_keys=identities)
            hop_outcomes = {
                outcome.packet_id: outcome for outcome in backend.run_until_idle()
            }
            if set(hop_outcomes) != set(submitted_routes):
                raise RuntimeError("one routed hop did not produce exactly one outcome")
            next_frontier: list[_RouteProgress] = []
            for packet_id in sorted(submitted_routes):
                route = submitted_routes[packet_id]
                outcome = hop_outcomes[packet_id]
                hop = route.next_hop
                left, right = route.path[hop : hop + 2]
                route.executed_hops += int(outcome.attempts > 0)
                route.attempts += outcome.attempts
                route.retries += outcome.retries
                route.completed_at_us = outcome.time_us
                feedback = SenderFeedback(
                    key=route.request.key,
                    node=left,
                    next_hop=right,
                    path_hop=hop,
                    acknowledged=outcome.status == "delivered",
                    available_step=step + self.ack_delay_steps,
                    observed_at_us=outcome.time_us,
                    packet_status=outcome.status,
                )
                new_feedback.append(feedback)
                if outcome.payload is None:
                    route.status = (
                        "deadline_expired"
                        if outcome.status == "deadline_expired"
                        else "dropped"
                    )
                    continue
                if outcome.payload != route.request.payload:
                    raise RuntimeError("event backend changed routed payload bytes")
                route.saw_unconfirmed |= outcome.status == "delivered_unconfirmed"
                if hop == len(route.path) - 2:
                    route.receiver_delivery_time_us = outcome.received_at_us
                    route.status = (
                        "delivered_unconfirmed"
                        if route.saw_unconfirmed else "delivered"
                    )
                    if outcome.received_at_us is None:
                        raise RuntimeError("delivered route has no receiver timestamp")
                    deliveries.append(DeliveredPayload(
                        route.request.key,
                        route.request.key.dst,
                        outcome.payload,
                        outcome.received_at_us,
                    ))
                elif (
                    not states[right].can_relay
                    or right not in route.request.admitted_relays
                ):
                    route.status = "relay_blocked"
                else:
                    route.next_hop += 1
                    next_frontier.append(route)
            frontier = next_frontier

        work = account_transport_work(
            trace=trace,
            contexts=contexts,
            states=states,
            radio=self.radio,
            node_count=self.node_count,
        )
        logical_work = account_logical_application_work(
            trace=trace, contexts=contexts, node_count=self.node_count
        )
        route_results = tuple(
            self._route_result(progress_rows[item.key]) for item in ordered
        )
        assert_batch_bounds(
            start_time_us=start_time_us,
            deadline_us=deadline_us,
            backend_now_us=backend.now_us,
            trace=trace,
            routes=route_results,
            deliveries=deliveries,
            feedback=new_feedback,
        )
        self._pending_feedback.extend(new_feedback)
        self._pending_feedback.sort(key=self._feedback_sort_key)
        return RoutedBatchResult(
            step=step,
            scenario_hash=backend.scenario_hash,
            routes=route_results,
            deliveries=tuple(sorted(deliveries, key=lambda row: row.key)),
            scheduled_sender_feedback=tuple(sorted(
                new_feedback, key=self._feedback_sort_key
            )),
            work=work,
            logical_work=logical_work,
            trace=tuple(dict(row) for row in trace),
        )

    def pop_sender_feedback(
        self, *, step: int, node: int
    ) -> tuple[SenderFeedback, ...]:
        """Return and consume feedback causally available to one node."""

        if type(step) is not int or step < 0:
            raise ValueError("step must be a non-negative integer")
        self._validate_node(node, "node")
        ready = tuple(
            row for row in self._pending_feedback
            if row.node == node and row.available_step <= step
        )
        self._pending_feedback = [
            row for row in self._pending_feedback
            if not (row.node == node and row.available_step <= step)
        ]
        return ready

    def discard_sender_feedback(self, *, node: int) -> int:
        """Drop all pending hop feedback when a node loses volatile state."""

        self._validate_node(node, "node")
        before = len(self._pending_feedback)
        self._pending_feedback = [
            row for row in self._pending_feedback if row.node != node
        ]
        return before - len(self._pending_feedback)

    def _route_result(self, route: _RouteProgress) -> PacketRouteResult:
        if route.status is None:
            raise RuntimeError("routed packet has no terminal status")
        delivered = route.receiver_delivery_time_us is not None
        return PacketRouteResult(
            key=route.request.key,
            path=route.path,
            admitted_relays=route.request.admitted_relays,
            status=route.status,
            payload_bytes=len(route.request.payload),
            planned_hops=max(len(route.path) - 1, 0),
            planned_frame_byte_hops=(
                max(len(route.path) - 1, 0)
                * (
                    len(route.request.payload)
                    + self.radio.frame_overhead_bytes
                    + self.radio.ack_bytes
                )
            ),
            executed_hops=route.executed_hops,
            attempts=route.attempts,
            retries=route.retries,
            receiver_delivered=delivered,
            all_hops_acknowledged=delivered and route.status == "delivered",
            receiver_delivery_time_us=route.receiver_delivery_time_us,
            completed_at_us=route.completed_at_us,
        )

    @staticmethod
    def _feedback_sort_key(row: SenderFeedback) -> tuple[object, ...]:
        return (
            row.available_step,
            row.node,
            row.key,
            row.path_hop,
        )

    @staticmethod
    def _build_adjacency(graph: PhysicalRadioGraph) -> tuple[tuple[int, ...], ...]:
        adjacency = [set() for _ in range(graph.world_spec.node_count)]
        for source, destination, _ in graph.directed_link_distances_m:
            adjacency[source].add(destination)
        return tuple(tuple(sorted(neighbors)) for neighbors in adjacency)

    def _validate_node(self, node: int, name: str) -> None:
        if type(node) is not int or not 0 <= node < self.node_count:
            raise ValueError(f"{name} must identify a physical radio node")

    @staticmethod
    def _validate_batch_clock(
        step: int, start_time_us: int, deadline_us: int
    ) -> None:
        values = {
            "step": step,
            "start_time_us": start_time_us,
            "deadline_us": deadline_us,
        }
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError("batch clock values must be non-negative integers")
        if deadline_us < start_time_us:
            raise ValueError("deadline_us cannot precede start_time_us")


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
    "RoutedEventTransport",
    "RoutedPacketRequest",
    "SemanticPacketKey",
    "SenderFeedback",
]
