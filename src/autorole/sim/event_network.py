from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
from typing import Iterable, Mapping

import numpy as np

from autorole.sim.event_network_types import (
    BurstLossConfig,
    NetworkScenario,
    PacketStatus,
    RadioProfile,
    RxEvent,
    TxRequest,
)
from autorole.sim.keyed_link_outcomes import (
    FrameType,
    KeyedLinkOutcomes,
    KeyedPacketIdentity,
)
from autorole.sim.network_trace import CanonicalTraceEmitter, TraceSink


@dataclass
class _PacketState:
    request: TxRequest
    outcome_key: KeyedPacketIdentity | None = None
    attempts: int = 0
    cumulative_airtime_us: int = 0
    first_rx_us: int | None = None
    finalized: bool = False
    deadline_scheduled: bool = False
    last_wait_attempt: int = 0


class DetailedEventNetworkBackend:
    """Deterministic microsecond queue model for protocol-level acceptance tests.

    It deliberately models serialization, ACK/retry and faults without claiming PHY
    contention or calibrated energy fidelity. Requests sharing either endpoint are
    serialized through one half-duplex radio timeline per node.
    """

    BACKEND_VERSION = 1
    _CONTROL_PRIORITY = 0
    _ARRIVAL_PRIORITY = 10
    _READY_PRIORITY = 20
    _DEADLINE_PRIORITY = 30

    def __init__(
        self,
        scenario: NetworkScenario,
        radio: RadioProfile | None = None,
        burst_loss: BurstLossConfig | None = None,
        *,
        trace_sink: TraceSink | None = None,
        keyed_outcomes: KeyedLinkOutcomes | None = None,
    ) -> None:
        scenario.validate()
        self.scenario = scenario
        self.radio = radio or RadioProfile()
        self.burst_loss = burst_loss or BurstLossConfig()
        self.radio.validate()
        self.burst_loss.validate()
        if keyed_outcomes is not None and keyed_outcomes.transport_seed != scenario.seed:
            raise ValueError("keyed outcome transport seed must match scenario seed")
        self._keyed_outcomes = keyed_outcomes
        self._links = set(scenario.directed_links)
        self._rng = np.random.default_rng(scenario.seed)
        self._queue: list[tuple[int, int, int, str, object]] = []
        self._order = 0
        self._states: dict[str, _PacketState] = {}
        self._used_outcome_keys: set[KeyedPacketIdentity] = set()
        self._ready_outcomes: list[RxEvent] = []
        self._radio_available_us = [scenario.start_time_us] * scenario.node_count
        self._disconnected: set[int] = set()
        self._loss_bad: dict[tuple[int, int], bool] = {}
        self.now_us = scenario.start_time_us
        self.processed_event_count = 0
        self.scenario_hash = self._scenario_hash()
        self._trace = CanonicalTraceEmitter(
            run_id=scenario.run_id,
            seed=scenario.seed,
            backend="detailed_event",
            backend_version=self.BACKEND_VERSION,
            sink=trace_sink,
            context={"scenario_hash": self.scenario_hash},
        )
        self._trace.emit("reset", self.now_us, node_count=scenario.node_count)

    def _scenario_hash(self) -> str:
        scenario_document = asdict(self.scenario)
        scenario_document.pop("run_id")
        if not scenario_document["directed_link_distances_m"]:
            scenario_document.pop("directed_link_distances_m")
        if scenario_document["coordinate_sha256"] is None:
            scenario_document.pop("coordinate_sha256")
        document = {
            "scenario": scenario_document,
            "radio": asdict(self.radio),
            "burst_loss": asdict(self.burst_loss),
        }
        if self._keyed_outcomes is not None:
            document["keyed_outcomes"] = self._keyed_outcomes.descriptor
        encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

    @property
    def pending_packet_count(self) -> int:
        return sum(not state.finalized for state in self._states.values())

    def snapshot(self) -> dict[str, object]:
        return {
            "now_us": self.now_us,
            "queued_events": len(self._queue),
            "pending_packet_ids": sorted(
                packet_id for packet_id, state in self._states.items() if not state.finalized
            ),
            "disconnected_nodes": sorted(self._disconnected),
            "radio_available_us": self._radio_available_us.copy(),
            "scenario_hash": self.scenario_hash,
        }

    def _push(self, time_us: int, priority: int, kind: str, payload: object) -> None:
        if time_us < self.now_us:
            raise ValueError("cannot schedule an event in the past")
        heapq.heappush(self._queue, (int(time_us), priority, self._order, kind, payload))
        self._order += 1

    def submit(
        self,
        requests: TxRequest | Iterable[TxRequest],
        *,
        outcome_keys: Mapping[str, KeyedPacketIdentity] | None = None,
    ) -> None:
        items = [requests] if isinstance(requests, TxRequest) else list(requests)
        packet_ids = [request.packet_id for request in items]
        if len(packet_ids) != len(set(packet_ids)):
            raise ValueError("one submit batch contains duplicate packet IDs")
        keys = dict(outcome_keys or {})
        if self._keyed_outcomes is None and keys:
            raise ValueError("outcome keys require a keyed outcome provider")
        if self._keyed_outcomes is not None and set(keys) != set(packet_ids):
            raise ValueError("keyed mode requires exactly one outcome key per packet")
        for request in items:
            self._validate_request(request)
            identity = keys.get(request.packet_id)
            if identity is not None:
                if not isinstance(identity, KeyedPacketIdentity):
                    raise TypeError("outcome keys must be KeyedPacketIdentity values")
                if (identity.link_src, identity.link_dst) != (request.src, request.dst):
                    raise ValueError("outcome key link endpoints disagree with request")
                if identity in self._used_outcome_keys:
                    raise ValueError("keyed packet identity was already submitted")
        if len(set(keys.values())) != len(keys):
            raise ValueError("one submit batch contains duplicate keyed packet identities")
        for request in items:
            identity = keys.get(request.packet_id)
            if identity is not None:
                self._used_outcome_keys.add(identity)
            state = _PacketState(request, identity)
            self._states[request.packet_id] = state
            self._trace.emit(
                "tx_enqueue",
                self.now_us,
                packet_id=request.packet_id,
                requested_time_us=request.time_us,
                src=request.src,
                dst=request.dst,
                payload_bytes=len(request.payload),
                payload_sha256=hashlib.sha256(request.payload).hexdigest(),
                ack=request.ack,
                deadline_us=request.deadline_us,
                channel=request.channel,
                tx_power_dbm=request.tx_power_dbm,
            )
            self._push(max(self.now_us, request.time_us), self._READY_PRIORITY, "attempt_ready", state)

    def _validate_request(self, request: TxRequest) -> None:
        if request.packet_id in self._states:
            raise ValueError(f"duplicate packet_id: {request.packet_id}")
        if not 0 <= request.src < self.scenario.node_count:
            raise ValueError("request source is outside the scenario")
        if not 0 <= request.dst < self.scenario.node_count:
            raise ValueError("request destination is outside the scenario")

    def disconnect(self, node: int, *, at_us: int | None = None) -> None:
        self._schedule_control("disconnect", node, at_us)

    def recover(self, node: int, *, at_us: int | None = None) -> None:
        self._schedule_control("recover", node, at_us)

    def _schedule_control(self, kind: str, node: int, at_us: int | None) -> None:
        node = int(node)
        when = self.now_us if at_us is None else int(at_us)
        if not 0 <= node < self.scenario.node_count:
            raise ValueError("fault node is outside the scenario")
        if when < self.now_us:
            raise ValueError("fault event cannot be scheduled in the past")
        self._trace.emit(f"{kind}_scheduled", self.now_us, node=node, scheduled_time_us=when)
        self._push(when, self._CONTROL_PRIORITY, kind, node)

    def advance(self, until_us: int) -> list[RxEvent]:
        until_us = int(until_us)
        if until_us < self.now_us:
            raise ValueError("until_us must not move backwards")
        while self._queue and self._queue[0][0] <= until_us:
            time_us, _, _, kind, payload = heapq.heappop(self._queue)
            self.now_us = time_us
            self.processed_event_count += 1
            self._dispatch(kind, payload)
        self.now_us = until_us
        outcomes, self._ready_outcomes = self._ready_outcomes, []
        return outcomes

    def run_until_idle(self, *, max_events: int = 100_000) -> list[RxEvent]:
        outcomes: list[RxEvent] = []
        start_count = self.processed_event_count
        while self._queue:
            outcomes.extend(self.advance(self._queue[0][0]))
            if self.processed_event_count - start_count > max_events:
                raise RuntimeError("event limit exceeded; check retry scheduling")
        return outcomes

    def _dispatch(self, kind: str, payload: object) -> None:
        if kind == "disconnect":
            node = int(payload)
            self._disconnected.add(node)
            self._trace.emit("disconnect", self.now_us, node=node)
        elif kind == "recover":
            node = int(payload)
            self._disconnected.discard(node)
            self._trace.emit("recover", self.now_us, node=node)
        elif kind == "attempt_ready":
            self._attempt_ready(payload)
        elif kind == "attempt_start":
            state, attempt, airtime_us, arrival_us = payload
            self._attempt_start(state, attempt, airtime_us, arrival_us)
        elif kind == "data_arrive":
            state, attempt = payload
            self._data_arrive(state, attempt)
        elif kind == "ack_start":
            state, attempt, airtime_us, arrival_us = payload
            self._ack_start(state, attempt, airtime_us, arrival_us)
        elif kind == "ack_arrive":
            state, attempt = payload
            self._ack_arrive(state, attempt)
        elif kind == "deadline":
            self._deadline(payload)
        else:
            raise RuntimeError(f"unknown event kind: {kind}")

    def _attempt_ready(self, state: _PacketState) -> None:
        if state.finalized:
            return
        request = state.request
        if (request.src, request.dst) not in self._links:
            self._finalize(state, "dropped", "no_link")
            return
        start_us = max(
            self.now_us,
            self._radio_available_us[request.src],
            self._radio_available_us[request.dst],
        )
        airtime_us = self.radio.data_airtime_us(len(request.payload))
        arrival_us = start_us + airtime_us + self.radio.propagation_delay_us
        if request.deadline_us is not None and arrival_us > request.deadline_us:
            self._trace_packet("deadline_blocked", state, projected_arrival_us=arrival_us)
            self._schedule_deadline(state)
            return
        if start_us > self.now_us:
            attempt = state.attempts + 1
            if state.last_wait_attempt != attempt:
                state.last_wait_attempt = attempt
                self._trace_packet(
                    "queue_wait",
                    state,
                    attempt=attempt,
                    resume_time_us=start_us,
                )
            self._push(start_us, self._READY_PRIORITY, "attempt_ready", state)
            return
        data_end_us = start_us + airtime_us
        hold_until_us = (
            arrival_us + self.radio.ack_turnaround_us if request.ack else data_end_us
        )
        self._radio_available_us[request.src] = max(
            hold_until_us, data_end_us + self.radio.interframe_gap_us
        )
        self._radio_available_us[request.dst] = hold_until_us
        attempt = state.attempts + 1
        self._push(
            start_us,
            self._READY_PRIORITY,
            "attempt_start",
            (state, attempt, airtime_us, arrival_us),
        )

    def _attempt_start(
        self, state: _PacketState, attempt: int, airtime_us: int, arrival_us: int
    ) -> None:
        if state.finalized:
            return
        request = state.request
        state.attempts = attempt
        if request.src in self._disconnected:
            self._trace_packet("data_drop", state, attempt=attempt, drop_reason="src_disconnected")
            self._retry_or_finalize(state, "src_disconnected")
            return
        state.cumulative_airtime_us += airtime_us
        self._trace_packet(
            "tx_start",
            state,
            attempt=attempt,
            airtime_us=airtime_us,
            arrival_us=arrival_us,
        )
        self._push(arrival_us, self._ARRIVAL_PRIORITY, "data_arrive", (state, attempt))

    def _data_arrive(self, state: _PacketState, attempt: int) -> None:
        if state.finalized:
            return
        request = state.request
        reason = None
        if request.src in self._disconnected or request.dst in self._disconnected:
            reason = "disconnected"
        elif self._frame_lost(
            state, request.src, request.dst, "data", retry_attempt=attempt
        ):
            reason = "burst_loss"
        if reason is not None:
            self._trace_packet("data_drop", state, attempt=attempt, drop_reason=reason)
            self._retry_or_finalize(state, reason)
            return
        duplicate = state.first_rx_us is not None
        if not duplicate:
            state.first_rx_us = self.now_us
        self._trace_packet("rx_duplicate" if duplicate else "data_received", state, attempt=attempt)
        if not request.ack:
            self._finalize(state, "delivered", None)
            return
        self._schedule_ack(state, attempt)

    def _schedule_ack(self, state: _PacketState, attempt: int) -> None:
        request = state.request
        ready_us = self.now_us + self.radio.ack_turnaround_us
        start_us = max(
            ready_us,
            self._radio_available_us[request.src],
            self._radio_available_us[request.dst],
        )
        airtime_us = self.radio.ack_airtime_us()
        arrival_us = start_us + airtime_us + self.radio.propagation_delay_us
        if request.deadline_us is not None and arrival_us > request.deadline_us:
            self._trace_packet("deadline_blocked", state, projected_arrival_us=arrival_us)
            self._schedule_deadline(state)
            return
        ack_end_us = start_us + airtime_us
        self._radio_available_us[request.dst] = ack_end_us + self.radio.interframe_gap_us
        self._radio_available_us[request.src] = arrival_us
        self._push(
            start_us,
            self._READY_PRIORITY,
            "ack_start",
            (state, attempt, airtime_us, arrival_us),
        )

    def _ack_start(
        self, state: _PacketState, attempt: int, airtime_us: int, arrival_us: int
    ) -> None:
        if state.finalized:
            return
        request = state.request
        if request.dst in self._disconnected:
            self._trace_packet("ack_drop", state, attempt=attempt, drop_reason="dst_disconnected")
            self._retry_or_finalize(state, "ack_disconnected")
            return
        state.cumulative_airtime_us += airtime_us
        self._trace_packet(
            "ack_start",
            state,
            attempt=attempt,
            airtime_us=airtime_us,
            arrival_us=arrival_us,
        )
        self._push(arrival_us, self._ARRIVAL_PRIORITY, "ack_arrive", (state, attempt))

    def _ack_arrive(self, state: _PacketState, attempt: int) -> None:
        if state.finalized:
            return
        request = state.request
        reason = None
        if (request.dst, request.src) not in self._links:
            reason = "no_reverse_link"
        elif request.src in self._disconnected or request.dst in self._disconnected:
            reason = "disconnected"
        elif self._frame_lost(
            state, request.dst, request.src, "ack", retry_attempt=attempt
        ):
            reason = "burst_loss"
        if reason is not None:
            self._trace_packet("ack_drop", state, attempt=attempt, drop_reason=reason)
            self._retry_or_finalize(state, f"ack_{reason}")
            return
        self._trace_packet("ack_received", state, attempt=attempt)
        self._finalize(state, "delivered", None)

    def _frame_lost(
        self,
        state: _PacketState,
        source: int,
        destination: int,
        frame_type: FrameType,
        *,
        retry_attempt: int,
    ) -> bool:
        keyed_fields: dict[str, object] = {}
        if self._keyed_outcomes is None:
            key = (source, destination)
            bad_before = self._loss_bad.get(key, self.burst_loss.initial_bad)
            drop_probability = (
                self.burst_loss.bad_drop_probability
                if bad_before
                else self.burst_loss.good_drop_probability
            )
            lost = bool(self._rng.random() < drop_probability)
            transition_probability = (
                self.burst_loss.bad_to_good_probability
                if bad_before
                else self.burst_loss.good_to_bad_probability
            )
            changed = bool(self._rng.random() < transition_probability)
            bad_after = not bad_before if changed else bad_before
            self._loss_bad[key] = bad_after
        else:
            identity = state.outcome_key
            if identity is None:
                raise RuntimeError("keyed backend packet has no outcome identity")
            expected_link = (
                (identity.link_src, identity.link_dst)
                if frame_type == "data"
                else (identity.link_dst, identity.link_src)
            )
            if (source, destination) != expected_link:
                raise RuntimeError("keyed frame link disagrees with packet identity")
            sample = self._keyed_outcomes.sample(
                identity,
                retry_attempt=retry_attempt,
                frame_type=frame_type,
                burst_loss=self.burst_loss,
            )
            bad_before = sample.bad_before
            bad_after = sample.bad_after
            drop_probability = sample.drop_probability
            lost = sample.lost
            keyed_fields = {
                "outcome_mode": "keyed",
                "outcome_schema": self._keyed_outcomes.SCHEMA,
                "logical_step": identity.logical_step,
                "logical_packet": identity.logical_packet,
                "packet_src": identity.packet_src,
                "packet_dst": identity.packet_dst,
                "path_hop": identity.path_hop,
            }
        self._trace_packet(
            "loss_sample",
            state,
            frame_type=frame_type,
            link_src=source,
            link_dst=destination,
            loss_state_before="bad" if bad_before else "good",
            loss_state_after="bad" if bad_after else "good",
            drop_probability=drop_probability,
            lost=lost,
            **keyed_fields,
        )
        return lost

    def _retry_or_finalize(self, state: _PacketState, reason: str) -> None:
        if state.attempts <= self.radio.max_retries:
            retry_at = self.now_us + self.radio.retry_backoff_us
            deadline = state.request.deadline_us
            if deadline is None or retry_at <= deadline:
                self._trace_packet(
                    "retry_scheduled",
                    state,
                    attempt=state.attempts,
                    retry_time_us=retry_at,
                    drop_reason=reason,
                )
                self._push(retry_at, self._READY_PRIORITY, "attempt_ready", state)
                return
            self._schedule_deadline(state)
            return
        status: PacketStatus = "delivered_unconfirmed" if state.first_rx_us is not None else "dropped"
        self._finalize(state, status, reason)

    def _schedule_deadline(self, state: _PacketState) -> None:
        deadline = state.request.deadline_us
        if deadline is None:
            raise RuntimeError("cannot schedule a missing deadline")
        if not state.deadline_scheduled:
            state.deadline_scheduled = True
            if deadline <= self.now_us:
                self._deadline(state)
            else:
                self._push(deadline, self._DEADLINE_PRIORITY, "deadline", state)

    def _deadline(self, state: _PacketState) -> None:
        if state.finalized:
            return
        status: PacketStatus = (
            "delivered_unconfirmed" if state.first_rx_us is not None else "deadline_expired"
        )
        self._finalize(state, status, "deadline")

    def _finalize(self, state: _PacketState, status: PacketStatus, reason: str | None) -> None:
        if state.finalized:
            return
        state.finalized = True
        request = state.request
        received_at = state.first_rx_us
        latency_end = received_at if received_at is not None else self.now_us
        outcome = RxEvent(
            packet_id=request.packet_id,
            src=request.src,
            dst=request.dst,
            status=status,
            time_us=self.now_us,
            received_at_us=received_at,
            latency_us=latency_end - request.time_us,
            payload=request.payload if received_at is not None else None,
            payload_bytes=len(request.payload),
            attempts=state.attempts,
            retries=max(state.attempts - 1, 0),
            airtime_us=state.cumulative_airtime_us,
            drop_reason=reason,
        )
        self._ready_outcomes.append(outcome)
        self._trace_packet(
            "packet_complete",
            state,
            status=status,
            received_at_us=received_at,
            latency_us=outcome.latency_us,
            attempts=outcome.attempts,
            retries=outcome.retries,
            airtime_us=outcome.airtime_us,
            drop_reason=reason,
        )

    def _trace_packet(self, event: str, state: _PacketState, **fields: object) -> None:
        request = state.request
        self._trace.emit(
            event,
            self.now_us,
            packet_id=request.packet_id,
            src=request.src,
            dst=request.dst,
            payload_bytes=len(request.payload),
            deadline_us=request.deadline_us,
            channel=request.channel,
            tx_power_dbm=request.tx_power_dbm,
            **fields,
        )


__all__ = [
    "BurstLossConfig",
    "DetailedEventNetworkBackend",
    "NetworkScenario",
    "PacketStatus",
    "RadioProfile",
    "RxEvent",
    "TxRequest",
]
