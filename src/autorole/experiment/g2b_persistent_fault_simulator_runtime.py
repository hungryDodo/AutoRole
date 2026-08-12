"""Authoritative causal episode runtime for the pure-software G2b primitive.

This is deliberately not a task metric, recovery metric, headroom claim, critic,
trainer, or hardware surface. It turns proposals into schedule-bound executed events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Final

from autorole.experiment.g2b_persistent_fault_contract import ACTIONS, ACTOR_INPUTS
from autorole.experiment.g2b_persistent_fault_simulator import EPISODE_STEPS, MAX_RETRIES, EpisodeSchedule
from autorole.experiment.g2b_persistent_fault_simulator_geometry import (
    NODE_IDS,
    PATH_BY_ID,
    fixed_neighbors,
    path_edges,
)
from autorole.experiment.g2b_persistent_fault_simulator_ledger import (
    AttemptEvent,
    DecisionEvent,
    FrameEvent,
    HopAction,
    LedgerSnapshot,
    NodeAction,
    ScheduleBinding,
    _RuntimeLedger,
)


ACTOR_OBSERVATION_FIELDS: Final = tuple(ACTOR_INPUTS)
MESSAGE_DIM: Final = 2
ROLE_STATE_DIM: Final = 5
MESSAGE_TTL_STEPS: Final = 8
NO_MESSAGE_AGE: Final = EPISODE_STEPS + 1
QUERY_HEADER_BYTES: Final = 9
QUERY_PAYLOAD_BYTES: Final = 1
RESPONSE_HEADER_BYTES: Final = 9
RESPONSE_PAYLOAD_BYTES: Final = 8
LISTEN_TIME_US_PER_ATTEMPT: Final = 100
CRITIC_VIEW_SUPPORTED: Final = False
TASK_RECOVERY_METRICS_SUPPORTED: Final = False
_RUNTIME_AUTHORITY = object()
def _exact_int(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value
def _finite_tuple(value: object, name: str, length: int) -> tuple[float, ...]:
    if not isinstance(value, tuple) or len(value) != length:
        raise ValueError(f"{name} must be a tuple of length {length}")
    output: list[float] = []
    for item in value:
        if type(item) not in (int, float) or isinstance(item, bool):
            raise ValueError(f"{name} values must be finite numbers")
        output.append(float(item))
    if not all(math.isfinite(item) for item in output):
        raise ValueError(f"{name} values must be finite numbers")
    return tuple(output)
@dataclass(frozen=True)
class ActorHistory:
    """Exact prior-only state produced by one bound runtime, never by an actor."""

    binding: ScheduleBinding
    node_id: int
    step: int
    local_recurrent_state: tuple[float, ...]
    prior_received_messages: tuple[tuple[float, ...], ...]
    prior_message_age: tuple[int, ...]
    prior_local_tx_outcome: tuple[bool, ...]
    delayed_ack_t_minus_1_or_older: tuple[bool, ...]
    own_previous_executed_action: tuple[str, ...]
    fixed_neighbor_ids: tuple[int, ...]
    _runtime_authority: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._runtime_authority is not _RUNTIME_AUTHORITY:
            raise ValueError("actor history must be runtime-generated")
        if (
            not isinstance(self.binding, ScheduleBinding)
            or type(self.node_id) is not int or self.node_id not in NODE_IDS
        ):
            raise ValueError("history must bind a registered node and schedule")
        _exact_int(self.step, "history step")
        if self.step >= EPISODE_STEPS:
            raise ValueError("history step is outside the episode")
        recurrent = _finite_tuple(self.local_recurrent_state, "local_recurrent_state", ROLE_STATE_DIM)
        neighbors = fixed_neighbors(self.node_id)
        if self.fixed_neighbor_ids != neighbors:
            raise ValueError("history neighbor table does not match its bound recipient")
        if not isinstance(self.prior_received_messages, tuple) or len(
            self.prior_received_messages
        ) != len(neighbors):
            raise ValueError("prior messages must align with the fixed neighbor table")
        messages = tuple(
            _finite_tuple(row, "prior_received_message", MESSAGE_DIM)
            for row in self.prior_received_messages
        )
        aligned = (
            self.prior_message_age,
            self.prior_local_tx_outcome,
            self.delayed_ack_t_minus_1_or_older,
        )
        if any(not isinstance(row, tuple) or len(row) != len(neighbors) for row in aligned):
            raise ValueError("message age, TX outcome, and ACK must align with neighbors")
        for age, message in zip(self.prior_message_age, messages):
            _exact_int(age, "prior_message_age", minimum=1)
            if age not in range(1, MESSAGE_TTL_STEPS + 1) and age != NO_MESSAGE_AGE:
                raise ValueError("prior_message_age violates the mailbox TTL")
            if age == NO_MESSAGE_AGE and message != (0.0,) * MESSAGE_DIM:
                raise ValueError("expired/absent messages must be masked to zero")
        if any(type(value) is not bool for row in aligned[1:] for value in row):
            raise ValueError("prior TX outcomes and delayed ACKs must contain exact bools")
        previous = self.own_previous_executed_action
        if not isinstance(previous, tuple) or len(set(previous)) != len(previous) or any(
            type(item) is not str or item not in ACTIONS for item in previous
        ):
            raise ValueError("previous actions must be unique frozen action names")
        object.__setattr__(self, "local_recurrent_state", recurrent)
        object.__setattr__(self, "prior_received_messages", messages)

    @classmethod
    def _from_runtime(cls, **values: object) -> "ActorHistory":
        return cls(**values, _runtime_authority=_RUNTIME_AUTHORITY)
@dataclass(frozen=True)
class ActorObservation:
    """The exact actor allowlist; no fault, future ACK, or global truth is present."""

    local_sensor_value: tuple[float, float]
    local_sensor_mask: bool
    local_recurrent_state: tuple[float, ...]
    prior_received_messages: tuple[tuple[float, ...], ...]
    prior_message_age: tuple[int, ...]
    prior_local_tx_outcome: tuple[bool, ...]
    delayed_ack_t_minus_1_or_older: tuple[bool, ...]
    local_clock_phase: tuple[float, float]
    own_previous_executed_action: tuple[str, ...]
    fixed_neighbor_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        sensor = _finite_tuple(self.local_sensor_value, "local_sensor_value", 2)
        clock = _finite_tuple(self.local_clock_phase, "local_clock_phase", 2)
        recurrent = _finite_tuple(self.local_recurrent_state, "local_recurrent_state", ROLE_STATE_DIM)
        if type(self.local_sensor_mask) is not bool:
            raise ValueError("local_sensor_mask must be bool")
        if not self.local_sensor_mask and sensor != (0.0, 0.0):
            raise ValueError("masked sensor payload must be zero")
        if not isinstance(self.fixed_neighbor_ids, tuple) or any(
            type(node) is not int for node in self.fixed_neighbor_ids
        ):
            raise ValueError("fixed_neighbor_ids must be an exact tuple")
        if self.fixed_neighbor_ids not in tuple(fixed_neighbors(node) for node in NODE_IDS):
            raise ValueError("neighbor IDs must come from the immutable graph")
        count = len(self.fixed_neighbor_ids)
        aligned = (self.prior_message_age, self.prior_local_tx_outcome, self.delayed_ack_t_minus_1_or_older)
        if (
            not isinstance(self.prior_received_messages, tuple)
            or any(not isinstance(row, tuple) for row in aligned)
            or any(len(row) != MESSAGE_DIM for row in self.prior_received_messages)
            or any(len(row) != count for row in (
                self.prior_received_messages,
                *aligned,
            ))
        ):
            raise ValueError("actor message state must align with fixed neighbors")
        for row in self.prior_received_messages:
            _finite_tuple(row, "prior_received_message", MESSAGE_DIM)
        for age, message in zip(self.prior_message_age, self.prior_received_messages):
            _exact_int(age, "prior_message_age", minimum=1)
            if age not in range(1, MESSAGE_TTL_STEPS + 1) and age != NO_MESSAGE_AGE:
                raise ValueError("prior_message_age violates the mailbox TTL")
            if age == NO_MESSAGE_AGE and message != (0.0, 0.0):
                raise ValueError("absent actor messages must be masked to zero")
        if any(
            type(value) is not bool
            for row in (self.prior_local_tx_outcome, self.delayed_ack_t_minus_1_or_older)
            for value in row
        ):
            raise ValueError("actor TX/ACK state must contain exact bools")
        if (
            not isinstance(self.own_previous_executed_action, tuple)
            or len(set(self.own_previous_executed_action)) != len(self.own_previous_executed_action)
            or any(type(item) is not str or item not in ACTIONS for item in self.own_previous_executed_action)
        ):
            raise ValueError("actor previous actions use unknown names")
        object.__setattr__(self, "local_sensor_value", sensor)
        object.__setattr__(self, "local_recurrent_state", recurrent)
        object.__setattr__(self, "local_clock_phase", clock)

    def as_dict(self) -> dict[str, object]:
        output: dict[str, object] = {
            "local_sensor_value": list(self.local_sensor_value),
            "local_sensor_mask": self.local_sensor_mask,
            "local_recurrent_state": list(self.local_recurrent_state),
            "prior_received_messages": [list(row) for row in self.prior_received_messages],
            "prior_message_age": list(self.prior_message_age),
            "prior_local_tx_outcome": list(self.prior_local_tx_outcome),
            "delayed_ack_t_minus_1_or_older": list(self.delayed_ack_t_minus_1_or_older),
            "local_clock_phase": list(self.local_clock_phase),
            "own_previous_executed_action": list(self.own_previous_executed_action),
            "fixed_neighbor_ids": list(self.fixed_neighbor_ids),
        }
        if tuple(output) != ACTOR_OBSERVATION_FIELDS:
            raise RuntimeError("actor observation field order drifted from the contract")
        return output
def actor_observation(
    schedule: EpisodeSchedule, *, step: int, node_id: int, history: ActorHistory
) -> ActorObservation:
    """Build one view only from matching runtime-owned prior history."""

    if not isinstance(schedule, EpisodeSchedule) or not isinstance(history, ActorHistory):
        raise ValueError("observation requires a schedule and ActorHistory")
    time = _exact_int(step, "step")
    node = _exact_int(node_id, "node_id")
    if time >= EPISODE_STEPS or node not in NODE_IDS:
        raise ValueError("observation index is outside the episode or graph")
    if history.binding != ScheduleBinding.from_schedule(schedule):
        raise ValueError("history belongs to a different schedule")
    if (history.step, history.node_id) != (time, node):
        raise ValueError("history belongs to a different time or recipient")
    sensor, mask = schedule.sensor_at(time, node)
    angle = 2.0 * math.pi * time / EPISODE_STEPS
    return ActorObservation(
        local_sensor_value=sensor,
        local_sensor_mask=mask,
        local_recurrent_state=history.local_recurrent_state,
        prior_received_messages=history.prior_received_messages,
        prior_message_age=history.prior_message_age,
        prior_local_tx_outcome=history.prior_local_tx_outcome,
        delayed_ack_t_minus_1_or_older=history.delayed_ack_t_minus_1_or_older,
        local_clock_phase=(math.sin(angle), math.cos(angle)),
        own_previous_executed_action=history.own_previous_executed_action,
        fixed_neighbor_ids=fixed_neighbors(node),
    )
def _execute_frame(
    schedule: EpisodeSchedule,
    binding: ScheduleBinding,
    *,
    flow_kind: str,
    path_id: str,
    step: int,
    header_bytes: int,
    payload_bytes: int,
) -> FrameEvent:
    """Materialize a runtime-authorized frame with one end-to-end retry budget."""

    reverse = flow_kind == "query"
    edges = path_edges(path_id, reverse=reverse)
    if flow_kind not in ("query", "response") or not edges:
        raise ValueError("runtime radio flow must be query/response on h1-h3")
    attempts: list[AttemptEvent] = []
    chain: list[HopAction] = []
    retries_left = MAX_RETRIES
    for traversal, directed_edge in enumerate(edges):
        path_hop = len(edges) - 1 - traversal if reverse else traversal
        head = ("query" if flow_kind == "query" else "respond") if traversal == 0 else "relay"
        chain.append(HopAction(directed_edge[0], head, path_hop, directed_edge))
        retry = 0
        delivered = False
        while True:
            canonical, draw = schedule.link_draw(path_id, step, path_hop, retry)
            probability = schedule.delivery_probability(step, canonical)
            delivered = draw < probability
            attempts.append(AttemptEvent._from_environment(
                binding=binding,
                step=step,
                path_id=path_id,
                traversal_hop_index=traversal,
                path_hop_index=path_hop,
                retry_index=retry,
                edge=directed_edge,
                link_draw=draw,
                delivery_probability=probability,
                delivered=delivered,
                listen_time_us=LISTEN_TIME_US_PER_ATTEMPT,
            ))
            if delivered or retries_left == 0:
                break
            retries_left -= 1
            retry += 1
        if not delivered:
            break
    row = PATH_BY_ID[path_id]
    return FrameEvent._from_environment(
        binding=binding,
        step=step,
        flow_kind=flow_kind,
        path_id=path_id,
        reverse=reverse,
        source_node=4 if reverse else int(row["source"]),
        destination_node=int(row["source"]) if reverse else 4,
        header_bytes=header_bytes,
        payload_bytes=payload_bytes,
        attempts=tuple(attempts),
        executed_chain=tuple(chain),
    )


def _chain_authorized(actions: tuple[NodeAction, ...], path_id: str, flow: str) -> bool:
    edges = path_edges(path_id, reverse=flow == "query")
    for traversal, edge in enumerate(edges):
        action = actions[edge[0]]
        if traversal == 0:
            if getattr(action, flow) != path_id:
                return False
        elif path_id not in action.relay:
            return False
    return True


def _authoritative_projection(
    schedule: EpisodeSchedule,
    binding: ScheduleBinding,
    actions: tuple[NodeAction, ...],
    step: int,
) -> tuple[tuple[FrameEvent, ...], tuple[NodeAction, ...]]:
    frames: list[FrameEvent] = []
    query_path = actions[4].query
    if query_path is not None and PATH_BY_ID[query_path]["hops"] > 0 and _chain_authorized(
        actions, query_path, "query"
    ):
        query = _execute_frame(
            schedule, binding, flow_kind="query", path_id=query_path, step=step,
            header_bytes=QUERY_HEADER_BYTES, payload_bytes=QUERY_PAYLOAD_BYTES,
        )
        frames.append(query)
        source = int(PATH_BY_ID[query_path]["source"])
        if (
            query.end_to_end_delivered
            and actions[source].sense
            and schedule.sensor_at(step, source)[1]
            and _chain_authorized(actions, query_path, "respond")
        ):
            frames.append(_execute_frame(
                schedule, binding, flow_kind="response", path_id=query_path, step=step,
                header_bytes=RESPONSE_HEADER_BYTES, payload_bytes=RESPONSE_PAYLOAD_BYTES,
            ))
    expected_query: dict[int, str] = {}
    expected_respond: dict[int, str] = {}
    expected_relay: dict[int, set[str]] = {node: set() for node in NODE_IDS}
    for frame in frames:
        for hop in frame.executed_chain:
            if hop.action_head == "query":
                expected_query[hop.node_id] = frame.path_id
            elif hop.action_head == "respond":
                expected_respond[hop.node_id] = frame.path_id
            else:
                expected_relay[hop.node_id].add(frame.path_id)
    delivered_response = any(
        frame.flow_kind == "response" and frame.end_to_end_delivered for frame in frames
    )
    local_fuse = actions[4].sense and schedule.sensor_at(step, 4)[1]
    executed = tuple(
        NodeAction(
            action.sense,
            expected_query.get(node),
            expected_respond.get(node),
            tuple(sorted(expected_relay[node])),
            bool(node == 4 and action.fuse and (local_fuse or delivered_response)),
            action.role,
        )
        for node, action in enumerate(actions)
    )
    return tuple(frames), executed
@dataclass(frozen=True)
class _MailboxMessage:
    payload: tuple[float, float]
    delivered_step: int
@dataclass(frozen=True)
class RuntimeStep:
    decision: DecisionEvent
    fused_payload: tuple[float, float] | None
    next_observations: tuple[ActorObservation, ...] | None
    critic_view_supported: bool = False
    task_recovery_metrics_computed: bool = False
    headroom_assessed: bool = False


class G2BEpisodeRuntime:
    """Own mailbox, delayed ACK, roles, clock, action projection, and ledger state."""

    def __init__(self, schedule: EpisodeSchedule) -> None:
        self._initialize(schedule)

    def _initialize(self, schedule: EpisodeSchedule) -> None:
        if not isinstance(schedule, EpisodeSchedule):
            raise ValueError("runtime requires an EpisodeSchedule")
        self._schedule = schedule
        self._binding = ScheduleBinding.from_schedule(schedule)
        self._current_step = 0
        self._roles = [(0.0,) * ROLE_STATE_DIM for _ in NODE_IDS]
        self._mailbox: list[dict[int, _MailboxMessage]] = [dict() for _ in NODE_IDS]
        self._prior_tx: list[dict[int, bool]] = [dict() for _ in NODE_IDS]
        self._prior_ack: list[dict[int, bool]] = [dict() for _ in NODE_IDS]
        self._previous_actions: list[tuple[str, ...]] = [() for _ in NODE_IDS]
        self._ledger = _RuntimeLedger(
            schedule, owner=self, projector=_authoritative_projection
        )

    @property
    def current_step(self) -> int:
        return self._current_step

    @property
    def binding(self) -> ScheduleBinding:
        return self._binding

    def _history(self, node: int) -> ActorHistory:
        messages: list[tuple[float, float]] = []
        ages: list[int] = []
        for neighbor in fixed_neighbors(node):
            message = self._mailbox[node].get(neighbor)
            age = NO_MESSAGE_AGE if message is None else self._current_step - message.delivered_step
            if age not in range(1, MESSAGE_TTL_STEPS + 1):
                messages.append((0.0, 0.0))
                ages.append(NO_MESSAGE_AGE)
            else:
                messages.append(message.payload)
                ages.append(age)
        neighbors = fixed_neighbors(node)
        return ActorHistory._from_runtime(
            binding=self._binding,
            node_id=node,
            step=self._current_step,
            local_recurrent_state=self._roles[node],
            prior_received_messages=tuple(messages),
            prior_message_age=tuple(ages),
            prior_local_tx_outcome=tuple(self._prior_tx[node].get(other, False) for other in neighbors),
            delayed_ack_t_minus_1_or_older=tuple(self._prior_ack[node].get(other, False) for other in neighbors),
            own_previous_executed_action=self._previous_actions[node],
            fixed_neighbor_ids=neighbors,
        )

    def observe(self) -> tuple[ActorObservation, ...]:
        if self._current_step >= EPISODE_STEPS:
            raise ValueError("episode is complete")
        return tuple(
            actor_observation(
                self._schedule,
                step=self._current_step,
                node_id=node,
                history=self._history(node),
            )
            for node in NODE_IDS
        )

    @staticmethod
    def _record_frame_state(
        frame: FrameEvent,
        payload: tuple[float, float],
        mailbox: list[dict[int, _MailboxMessage]],
        tx: list[dict[int, bool]],
        ack: list[dict[int, bool]],
    ) -> None:
        for traversal, hop in enumerate(frame.executed_chain):
            delivered = any(
                attempt.traversal_hop_index == traversal and attempt.delivered
                for attempt in frame.attempts
            )
            source, destination = hop.edge
            tx[source][destination] = delivered
            ack[source][destination] = delivered
            if delivered:
                mailbox[destination][source] = _MailboxMessage(payload, frame.step)

    def step(
        self,
        actions: tuple[NodeAction, ...],
        *,
        started_us: int,
        completed_us: int,
        compute_cycles_by_node: tuple[int, ...],
    ) -> RuntimeStep:
        if self._current_step >= EPISODE_STEPS:
            raise ValueError("episode is complete")
        if not isinstance(actions, tuple) or len(actions) != len(NODE_IDS) or any(
            not isinstance(action, NodeAction) for action in actions
        ):
            raise ValueError("runtime requires one NodeAction per registered node")
        started = _exact_int(started_us, "started_us")
        completed = _exact_int(completed_us, "completed_us")
        if completed < started:
            raise ValueError("completed_us must not precede started_us")
        if not isinstance(compute_cycles_by_node, tuple) or len(compute_cycles_by_node) != 5:
            raise ValueError("compute_cycles_by_node must contain five values")
        for value in compute_cycles_by_node:
            _exact_int(value, "compute cycle")

        step = self._current_step
        decision = self._ledger._issue_decision(
            step=step,
            started_us=started,
            completed_us=completed,
            compute_cycles_by_node=compute_cycles_by_node,
            proposed_actions=actions,
        )
        frames, executed = decision.frames, decision.executed_actions
        delivered_response = next(
            (frame for frame in frames if frame.flow_kind == "response" and frame.end_to_end_delivered),
            None,
        )
        response_payload = None
        if delivered_response is not None:
            source = int(PATH_BY_ID[delivered_response.path_id]["source"])
            response_payload = self._schedule.sensor_at(step, source)[0]

        next_mailbox = [dict(row) for row in self._mailbox]
        next_tx: list[dict[int, bool]] = [dict() for _ in NODE_IDS]
        next_ack: list[dict[int, bool]] = [dict() for _ in NODE_IDS]
        for frame in frames:
            payload = (1.0, 0.0) if frame.flow_kind == "query" else response_payload
            if payload is None:
                raise RuntimeError("response frame lost its sensor payload")
            self._record_frame_state(frame, payload, next_mailbox, next_tx, next_ack)

        self._roles = [action.role for action in executed]
        self._mailbox = next_mailbox
        self._prior_tx = next_tx
        self._prior_ack = next_ack
        self._previous_actions = [action.executed_heads() for action in executed]
        self._current_step += 1
        fused = None
        if executed[4].fuse:
            fused = response_payload if delivered_response is not None else self._schedule.sensor_at(step, 4)[0]
        return RuntimeStep(
            decision,
            fused,
            None if self._current_step == EPISODE_STEPS else self.observe(),
        )

    def ledger_snapshot(self) -> LedgerSnapshot:
        return self._ledger._snapshot()

    def reset(self, next_schedule: EpisodeSchedule) -> None:
        """Reset state only after the previous episode reaches its exact boundary."""

        if self._current_step != EPISODE_STEPS:
            raise ValueError("runtime state may reset only at an episode boundary")
        if not isinstance(next_schedule, EpisodeSchedule):
            raise ValueError("next episode requires an EpisodeSchedule")
        if (next_schedule.phase, next_schedule.seed, next_schedule.episode_id) == (
            self._schedule.phase,
            self._schedule.seed,
            self._schedule.episode_id,
        ):
            raise ValueError("reset requires a distinct episode identity")
        self._initialize(next_schedule)


def require_matched_schedules(*schedules: EpisodeSchedule) -> tuple[str, ...]:
    """Require identical scene, fault, link, policy, graph, and route schedules."""

    if not schedules or any(not isinstance(item, EpisodeSchedule) for item in schedules):
        raise ValueError("at least one EpisodeSchedule is required")
    first = schedules[0]
    if any(
        item.matched_schedule_identity != first.matched_schedule_identity
        or (item.phase, item.seed, item.episode_id) != (first.phase, first.seed, first.episode_id)
        for item in schedules[1:]
    ):
        raise ValueError("method arms must use matched schedules")
    return first.matched_schedule_identity


def require_recovery_pair(faulted: EpisodeSchedule, no_fault: EpisodeSchedule) -> tuple[object, ...]:
    """Require common random schedules with only the realized fault replaced."""

    if not isinstance(faulted, EpisodeSchedule) or not isinstance(no_fault, EpisodeSchedule):
        raise ValueError("recovery pairing requires two EpisodeSchedule values")
    if faulted.fault.fault_class == "no_fault" or no_fault.fault.fault_class != "no_fault":
        raise ValueError("recovery pair must be ordered as faulted then no-fault")
    identity = faulted.common_counterfactual_identity
    if no_fault.common_counterfactual_identity != identity:
        raise ValueError("recovery pair must share scene/noise/mask/link/policy schedules")
    if faulted.fault_schedule_sha256 == no_fault.fault_schedule_sha256:
        raise ValueError("recovery pair must differ in realized fault")
    return identity


__all__ = [
    "ACTOR_OBSERVATION_FIELDS",
    "CRITIC_VIEW_SUPPORTED",
    "MESSAGE_DIM",
    "MESSAGE_TTL_STEPS",
    "NO_MESSAGE_AGE",
    "TASK_RECOVERY_METRICS_SUPPORTED",
    "ActorHistory",
    "ActorObservation",
    "G2BEpisodeRuntime",
    "NodeAction",
    "RuntimeStep",
    "actor_observation",
    "require_matched_schedules",
    "require_recovery_pair",
]
