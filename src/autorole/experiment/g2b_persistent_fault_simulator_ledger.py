"""Schedule-bound realized events and raw-cost ledger for the G2b primitive."""
from __future__ import annotations
from dataclasses import dataclass, field
from hashlib import sha256
import hmac
import json
import math
import secrets
from typing import Any, Final
from autorole.experiment.g2b_persistent_fault_contract import COST_COMPONENTS
from autorole.experiment.g2b_persistent_fault_simulator import EPISODE_STEPS, MAX_RETRIES
from autorole.experiment.g2b_persistent_fault_simulator_geometry import NODE_IDS, PATH_BY_ID, path_edges

ROLE_DIM: Final = 5
COMMUNICATION_HEADS: Final = ("query", "respond", "relay")
_ENVIRONMENT_AUTHORITY = object()
@dataclass(frozen=True, eq=False)
class _RuntimeCapability:
    binding: "ScheduleBinding"
    owner: object = field(repr=False)
    secret: bytes = field(repr=False)

def _exact_int(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value

def _finite(value: object, name: str) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result

def _sha(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be lowercase SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be lowercase SHA-256") from error
    if value != value.lower():
        raise ValueError(f"{name} must be lowercase SHA-256")
    return value

@dataclass(frozen=True)
class ScheduleBinding:
    phase: str
    seed: int
    episode_id: int
    scene_schedule_sha256: str
    fault_schedule_sha256: str
    link_schedule_sha256: str
    policy_schedule_sha256: str
    environment_schedule_sha256: str
    graph_sha256: str
    route_table_sha256: str
    def __post_init__(self) -> None:
        if self.phase not in ("preflight", "formal"):
            raise ValueError("binding phase is invalid")
        _exact_int(self.seed, "binding seed")
        _exact_int(self.episode_id, "binding episode_id")
        for name in (
            "scene_schedule_sha256", "fault_schedule_sha256", "link_schedule_sha256",
            "policy_schedule_sha256", "environment_schedule_sha256", "graph_sha256",
            "route_table_sha256",
        ):
            _sha(getattr(self, name), name)

    @classmethod
    def from_schedule(cls, schedule: Any) -> "ScheduleBinding":
        from autorole.experiment.g2b_persistent_fault_simulator import EpisodeSchedule
        if not isinstance(schedule, EpisodeSchedule):
            raise ValueError("binding requires an EpisodeSchedule")
        return cls(**{name: getattr(schedule, name) for name in cls.__dataclass_fields__})

    def as_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

@dataclass(frozen=True)
class NodeAction:
    """Six-head proposal/execution; communication fields name frozen paths."""
    sense: bool
    query: str | None
    respond: str | None
    relay: tuple[str, ...]
    fuse: bool
    role: tuple[float, float, float, float, float]

    def __post_init__(self) -> None:
        if type(self.sense) is not bool or type(self.fuse) is not bool:
            raise ValueError("sense and fuse must be bool")
        for name in ("query", "respond"):
            path_id = getattr(self, name)
            if path_id is not None and (type(path_id) is not str or path_id not in PATH_BY_ID):
                raise ValueError(f"{name} must name a frozen path or be null")
        if not isinstance(self.relay, tuple) or any(
            type(path_id) is not str or path_id not in PATH_BY_ID for path_id in self.relay
        ) or len(set(self.relay)) != len(self.relay):
            raise ValueError("relay must be a unique tuple of frozen paths")
        if not isinstance(self.role, tuple) or len(self.role) != ROLE_DIM:
            raise ValueError("role must be a five-value tuple")
        role = tuple(_finite(value, "role") for value in self.role)
        if any(not -1.0 <= value <= 1.0 for value in role):
            raise ValueError("role values must be in [-1, 1]")
        object.__setattr__(self, "role", role)

    @classmethod
    def idle(cls, role: tuple[float, float, float, float, float] | None = None) -> "NodeAction":
        return cls(False, None, None, (), False, role or (0.0,) * ROLE_DIM)

    def executed_heads(self) -> tuple[str, ...]:
        heads = (["sense"] if self.sense else [])
        heads += (["query"] if self.query is not None else [])
        heads += (["respond"] if self.respond is not None else [])
        heads += (["relay"] if self.relay else [])
        heads += (["fuse"] if self.fuse else [])
        return tuple(heads + ["role"])

    def as_dict(self) -> dict[str, object]:
        return {
            "sense": self.sense, "query": self.query, "respond": self.respond,
            "relay": list(self.relay), "fuse": self.fuse, "role": list(self.role),
        }

@dataclass(frozen=True)
class HopAction:
    node_id: int
    action_head: str
    path_hop_index: int
    edge: tuple[int, int]
    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id not in NODE_IDS:
            raise ValueError("hop actor is not a registered node")
        if self.action_head not in COMMUNICATION_HEADS:
            raise ValueError("hop action head is invalid")
        _exact_int(self.path_hop_index, "path_hop_index")
        if not isinstance(self.edge, tuple) or len(self.edge) != 2 or any(
            type(node) is not int for node in self.edge
        ):
            raise ValueError("hop edge must be an exact directed pair")
        if self.node_id != self.edge[0]:
            raise ValueError("hop action owner must be the transmitting node")

@dataclass(frozen=True)
class AttemptEvent:
    binding: ScheduleBinding
    step: int
    path_id: str
    traversal_hop_index: int
    path_hop_index: int
    retry_index: int
    edge: tuple[int, int]
    link_draw: float
    delivery_probability: float
    delivered: bool
    listen_time_us: int
    _environment_authority: object = field(repr=False, compare=False)
    def __post_init__(self) -> None:
        if self._environment_authority is not _ENVIRONMENT_AUTHORITY:
            raise ValueError("attempt evidence must be environment-generated")
        if not isinstance(self.binding, ScheduleBinding):
            raise ValueError("attempt requires schedule binding")
        for name in ("step", "traversal_hop_index", "path_hop_index", "retry_index", "listen_time_us"):
            _exact_int(getattr(self, name), name)
        if self.step >= EPISODE_STEPS or self.retry_index > MAX_RETRIES:
            raise ValueError("attempt index exceeds the frozen episode or retry cap")
        if self.path_id not in PATH_BY_ID or not isinstance(self.edge, tuple) or len(self.edge) != 2 or any(
            type(node) is not int for node in self.edge
        ):
            raise ValueError("attempt path or edge is invalid")
        draw = _finite(self.link_draw, "link_draw")
        probability = _finite(self.delivery_probability, "delivery_probability")
        if not 0.0 <= draw < 1.0 or not 0.0 <= probability <= 1.0:
            raise ValueError("link draw/probability is outside [0, 1]")
        if type(self.delivered) is not bool or self.delivered != (draw < probability):
            raise ValueError("delivered flag must equal the frozen link trial")

    @classmethod
    def _from_environment(cls, **values: object) -> "AttemptEvent":
        return cls(**values, _environment_authority=_ENVIRONMENT_AUTHORITY)

    def as_dict(self) -> dict[str, object]:
        return {
            "binding": self.binding.as_dict(), "step": self.step, "path_id": self.path_id,
            "traversal_hop_index": self.traversal_hop_index,
            "path_hop_index": self.path_hop_index, "retry_index": self.retry_index,
            "edge": list(self.edge), "link_draw": self.link_draw,
            "delivery_probability": self.delivery_probability, "delivered": self.delivered,
            "listen_time_us": self.listen_time_us,
        }

@dataclass(frozen=True)
class FrameEvent:
    binding: ScheduleBinding
    step: int
    flow_kind: str
    path_id: str
    reverse: bool
    source_node: int
    destination_node: int
    header_bytes: int
    payload_bytes: int
    attempts: tuple[AttemptEvent, ...]
    executed_chain: tuple[HopAction, ...]
    _environment_authority: object = field(repr=False, compare=False)
    def __post_init__(self) -> None:
        if self._environment_authority is not _ENVIRONMENT_AUTHORITY:
            raise ValueError("frame evidence must be environment-generated")
        if not isinstance(self.binding, ScheduleBinding) or self.flow_kind not in ("query", "response"):
            raise ValueError("frame binding or flow kind is invalid")
        _exact_int(self.step, "frame step")
        if type(self.reverse) is not bool or self.path_id not in PATH_BY_ID:
            raise ValueError("frame path/direction is invalid")
        _exact_int(self.source_node, "source_node")
        _exact_int(self.destination_node, "destination_node")
        row = PATH_BY_ID[self.path_id]
        expected_reverse = self.flow_kind == "query"
        expected_source = 4 if expected_reverse else int(row["source"])
        expected_destination = int(row["source"]) if expected_reverse else 4
        if self.reverse != expected_reverse or (self.source_node, self.destination_node) != (
            expected_source, expected_destination
        ) or self.planned_path_hops == 0:
            raise ValueError("frame endpoints do not match query/response path semantics")
        _exact_int(self.header_bytes, "header_bytes")
        _exact_int(self.payload_bytes, "payload_bytes")
        if self.frame_bytes <= 0 or not isinstance(self.attempts, tuple) or not self.attempts:
            raise ValueError("radio frame requires positive bytes and attempts")
        if not isinstance(self.executed_chain, tuple):
            raise ValueError("executed_chain must be an exact tuple")
        if any(not isinstance(item, AttemptEvent) for item in self.attempts) or any(
            not isinstance(item, HopAction) for item in self.executed_chain
        ):
            raise ValueError("frame attempts/action chain have invalid types")
        self._validate_sequence()

    @classmethod
    def _from_environment(cls, **values: object) -> "FrameEvent":
        return cls(**values, _environment_authority=_ENVIRONMENT_AUTHORITY)

    @property
    def planned_path_hops(self) -> int:
        return int(PATH_BY_ID[self.path_id]["hops"])

    @property
    def frame_bytes(self) -> int:
        return self.header_bytes + self.payload_bytes

    @property
    def realized_attempted_hops(self) -> int:
        return len({attempt.traversal_hop_index for attempt in self.attempts})

    @property
    def realized_successful_hops(self) -> int:
        return sum(attempt.delivered for attempt in self.attempts)

    @property
    def end_to_end_delivered(self) -> bool:
        return self.realized_successful_hops == self.planned_path_hops

    def _validate_sequence(self) -> None:
        edges = path_edges(self.path_id, reverse=self.reverse)
        cursor = 0
        chain: list[HopAction] = []
        total_retries = 0
        for traversal, edge in enumerate(edges):
            if cursor >= len(self.attempts):
                break
            path_hop = self.planned_path_hops - 1 - traversal if self.reverse else traversal
            first_head = "query" if self.flow_kind == "query" else "respond"
            chain.append(HopAction(edge[0], first_head if traversal == 0 else "relay", path_hop, edge))
            retry = 0
            delivered = False
            while cursor < len(self.attempts) and self.attempts[cursor].traversal_hop_index == traversal:
                attempt = self.attempts[cursor]
                if (
                    attempt.binding != self.binding or attempt.step != self.step
                    or attempt.path_id != self.path_id or attempt.path_hop_index != path_hop
                    or attempt.retry_index != retry or attempt.edge != edge or delivered
                ):
                    raise ValueError("attempt sequence/path/binding is invalid")
                delivered = attempt.delivered
                total_retries += int(retry > 0)
                retry += 1
                cursor += 1
            if not delivered:
                break
        if cursor != len(self.attempts) or tuple(chain) != self.executed_chain:
            raise ValueError("frame attempts lack their exact executed action chain")
        if total_retries > MAX_RETRIES:
            raise ValueError("end-to-end frame exceeds two total retries")
        if self.attempts[-1].delivered and not self.end_to_end_delivered:
            raise ValueError("successful intermediate hop requires the next realized hop")

    def as_dict(self) -> dict[str, object]:
        return {
            "binding": self.binding.as_dict(), "step": self.step, "flow_kind": self.flow_kind,
            "path_id": self.path_id, "reverse": self.reverse, "source_node": self.source_node,
            "destination_node": self.destination_node, "planned_path_hops": self.planned_path_hops,
            "realized_attempted_hops": self.realized_attempted_hops,
            "realized_successful_hops": self.realized_successful_hops,
            "header_bytes": self.header_bytes, "payload_bytes": self.payload_bytes,
            "attempts": [item.as_dict() for item in self.attempts],
            "executed_chain": [item.__dict__ | {"edge": list(item.edge)} for item in self.executed_chain],
            "end_to_end_delivered": self.end_to_end_delivered,
        }

@dataclass(frozen=True)
class DecisionEvent:
    binding: ScheduleBinding
    step: int
    started_us: int
    completed_us: int
    compute_cycles_by_node: tuple[int, ...]
    proposed_actions: tuple[NodeAction, ...]
    executed_actions: tuple[NodeAction, ...]
    previous_roles: tuple[tuple[float, ...], ...]
    frames: tuple[FrameEvent, ...]
    _runtime_capability: object = field(repr=False, compare=False)
    _integrity_seal: str = field(repr=False, compare=False)
    def __post_init__(self) -> None:
        if not isinstance(self._runtime_capability, _RuntimeCapability):
            raise ValueError("decision evidence must be runtime-owned")
        _sha(self._integrity_seal, "decision integrity seal")
        if not isinstance(self.binding, ScheduleBinding):
            raise ValueError("decision requires schedule binding")
        for name in ("step", "started_us", "completed_us"):
            _exact_int(getattr(self, name), name)
        if self.step >= EPISODE_STEPS or self.completed_us < self.started_us:
            raise ValueError("decision step/timing is invalid")
        if not isinstance(self.compute_cycles_by_node, tuple) or len(self.compute_cycles_by_node) != 5:
            raise ValueError("compute cycles must contain five nodes")
        for value in self.compute_cycles_by_node:
            _exact_int(value, "compute_cycles")
        for name in ("proposed_actions", "executed_actions"):
            actions = getattr(self, name)
            if not isinstance(actions, tuple) or len(actions) != 5 or any(
                not isinstance(action, NodeAction) for action in actions
            ):
                raise ValueError(f"{name} must contain five NodeAction values")
        if not isinstance(self.previous_roles, tuple) or len(self.previous_roles) != 5 or any(
            not isinstance(row, tuple) or len(row) != ROLE_DIM for row in self.previous_roles
        ):
            raise ValueError("previous roles must be five by five")
        roles = tuple(tuple(_finite(value, "previous role") for value in row) for row in self.previous_roles)
        object.__setattr__(self, "previous_roles", roles)
        if not isinstance(self.frames, tuple) or any(
            not isinstance(frame, FrameEvent) for frame in self.frames
        ):
            raise ValueError("frames must be a tuple of environment-generated FrameEvent values")
        if any(frame.binding != self.binding or frame.step != self.step for frame in self.frames):
            raise ValueError("frame and decision schedule bindings must match")
        if len(self.frames) > 2 or (
            self.frames and self.frames[0].flow_kind != "query"
        ) or (
            len(self.frames) == 2
            and (
                self.frames[1].flow_kind != "response"
                or self.frames[1].path_id != self.frames[0].path_id
                or not self.frames[0].end_to_end_delivered
            )
        ):
            raise ValueError("frames must be one causal query followed by its response")
        self._validate_action_evidence()

    def _validate_action_evidence(self) -> None:
        expected_query: dict[int, str] = {}
        expected_respond: dict[int, str] = {}
        expected_relay: dict[int, set[str]] = {node: set() for node in NODE_IDS}
        for frame in self.frames:
            for hop in frame.executed_chain:
                target = expected_relay
                if hop.action_head == "query":
                    if hop.node_id in expected_query:
                        raise ValueError("one query action cannot back multiple frames")
                    expected_query[hop.node_id] = frame.path_id
                elif hop.action_head == "respond":
                    if hop.node_id in expected_respond:
                        raise ValueError("one respond action cannot back multiple frames")
                    expected_respond[hop.node_id] = frame.path_id
                else:
                    target[hop.node_id].add(frame.path_id)
        for node, action in enumerate(self.executed_actions):
            proposal = self.proposed_actions[node]
            if (
                (action.sense and not proposal.sense)
                or (action.query is not None and action.query != proposal.query)
                or (action.respond is not None and action.respond != proposal.respond)
                or not set(action.relay).issubset(proposal.relay)
                or (action.fuse and not proposal.fuse)
                or action.role != proposal.role
            ):
                raise ValueError("executed action must be a projection of its proposal")
            if action.query != expected_query.get(node) or action.respond != expected_respond.get(node):
                raise ValueError("executed query/respond lacks its exact actual frame")
            if set(action.relay) != expected_relay[node]:
                raise ValueError("executed relay lacks its exact actual frame chain")
            if node != 4 and action.fuse:
                raise ValueError("only node 4 may execute fuse")

    @property
    def decision_latency_us(self) -> int:
        return self.completed_us - self.started_us

    @property
    def role_switch_l1(self) -> float:
        return float(sum(abs(after - before) for before, action in zip(self.previous_roles, self.executed_actions) for before, after in zip(before, action.role)))

    def as_dict(self) -> dict[str, object]:
        return {
            "binding": self.binding.as_dict(), "step": self.step,
            "started_us": self.started_us, "completed_us": self.completed_us,
            "decision_latency_us": self.decision_latency_us,
            "compute_cycles_by_node": list(self.compute_cycles_by_node),
            "previous_roles": [list(row) for row in self.previous_roles],
            "proposed_actions": [item.as_dict() for item in self.proposed_actions],
            "executed_actions": [item.as_dict() for item in self.executed_actions],
            "frames": [item.as_dict() for item in self.frames],
        }

@dataclass(frozen=True)
class RawCosts:
    tx_byte_hop: int = 0
    rx_byte_hop: int = 0
    listen_time_us: int = 0
    retry_attempt: int = 0
    decision_latency_us: int = 0
    compute_cycles: int = 0
    sense_operation: int = 0
    role_switch_l1: float = 0.0
    def __post_init__(self) -> None:
        for name in COST_COMPONENTS[:-1]:
            _exact_int(getattr(self, name), name)
        switch = _finite(self.role_switch_l1, "role_switch_l1")
        if switch < 0:
            raise ValueError("role_switch_l1 must be non-negative")
        object.__setattr__(self, "role_switch_l1", switch)

    def as_dict(self) -> dict[str, int | float]:
        return {name: getattr(self, name) for name in COST_COMPONENTS}

    def __add__(self, other: "RawCosts") -> "RawCosts":
        if not isinstance(other, RawCosts):
            return NotImplemented
        return RawCosts(**{name: getattr(self, name) + getattr(other, name) for name in COST_COMPONENTS})

def _frame_cost(frame: FrameEvent) -> RawCosts:
    return RawCosts(
        tx_byte_hop=len(frame.attempts) * frame.frame_bytes,
        rx_byte_hop=sum(item.delivered for item in frame.attempts) * frame.frame_bytes,
        listen_time_us=sum(item.listen_time_us for item in frame.attempts),
        retry_attempt=sum(item.retry_index > 0 for item in frame.attempts),
    )

def _local_cost(decision: DecisionEvent) -> RawCosts:
    return RawCosts(
        decision_latency_us=decision.decision_latency_us,
        compute_cycles=sum(decision.compute_cycles_by_node),
        sense_operation=sum(action.sense for action in decision.executed_actions),
        role_switch_l1=decision.role_switch_l1,
    )

def costs_for_decision(decision: DecisionEvent) -> RawCosts:
    result = _local_cost(decision)
    for frame in decision.frames:
        result = result + _frame_cost(frame)
    return result

@dataclass(frozen=True)
class LedgerSnapshot:
    binding: ScheduleBinding
    decisions: int
    raw: RawCosts
    by_realized_attempted_hops: tuple[RawCosts, RawCosts, RawCosts, RawCosts]
    by_realized_successful_hops: tuple[RawCosts, RawCosts, RawCosts, RawCosts]
    event_sha256: str
    _environment_authority: object = field(repr=False, compare=False)
    def __post_init__(self) -> None:
        if self._environment_authority is not _ENVIRONMENT_AUTHORITY:
            raise ValueError("ledger snapshot must be environment-generated")
        if not isinstance(self.binding, ScheduleBinding) or not isinstance(self.raw, RawCosts):
            raise ValueError("ledger snapshot binding or raw costs are invalid")
        _exact_int(self.decisions, "snapshot decisions")
        if any(not isinstance(rows, tuple) or len(rows) != 4 or any(not isinstance(row, RawCosts) for row in rows) for rows in (
            self.by_realized_attempted_hops, self.by_realized_successful_hops
        )) or _sha(self.event_sha256, "event_sha256") != self.event_sha256:
            raise ValueError("ledger snapshot strata or hash are invalid")

    def as_dict(self) -> dict[str, object]:
        strata = lambda rows: {f"h{i}": row.as_dict() for i, row in enumerate(rows)}
        return {
            "schema": "autorole.g2b-realized-cost-ledger.v2", "binding": self.binding.as_dict(),
            "decisions": self.decisions, "raw": self.raw.as_dict(),
            "by_realized_attempted_hops": strata(self.by_realized_attempted_hops),
            "by_realized_successful_hops": strata(self.by_realized_successful_hops),
            "event_sha256": self.event_sha256, "blind_hop_penalty": None,
            "provisional_energy_is_measured_energy": False,
        }

class _RuntimeLedger:
    """Runtime-private ledger; no external event-recording surface is exposed."""
    def __init__(self, schedule: Any, *, owner: object, projector: Any) -> None:
        self._schedule = schedule
        self._binding = ScheduleBinding.from_schedule(schedule)
        self._capability = _RuntimeCapability(self._binding, owner, secrets.token_bytes(32))
        self._projector = projector
        self._events: list[DecisionEvent] = []
        self._expected_roles = ((0.0,) * ROLE_DIM,) * len(NODE_IDS)

    def _validate_environment(self, decision: DecisionEvent) -> None:
        if decision.binding != self._binding:
            raise ValueError("ledger event schedule binding mismatch")
        for frame in decision.frames:
            for attempt in frame.attempts:
                edge, draw = self._schedule.link_draw(
                    frame.path_id, frame.step, attempt.path_hop_index, attempt.retry_index
                )
                probability = self._schedule.delivery_probability(frame.step, edge)
                if (
                    set(edge) != set(attempt.edge) or draw != attempt.link_draw
                    or probability != attempt.delivery_probability
                ):
                    raise ValueError("attempt is not evidence generated by the bound environment")

    def _seal(self, decision: DecisionEvent) -> str:
        encoded = json.dumps(
            decision.as_dict(), sort_keys=True, separators=(",", ":")
        ).encode()
        return hmac.new(self._capability.secret, encoded, sha256).hexdigest()

    def _record(self, decision: DecisionEvent) -> RawCosts:
        if not isinstance(decision, DecisionEvent):
            raise ValueError("ledger accepts only DecisionEvent")
        if decision._runtime_capability is not self._capability:
            raise ValueError("ledger accepts only events owned by its exact runtime")
        if not hmac.compare_digest(decision._integrity_seal, self._seal(decision)):
            raise ValueError("decision integrity seal mismatch")
        self._validate_environment(decision)
        if decision.step != len(self._events):
            raise ValueError("decision steps must be contiguous from episode step zero")
        if decision.previous_roles != self._expected_roles:
            raise ValueError("decision previous roles do not match runtime state")
        expected_frames, expected_actions = self._projector(
            self._schedule, self._binding, decision.proposed_actions, decision.step
        )
        if decision.frames != expected_frames or decision.executed_actions != expected_actions:
            raise ValueError("executed actions/frames differ from the authoritative projection")
        self._events.append(decision)
        self._expected_roles = tuple(action.role for action in decision.executed_actions)
        return costs_for_decision(decision)

    def _issue_decision(
        self,
        *,
        step: int,
        started_us: int,
        completed_us: int,
        compute_cycles_by_node: tuple[int, ...],
        proposed_actions: tuple[NodeAction, ...],
    ) -> DecisionEvent:
        frames, executed = self._projector(
            self._schedule, self._binding, proposed_actions, step
        )
        decision = DecisionEvent(
            self._binding, step, started_us, completed_us, compute_cycles_by_node,
            proposed_actions, executed, self._expected_roles, frames,
            self._capability, "0" * 64,
        )
        object.__setattr__(decision, "_integrity_seal", self._seal(decision))
        self._record(decision)
        return decision

    def _snapshot(self) -> LedgerSnapshot:
        raw = RawCosts()
        attempted = [RawCosts() for _ in range(4)]
        successful = [RawCosts() for _ in range(4)]
        documents = []
        for decision in self._events:
            local = _local_cost(decision)
            raw = raw + local
            attempted[0] = attempted[0] + local
            successful[0] = successful[0] + local
            for frame in decision.frames:
                cost = _frame_cost(frame)
                raw = raw + cost
                attempted[frame.realized_attempted_hops] = attempted[frame.realized_attempted_hops] + cost
                successful[frame.realized_successful_hops] = successful[frame.realized_successful_hops] + cost
            documents.append(decision.as_dict())
        encoded = json.dumps(documents, sort_keys=True, separators=(",", ":")).encode()
        return LedgerSnapshot(
            self._binding, len(self._events), raw, tuple(attempted), tuple(successful),
            sha256(encoded).hexdigest(), _ENVIRONMENT_AUTHORITY,
        )

__all__ = [
    "AttemptEvent", "DecisionEvent", "FrameEvent", "HopAction", "LedgerSnapshot",
    "NodeAction", "RawCosts", "ScheduleBinding", "costs_for_decision",
]
