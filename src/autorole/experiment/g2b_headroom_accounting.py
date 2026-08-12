"""Source-bound accounting adapter for the unauthorized G2b headroom runner.

The existing runtime has an authoritative, integrity-sealed event stream, but it does
not yet have an authoritative MCU cycle source.  This adapter therefore derives event
latency and logical executed work without accepting either value as a caller argument.
It deliberately refuses non-zero ``compute_cycles_by_node`` values and cannot create a
complete eight-component cost vector for an executable preflight.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
from types import MappingProxyType
from typing import Final

from autorole.experiment.g2b_persistent_fault_contract import COST_COMPONENTS
from autorole.experiment.g2b_persistent_fault_simulator import EPISODE_STEPS
from autorole.experiment.g2b_persistent_fault_simulator_ledger import (
    DecisionEvent,
    LedgerSnapshot,
    ScheduleBinding,
    costs_for_decision,
)
from autorole.experiment.g2b_persistent_fault_simulator_runtime import RuntimeStep


LOGICAL_OPERATION_NAMES: Final = (
    "sense",
    "query",
    "respond",
    "relay",
    "fuse",
    "role_coordinate_write",
    "frame_attempt_tx",
    "delivered_frame_hop_rx",
)
COMPUTE_CYCLES_STATUS: Final = "unresolved_no_authoritative_cycle_source"
LATENCY_STATUS: Final = "sealed_runtime_event_delta_requires_source_bound_runner_clock"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _freeze(values: Mapping[str, int | float | None]) -> Mapping[str, int | float | None]:
    return MappingProxyType(dict(values))


def _verify_decision_integrity(decision: DecisionEvent) -> None:
    """Recheck the runtime-private event seal before deriving any accounting value."""

    if not isinstance(decision, DecisionEvent):
        raise ValueError("accounting requires an authoritative DecisionEvent")
    capability = getattr(decision, "_runtime_capability", None)
    secret = getattr(capability, "secret", None)
    if not isinstance(secret, bytes):
        raise ValueError("decision lacks its runtime integrity capability")
    actual = hmac.new(secret, _canonical_bytes(decision.as_dict()), sha256).hexdigest()
    if not hmac.compare_digest(actual, decision._integrity_seal):
        raise ValueError("decision integrity seal mismatch")


def _logical_operations(decision: DecisionEvent) -> dict[str, int]:
    totals = {name: 0 for name in LOGICAL_OPERATION_NAMES}
    for previous, action in zip(decision.previous_roles, decision.executed_actions, strict=True):
        totals["sense"] += int(action.sense)
        totals["query"] += int(action.query is not None)
        totals["respond"] += int(action.respond is not None)
        totals["relay"] += len(action.relay)
        totals["fuse"] += int(action.fuse)
        totals["role_coordinate_write"] += sum(
            before != after for before, after in zip(previous, action.role, strict=True)
        )
    totals["frame_attempt_tx"] = sum(len(frame.attempts) for frame in decision.frames)
    totals["delivered_frame_hop_rx"] = sum(
        attempt.delivered for frame in decision.frames for attempt in frame.attempts
    )
    return totals


@dataclass(frozen=True)
class StepAccounting:
    binding: ScheduleBinding
    step: int
    decision_event_sha256: str
    executed_action_sha256: str
    decision_latency_us: int
    decision_latency_status: str
    compute_cycles: None
    compute_cycles_status: str
    logical_operations: Mapping[str, int]
    raw_costs: Mapping[str, int | float | None]


@dataclass(frozen=True)
class EpisodeAccounting:
    binding: ScheduleBinding
    decisions: int
    runtime_event_sha256: str
    executed_action_sha256: str
    decision_latency_status: str
    compute_cycles_status: str
    logical_operations: Mapping[str, int]
    raw_costs: Mapping[str, int | float | None]


def derive_step_accounting(step: RuntimeStep) -> StepAccounting:
    """Derive one step solely from its sealed runtime event and executed frames."""

    if not isinstance(step, RuntimeStep):
        raise ValueError("accounting requires RuntimeStep")
    decision = step.decision
    _verify_decision_integrity(decision)
    if any(decision.compute_cycles_by_node):
        raise ValueError(
            "compute_cycles lacks an authoritative cycle source; non-zero caller values are forbidden"
        )
    raw = costs_for_decision(decision).as_dict()
    if raw["compute_cycles"] != 0:
        raise RuntimeError("zero-cycle runtime event produced non-zero ledger cycles")
    raw["compute_cycles"] = None
    actions = [action.as_dict() for action in decision.executed_actions]
    return StepAccounting(
        binding=decision.binding,
        step=decision.step,
        decision_event_sha256=sha256(_canonical_bytes(decision.as_dict())).hexdigest(),
        executed_action_sha256=sha256(_canonical_bytes(actions)).hexdigest(),
        decision_latency_us=decision.completed_us - decision.started_us,
        decision_latency_status=LATENCY_STATUS,
        compute_cycles=None,
        compute_cycles_status=COMPUTE_CYCLES_STATUS,
        logical_operations=MappingProxyType(_logical_operations(decision)),
        raw_costs=_freeze(raw),
    )


def derive_episode_accounting(
    steps: Sequence[RuntimeStep], snapshot: LedgerSnapshot
) -> EpisodeAccounting:
    """Recompute a complete 256-step episode and cross-check the runtime snapshot."""

    if not isinstance(steps, Sequence) or len(steps) != EPISODE_STEPS:
        raise ValueError(f"episode accounting requires exactly {EPISODE_STEPS} RuntimeStep values")
    if not isinstance(snapshot, LedgerSnapshot):
        raise ValueError("episode accounting requires LedgerSnapshot")
    derived = tuple(derive_step_accounting(step) for step in steps)
    binding = derived[0].binding
    if any(row.binding != binding or row.step != index for index, row in enumerate(derived)):
        raise ValueError("runtime steps must be contiguous and schedule-bound")
    if snapshot.binding != binding or snapshot.decisions != EPISODE_STEPS:
        raise ValueError("ledger snapshot does not match the complete episode")

    event_documents = [step.decision.as_dict() for step in steps]
    event_sha = sha256(_canonical_bytes(event_documents)).hexdigest()
    if snapshot.event_sha256 != event_sha:
        raise ValueError("ledger event hash differs from authoritative runtime steps")

    totals: dict[str, int | float] = {name: 0 for name in COST_COMPONENTS}
    logical = {name: 0 for name in LOGICAL_OPERATION_NAMES}
    for row in derived:
        for name in COST_COMPONENTS:
            value = row.raw_costs[name]
            totals[name] += 0 if value is None else value
        for name in LOGICAL_OPERATION_NAMES:
            logical[name] += row.logical_operations[name]
    if snapshot.raw.as_dict() != totals:
        raise ValueError("ledger totals differ from rederived sealed events")

    totals_with_unresolved_cycles: dict[str, int | float | None] = dict(totals)
    totals_with_unresolved_cycles["compute_cycles"] = None
    action_documents = [
        [action.as_dict() for action in step.decision.executed_actions] for step in steps
    ]
    return EpisodeAccounting(
        binding=binding,
        decisions=EPISODE_STEPS,
        runtime_event_sha256=event_sha,
        executed_action_sha256=sha256(_canonical_bytes(action_documents)).hexdigest(),
        decision_latency_status=LATENCY_STATUS,
        compute_cycles_status=COMPUTE_CYCLES_STATUS,
        logical_operations=MappingProxyType(logical),
        raw_costs=_freeze(totals_with_unresolved_cycles),
    )


__all__ = [
    "COMPUTE_CYCLES_STATUS",
    "LATENCY_STATUS",
    "LOGICAL_OPERATION_NAMES",
    "EpisodeAccounting",
    "StepAccounting",
    "derive_episode_accounting",
    "derive_step_accounting",
]
