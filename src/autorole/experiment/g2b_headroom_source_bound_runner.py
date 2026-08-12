"""Canonical value-equivalent, non-executable G2b episode rederivation.

This module deliberately validates exactly one already-recorded 256-step episode.  It
does not schedule the 96-episode preflight, emit an outcome, write an artifact, or
turn simulator accounting units into MCU measurements.  Its purpose is to make the
future execution boundary attackable: caller timestamps are ignored, caller cycles
must be zero, and every recorded action/frame is rederived from a canonical schedule
and the policy's actor-legal prior observation.  The exposed snapshot has no issuing-
runtime identity, so this is never source provenance or admissible evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, NoReturn

from autorole.experiment.g2b_headroom_accounting import derive_episode_accounting
from autorole.experiment.g2b_headroom_core import (
    CANDIDATE_ID,
    METHOD_IDS,
    initial_ewma_state,
    policy_actions,
)
from autorole.experiment.g2b_headroom_cost_clock_contract import (
    CLAIM,
    derive_design_only_step_accounting,
    load_g2b_headroom_cost_clock_contract,
)
from autorole.experiment.g2b_persistent_fault_contract import COST_COMPONENTS
from autorole.experiment.g2b_persistent_fault_simulator import (
    EPISODE_STEPS,
    EpisodeSchedule,
    generate_episode_schedule,
)
from autorole.experiment.g2b_persistent_fault_simulator_ledger import (
    LedgerSnapshot,
    ScheduleBinding,
)
from autorole.experiment.g2b_persistent_fault_simulator_runtime import (
    G2BEpisodeRuntime,
    RuntimeStep,
)


PRIMARY_COST_SCOPE: Final = "faulted_executed_episode_only"
BINDING_LEVEL: Final = "canonical_value_equivalent_not_issuing_runtime"


@dataclass(frozen=True)
class CanonicalValueEquivalentEpisodeAccounting:
    """Inadmissible synthetic accounting for one canonical-value-equivalent episode."""

    claim: str
    evidence_admissible: bool
    method_id: str
    binding: ScheduleBinding
    decisions: int
    synthetic_compute_cycles: int
    synthetic_decision_latency_us: int
    primary_costs: Mapping[str, int | float]
    primary_cost_scope: str
    counterfactual_costs_in_primary_normalizer: bool
    runtime_ownership_bound: bool
    binding_level: str


def _canonical_schedule(schedule: EpisodeSchedule) -> EpisodeSchedule:
    """Require the supplied schedule to be the deterministic frozen schedule identity."""

    if not isinstance(schedule, EpisodeSchedule):
        raise ValueError("canonical rederivation requires EpisodeSchedule")
    canonical = generate_episode_schedule(
        phase=schedule.phase, seed=schedule.seed, episode_id=schedule.episode_id
    )
    if ScheduleBinding.from_schedule(schedule) != ScheduleBinding.from_schedule(canonical):
        raise ValueError("schedule does not match the canonical schedule")
    return canonical


def _require_complete_records(records: Sequence[RuntimeStep]) -> tuple[RuntimeStep, ...]:
    if not isinstance(records, Sequence) or len(records) != EPISODE_STEPS:
        raise ValueError(f"canonical rederivation requires exactly {EPISODE_STEPS} runtime records")
    values = tuple(records)
    if any(not isinstance(row, RuntimeStep) for row in values):
        raise ValueError("canonical rederivation requires RuntimeStep records")
    # A repeated valid record has a valid individual seal, so reject it before any
    # aggregate/snapshot comparison gives it a chance to look like a complete trace.
    identities = tuple(id(row.decision) for row in values)
    if len(set(identities)) != len(identities):
        raise ValueError("runtime record replay is forbidden")
    capability = values[0].decision._runtime_capability
    if any(row.decision._runtime_capability is not capability for row in values):
        raise ValueError("runtime records must share one exact runtime identity")
    if any(row.decision.step != index for index, row in enumerate(values)):
        raise ValueError("runtime records must be contiguous from step zero")
    if any(any(row.decision.compute_cycles_by_node) for row in values):
        raise ValueError("canonical rederivation requires zero caller compute cycles")
    return values


def _primary_costs(
    records: Sequence[RuntimeStep], method_id: str
) -> tuple[int, int, Mapping[str, int | float]]:
    totals: dict[str, int | float] = {name: 0 for name in COST_COMPONENTS}
    previous_selected_path: str | None = None
    for row in records:
        profile = derive_design_only_step_accounting(
            row.decision,
            method_id=method_id,
            previous_selected_path=previous_selected_path,
        )
        totals["tx_byte_hop"] = int(totals["tx_byte_hop"]) + profile.tx_byte_hop
        totals["rx_byte_hop"] = int(totals["rx_byte_hop"]) + profile.rx_byte_hop
        totals["listen_time_us"] = int(totals["listen_time_us"]) + profile.listen_time_us
        totals["retry_attempt"] = int(totals["retry_attempt"]) + profile.retry_attempt
        totals["decision_latency_us"] = (
            int(totals["decision_latency_us"]) + profile.synthetic_decision_latency_us
        )
        totals["compute_cycles"] = int(totals["compute_cycles"]) + profile.compute_cycles
        totals["sense_operation"] = int(totals["sense_operation"]) + sum(
            action.sense for action in row.decision.executed_actions
        )
        totals["role_switch_l1"] = float(totals["role_switch_l1"]) + row.decision.role_switch_l1
        previous_selected_path = profile.selected_path if method_id == CANDIDATE_ID else None
    return (
        int(totals["compute_cycles"]),
        int(totals["decision_latency_us"]),
        MappingProxyType(totals),
    )


def _replay_policy_trace(
    method_id: str, schedule: EpisodeSchedule, records: Sequence[RuntimeStep]
) -> None:
    """Recreate proposals from runtime-owned prior observations only.

    The fresh runtime is intentionally used only to reconstruct the deterministic
    state transition.  Its synthetic timestamps are fixed and never compared with
    caller values, so a sealed caller clock cannot affect accounting or latency.
    """

    replay = G2BEpisodeRuntime(schedule)
    state = initial_ewma_state() if method_id == CANDIDATE_ID else None
    for index, recorded in enumerate(records):
        actions, state, selected_path = policy_actions(method_id, replay.observe(), state=state)
        reconstructed = replay.step(
            actions,
            started_us=0,
            completed_us=0,
            compute_cycles_by_node=(0,) * 5,
        ).decision
        decision = recorded.decision
        if (
            decision.binding != reconstructed.binding
            or decision.previous_roles != reconstructed.previous_roles
            or decision.proposed_actions != actions
            or decision.executed_actions != reconstructed.executed_actions
            or decision.frames != reconstructed.frames
            or decision.proposed_actions[4].query != selected_path
        ):
            raise ValueError(
                f"policy replay differs from actor-legal prior state at step {index}"
            )


def rederive_canonical_value_equivalent_episode(
    method_id: str,
    schedule: EpisodeSchedule,
    records: Sequence[RuntimeStep],
    snapshot: LedgerSnapshot,
) -> CanonicalValueEquivalentEpisodeAccounting:
    """Re-derive one value-equivalent episode; never bind its issuing runtime.

    A uniform event capability rejects mixed-runtime records.  In contrast, a whole
    trace and a whole snapshot produced by separate but byte-identical runtimes are
    observationally indistinguishable because ``LedgerSnapshot`` exposes no runtime
    capability.  The explicit result fields record that unresolved provenance.
    """

    # Contract/source closure must hold for direct rederivation too; plan construction
    # is not a prerequisite and cannot be treated as an ambient validation side effect.
    load_g2b_headroom_cost_clock_contract()
    if method_id not in METHOD_IDS:
        raise ValueError("unknown frozen headroom method")
    canonical = _canonical_schedule(schedule)
    values = _require_complete_records(records)
    if not isinstance(snapshot, LedgerSnapshot):
        raise ValueError("canonical rederivation requires LedgerSnapshot")
    binding = ScheduleBinding.from_schedule(canonical)
    if snapshot.binding != binding:
        raise ValueError("ledger snapshot does not bind the canonical schedule")
    # This checks every record seal, exact snapshot event digest, contiguous sequence,
    # and raw ledger totals.  Its timestamp-derived values are intentionally discarded.
    source = derive_episode_accounting(values, snapshot)
    if source.binding != binding:
        raise ValueError("sealed records do not bind the canonical schedule")
    _replay_policy_trace(method_id, canonical, values)
    compute, latency, costs = _primary_costs(values, method_id)
    return CanonicalValueEquivalentEpisodeAccounting(
        claim=CLAIM,
        evidence_admissible=False,
        method_id=method_id,
        binding=binding,
        decisions=EPISODE_STEPS,
        synthetic_compute_cycles=compute,
        synthetic_decision_latency_us=latency,
        primary_costs=costs,
        primary_cost_scope=PRIMARY_COST_SCOPE,
        counterfactual_costs_in_primary_normalizer=False,
        runtime_ownership_bound=False,
        binding_level=BINDING_LEVEL,
    )


def build_canonical_value_equivalent_runner_plan() -> dict[str, object]:
    """Return a deterministic, non-executable plan without generating a schedule."""

    contract = load_g2b_headroom_cost_clock_contract()
    return {
        "schema": "autorole.g2b-headroom-canonical-value-equivalent-runner-plan.v1",
        "classification": "single_episode_canonical_value_equivalent_rederivation_only",
        "claim": CLAIM,
        "cost_clock_contract_id": contract["contract_id"],
        "expected_episode_steps": EPISODE_STEPS,
        "methods": list(METHOD_IDS),
        "trace": "canonical_schedule_and_actor_legal_prior_state_replay",
        "runtime_ownership_bound": False,
        "binding_level": BINDING_LEVEL,
        "clock": "fixed_virtual_cost_clock_caller_timestamps_ignored",
        "compute": "synthetic_units_caller_cycles_must_be_zero",
        "primary_cost_scope": PRIMARY_COST_SCOPE,
        "counterfactual_costs_in_primary_normalizer": False,
        "evidence_admissible": False,
        "paper_eligible": False,
        "execute_authorized": False,
        "ready_to_execute": False,
        "approval_artifact": None,
        "result_artifact": None,
        "execution_blockers": [
            "ledger_snapshot_runtime_ownership_binding",
            "formal_96_episode_runner_not_integrated",
            "independent_execution_approval_absent",
        ],
        "forbidden": ["rollout", "outcome", "training", "hardware", "network", "artifact_write"],
    }


def execute_canonical_value_equivalent_preflight(*_args: object, **_kwargs: object) -> NoReturn:
    """Fail before schedule generation, rollout, result construction, or writes."""

    raise PermissionError("G2b canonical rederivation preflight execution is unauthorized")


# Compatibility names retain the existing import surface only. They do not confer
# source provenance or bind an issuing runtime; callers should use the canonical API.
rederive_source_bound_episode = rederive_canonical_value_equivalent_episode


def build_source_bound_runner_plan() -> dict[str, object]:
    return build_canonical_value_equivalent_runner_plan()


def execute_source_bound_preflight(*args: object, **kwargs: object) -> NoReturn:
    return execute_canonical_value_equivalent_preflight(*args, **kwargs)


__all__ = [
    "PRIMARY_COST_SCOPE",
    "BINDING_LEVEL",
    "CanonicalValueEquivalentEpisodeAccounting",
    "build_canonical_value_equivalent_runner_plan",
    "execute_canonical_value_equivalent_preflight",
    "rederive_canonical_value_equivalent_episode",
]
