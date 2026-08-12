"""Source-bound accounting attacks for the still-unauthorized G2b runner."""

from dataclasses import replace

import pytest

from autorole.experiment.g2b_headroom_accounting import (
    derive_episode_accounting,
    derive_step_accounting,
)
from autorole.experiment.g2b_persistent_fault_simulator import generate_episode_schedule
from autorole.experiment.g2b_persistent_fault_simulator_ledger import NodeAction
from autorole.experiment.g2b_persistent_fault_simulator_runtime import (
    G2BEpisodeRuntime,
    RuntimeStep,
)


ZERO_ROLE = (0.0,) * 5


def _actions(path: str = "p24") -> tuple[NodeAction, ...]:
    source = int(path[1])
    return tuple(
        NodeAction(
            node in (source, 4),
            path if node == 4 else None,
            path if node == source else None,
            (),
            node == 4,
            ZERO_ROLE,
        )
        for node in range(5)
    )


def _step(runtime: G2BEpisodeRuntime, *, cycles: tuple[int, ...] = (0,) * 5) -> RuntimeStep:
    start = runtime.current_step * 1_000
    return runtime.step(
        _actions(),
        started_us=start,
        completed_us=start + 50,
        compute_cycles_by_node=cycles,
    )


def test_step_accounting_derives_latency_and_logical_work_from_sealed_event() -> None:
    runtime = G2BEpisodeRuntime(
        generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    )
    result = derive_step_accounting(_step(runtime))
    assert result.decision_latency_us == 50
    assert result.compute_cycles is None
    assert result.compute_cycles_status == "unresolved_no_authoritative_cycle_source"
    assert result.logical_operations["sense"] == 2
    assert result.logical_operations["query"] in (0, 1)
    assert result.logical_operations["role_coordinate_write"] == 0
    assert result.raw_costs["decision_latency_us"] == 50
    assert result.raw_costs["compute_cycles"] is None


def test_nonzero_caller_cycles_are_rejected_instead_of_relabelled() -> None:
    runtime = G2BEpisodeRuntime(
        generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    )
    step = _step(runtime, cycles=(1, 2, 3, 4, 5))
    with pytest.raises(ValueError, match="authoritative cycle source"):
        derive_step_accounting(step)


def test_forged_latency_cycles_or_actions_fail_the_event_seal() -> None:
    runtime = G2BEpisodeRuntime(
        generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    )
    step = _step(runtime)
    attacks = (
        replace(step.decision, completed_us=51),
        replace(step.decision, compute_cycles_by_node=(1, 0, 0, 0, 0)),
    )
    with pytest.raises(ValueError, match="exact actual frame"):
        replace(
            step.decision,
            executed_actions=(
                *step.decision.executed_actions[:2],
                NodeAction.idle(),
                *step.decision.executed_actions[3:],
            ),
        )
    for decision in attacks:
        with pytest.raises(ValueError, match="integrity seal"):
            derive_step_accounting(replace(step, decision=decision))


def test_episode_accounting_recomputes_snapshot_and_rejects_cost_forgery() -> None:
    runtime = G2BEpisodeRuntime(
        generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    )
    steps = tuple(_step(runtime) for _ in range(256))
    snapshot = runtime.ledger_snapshot()
    result = derive_episode_accounting(steps, snapshot)
    assert result.decisions == 256
    assert result.raw_costs["decision_latency_us"] == 12_800
    assert result.raw_costs["compute_cycles"] is None
    assert result.runtime_event_sha256 == snapshot.event_sha256

    forged_raw = replace(snapshot.raw, decision_latency_us=snapshot.raw.decision_latency_us + 1)
    forged_snapshot = replace(snapshot, raw=forged_raw)
    with pytest.raises(ValueError, match="ledger totals"):
        derive_episode_accounting(steps, forged_snapshot)
