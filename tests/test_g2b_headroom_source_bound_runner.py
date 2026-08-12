"""RED-first attacks for the disabled G2b canonical-value rederivation."""

from dataclasses import replace

import pytest

import autorole.experiment.g2b_headroom_source_bound_runner as runner
from autorole.experiment.g2b_headroom_core import (
    CANDIDATE_ID,
    REFERENCE_IDS,
    initial_ewma_state,
    policy_actions,
)
from autorole.experiment.g2b_headroom_source_bound_runner import (
    build_canonical_value_equivalent_runner_plan,
    execute_canonical_value_equivalent_preflight,
    rederive_canonical_value_equivalent_episode,
)
from autorole.experiment.g2b_persistent_fault_simulator import generate_episode_schedule
from autorole.experiment.g2b_persistent_fault_simulator_runtime import G2BEpisodeRuntime


def _episode(
    method_id: str,
    *,
    steps: int = 256,
    started_base_us: int = 100,
    completed_base_us: int = 999_999,
):
    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    runtime = G2BEpisodeRuntime(schedule)
    state = initial_ewma_state() if method_id == CANDIDATE_ID else None
    records = []
    for step in range(steps):
        actions, state, _ = policy_actions(method_id, runtime.observe(), state=state)
        records.append(runtime.step(
            actions, started_us=started_base_us + step, completed_us=completed_base_us + step,
            compute_cycles_by_node=(0,) * 5,
        ))
    return schedule, tuple(records), runtime.ledger_snapshot()


def test_future_runner_rederives_complete_trace_and_excludes_counterfactual_costs() -> None:
    schedule, records, snapshot = _episode(REFERENCE_IDS[0])
    result = rederive_canonical_value_equivalent_episode(
        REFERENCE_IDS[0], schedule, records, snapshot
    )
    assert result.decisions == 256
    assert result.synthetic_compute_cycles > 0
    assert result.synthetic_decision_latency_us > 0
    assert result.counterfactual_costs_in_primary_normalizer is False
    assert result.evidence_admissible is False
    assert result.claim == "simulator_accounting_units_not_measured_mcu_cycles"
    assert result.runtime_ownership_bound is False
    assert result.binding_level == "canonical_value_equivalent_not_issuing_runtime"


@pytest.mark.parametrize("method_id", (*REFERENCE_IDS, CANDIDATE_ID))
def test_replayer_accepts_each_frozen_method(method_id: str) -> None:
    schedule, records, snapshot = _episode(method_id)
    assert rederive_canonical_value_equivalent_episode(
        method_id, schedule, records, snapshot
    ).method_id == method_id


def test_replayer_rejects_gap_replay_cycle_and_future_policy_attacks() -> None:
    schedule, records, snapshot = _episode(CANDIDATE_ID)
    with pytest.raises(ValueError, match="exactly 256"):
        rederive_canonical_value_equivalent_episode(CANDIDATE_ID, schedule, records[:-1], snapshot)
    with pytest.raises(ValueError, match="replay"):
        rederive_canonical_value_equivalent_episode(CANDIDATE_ID, schedule, records[:1] * 256, snapshot)
    bad = replace(records[10].decision, compute_cycles_by_node=(1, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="zero caller compute"):
        rederive_canonical_value_equivalent_episode(
            CANDIDATE_ID, schedule, records[:10] + (replace(records[10], decision=bad),) + records[11:], snapshot
        )


def test_replayer_rejects_chimera_records_from_two_sealed_runtimes() -> None:
    schedule, records, snapshot = _episode(REFERENCE_IDS[0])
    _, other_records, _ = _episode(REFERENCE_IDS[0])
    chimera = records[:100] + (other_records[100],) + records[101:]
    with pytest.raises(ValueError, match="one exact runtime identity"):
        rederive_canonical_value_equivalent_episode(REFERENCE_IDS[0], schedule, chimera, snapshot)


def test_value_equivalent_foreign_snapshot_is_explicitly_unbound() -> None:
    schedule, records_a, snapshot_a = _episode(REFERENCE_IDS[0])
    _, records_b, _ = _episode(REFERENCE_IDS[0])
    result = rederive_canonical_value_equivalent_episode(
        REFERENCE_IDS[0], schedule, records_b, snapshot_a
    )
    assert result.runtime_ownership_bound is False
    assert result.evidence_admissible is False
    assert result.binding_level == "canonical_value_equivalent_not_issuing_runtime"


def test_direct_rederivation_requires_cost_clock_source_closure(monkeypatch) -> None:
    schedule, records, snapshot = _episode(REFERENCE_IDS[0])

    def rejected_contract() -> dict[str, object]:
        raise ValueError("cost-clock source closure failed")

    monkeypatch.setattr(runner, "load_g2b_headroom_cost_clock_contract", rejected_contract)
    with pytest.raises(ValueError, match="source closure"):
        rederive_canonical_value_equivalent_episode(
            REFERENCE_IDS[0], schedule, records, snapshot
        )


def test_replayer_ignores_sealed_caller_timestamps_and_rejects_valid_wrong_policy() -> None:
    schedule, records, snapshot = _episode(REFERENCE_IDS[0])
    _, other_records, other_snapshot = _episode(
        REFERENCE_IDS[0], started_base_us=20_000, completed_base_us=90_000
    )
    first = rederive_canonical_value_equivalent_episode(
        REFERENCE_IDS[0], schedule, records, snapshot
    )
    second = rederive_canonical_value_equivalent_episode(
        REFERENCE_IDS[0], schedule, other_records, other_snapshot
    )
    assert first.primary_costs == second.primary_costs
    assert first.synthetic_decision_latency_us == second.synthetic_decision_latency_us
    # A fresh valid p34 trace is still insufficient when it was selected from an
    # incorrect policy trace rather than the candidate's actor-legal observation.
    _, p34_records, p34_snapshot = _episode(REFERENCE_IDS[1])
    with pytest.raises(ValueError, match="policy replay"):
        rederive_canonical_value_equivalent_episode(
            CANDIDATE_ID, schedule, p34_records, p34_snapshot
        )


def test_plan_has_no_execution_approval_or_measured_claim() -> None:
    plan = build_canonical_value_equivalent_runner_plan()
    assert plan["execute_authorized"] is False
    assert plan["ready_to_execute"] is False
    assert plan["approval_artifact"] is None
    assert plan["result_artifact"] is None
    assert plan["claim"] == "simulator_accounting_units_not_measured_mcu_cycles"
    assert plan["runtime_ownership_bound"] is False
    assert plan["binding_level"] == "canonical_value_equivalent_not_issuing_runtime"
    assert plan["execution_blockers"] == [
        "ledger_snapshot_runtime_ownership_binding",
        "formal_96_episode_runner_not_integrated",
        "independent_execution_approval_absent",
    ]
    with pytest.raises(PermissionError, match="unauthorized"):
        execute_canonical_value_equivalent_preflight()
