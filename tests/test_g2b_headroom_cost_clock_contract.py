"""Design-only cost/clock contract attacks for the G2b headroom preflight."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

import autorole.experiment.g2b_headroom_cost_clock_contract as cost_clock
from autorole.experiment.g2b_headroom_cost_clock_contract import (
    CANDIDATE_ID,
    PRIMITIVE_UNITS,
    derive_design_only_frame_head_units,
    derive_design_only_step_accounting,
    load_g2b_headroom_cost_clock_contract,
)
from autorole.experiment.g2b_persistent_fault_simulator import generate_episode_schedule
from autorole.experiment.g2b_persistent_fault_simulator_ledger import NodeAction
from autorole.experiment.g2b_persistent_fault_simulator_runtime import G2BEpisodeRuntime


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZERO_ROLE = (0.0,) * 5


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _actions(path: str | None, *, source_active: bool = True) -> tuple[NodeAction, ...]:
    source = None if path is None else int(path[1])
    relay_nodes = set(() if path in (None, "p24", "p34") else (int(path[2]),))
    return tuple(
        NodeAction(
            sense=node == 4 or (node == source and source_active),
            query=path if node == 4 else None,
            respond=path if node == source and source_active else None,
            relay=(path,) if node in relay_nodes else (),
            fuse=node == 4,
            role=ZERO_ROLE,
        )
        for node in range(5)
    )


def _decision(
    path: str | None = "p24",
    *,
    started_us: int = 0,
    completed_us: int = 1,
    source_active: bool = True,
    episode_id: int = 0,
):
    runtime = G2BEpisodeRuntime(
        generate_episode_schedule(phase="preflight", seed=101, episode_id=episode_id)
    )
    return runtime.step(
        _actions(path, source_active=source_active),
        started_us=started_us,
        completed_us=completed_us,
        compute_cycles_by_node=(0,) * 5,
    ).decision


def _resigned_attack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate,
) -> Path:
    document = yaml.safe_load(cost_clock.CONTRACT_PATH.read_text())
    mutate(document)
    target = tmp_path / "g2b_headroom_cost_clock_attack.yaml"
    target.write_text(yaml.safe_dump(document, sort_keys=False))
    monkeypatch.setattr(cost_clock, "EXPECTED_CONTRACT_SHA256", sha256(target.read_bytes()).hexdigest())
    monkeypatch.setattr(cost_clock, "EXPECTED_SEMANTIC_SHA256", sha256(_canonical(document)).hexdigest())
    return target


def test_cost_clock_contract_is_design_only_and_not_mcu_measurement() -> None:
    contract = load_g2b_headroom_cost_clock_contract()
    assert contract["claim"] == "simulator_accounting_units_not_measured_mcu_cycles"
    assert contract["execution"]["execute_authorized"] is False
    assert contract["execution"]["ready_to_execute"] is False
    assert contract["evidence_boundary"]["measured_mcu_cycles"] is False
    assert contract["evidence_boundary"]["decision_event_timestamps_used"] is False
    assert contract["cost_scope"]["matched_no_fault_counterfactual_costs"] == (
        "diagnostic_only_excluded_from_primary_normalizers"
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(claim="measured_mcu_cycles"),
        lambda c: c["compute_profile"].update(virtual_frequency_hz=True),
        lambda c: c["compute_profile"]["primitive_units"].update(static_route_selection=-1),
        lambda c: c["compute_profile"]["primitive_units"].update(fuse_task_head=95),
        lambda c: c["compute_profile"]["method_rules"].update(fuse_task_head_rule="only_if_delivered"),
        lambda c: c["radio_profile"]["query"].update(header_bytes=8, frame_bytes=9),
        lambda c: c["radio_profile"].update(maximum_retries_per_end_to_end_frame=3),
        lambda c: c["latency_profile"].update(caller_started_completed_us="trusted"),
        lambda c: c["trace_contract"].update(policy_trace_requirement="caller_aggregate"),
        lambda c: c["cost_scope"].update(matched_no_fault_counterfactual_costs="included"),
        lambda c: c["gate_identity"].update(maximum_total_normalized_cost_increase=0.03),
        lambda c: c["execution"].update(execute_authorized=True),
        lambda c: c["radio_profile"].update(unknown_timing_escape=0),
    ],
)
def test_semantic_resign_cannot_change_claim_units_frames_clock_thresholds_or_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutate
) -> None:
    target = _resigned_attack(tmp_path, monkeypatch, mutate)
    with pytest.raises(ValueError):
        load_g2b_headroom_cost_clock_contract(target)


def test_duplicate_yaml_key_is_rejected_before_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = cost_clock.CONTRACT_PATH.read_text() + "\nclaim: duplicate\n"
    target = tmp_path / "duplicate.yaml"
    target.write_text(raw)
    monkeypatch.setattr(cost_clock, "EXPECTED_CONTRACT_SHA256", sha256(target.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_g2b_headroom_cost_clock_contract(target)


def test_static_and_candidate_charge_honestly_but_share_task_head_units() -> None:
    static_decision = _decision()
    candidate_decision = _decision()
    static = derive_design_only_step_accounting(
        static_decision,
        method_id="fixed_budget_static_h1_p24",
        previous_selected_path=None,
    )
    candidate = derive_design_only_step_accounting(
        candidate_decision,
        method_id=CANDIDATE_ID,
        previous_selected_path=None,
    )
    assert static.evidence_admissible is False
    assert candidate.claim == "simulator_accounting_units_not_measured_mcu_cycles"
    assert candidate.compute_cycles - static.compute_cycles == (
        2 * PRIMITIVE_UNITS["causal_path_score_per_path"]
        + PRIMITIVE_UNITS["causal_path_argmax_and_canonical_tie_break"]
        + PRIMITIVE_UNITS["causal_zero_score_fallback_test"]
        - PRIMITIVE_UNITS["static_route_selection"]
    )
    assert PRIMITIVE_UNITS["fuse_task_head"] == 96


def test_missing_input_and_h0_fallback_still_charge_one_equal_task_head() -> None:
    runtime = G2BEpisodeRuntime(generate_episode_schedule(phase="preflight", seed=101, episode_id=0))
    decision = None
    for step in range(16):
        decision = runtime.step(
            _actions(None), started_us=step, completed_us=step,
            compute_cycles_by_node=(0,) * 5,
        ).decision
    assert decision is not None
    assert decision.executed_actions[4].fuse is False
    result = derive_design_only_step_accounting(
        decision, method_id=CANDIDATE_ID, previous_selected_path=None
    )
    expected_policy = (
        2 * PRIMITIVE_UNITS["causal_path_score_per_path"]
        + PRIMITIVE_UNITS["causal_path_argmax_and_canonical_tie_break"]
        + PRIMITIVE_UNITS["causal_zero_score_fallback_test"]
    )
    assert result.compute_cycles == (
        expected_policy
        + 5 * PRIMITIVE_UNITS["role_head_per_node"]
        + PRIMITIVE_UNITS["sense_head"]
        + PRIMITIVE_UNITS["fuse_task_head"]
    )


def test_candidate_prior_state_update_is_charged_and_step_zero_cannot_fake_it() -> None:
    runtime = G2BEpisodeRuntime(generate_episode_schedule(phase="preflight", seed=101, episode_id=0))
    runtime.step(_actions("p24"), started_us=0, completed_us=1, compute_cycles_by_node=(0,) * 5)
    decision = runtime.step(
        _actions("p24"), started_us=10, completed_us=11, compute_cycles_by_node=(0,) * 5
    ).decision
    no_update = derive_design_only_step_accounting(
        decision, method_id=CANDIDATE_ID, previous_selected_path=None
    )
    updated = derive_design_only_step_accounting(
        decision, method_id=CANDIDATE_ID, previous_selected_path="p24"
    )
    assert updated.compute_cycles - no_update.compute_cycles == (
        PRIMITIVE_UNITS["causal_ewma_selected_edge_delivery_update"]
        + PRIMITIVE_UNITS["causal_selected_source_availability_update"]
    )
    with pytest.raises(ValueError, match="step zero"):
        derive_design_only_step_accounting(
            _decision(), method_id=CANDIDATE_ID, previous_selected_path="p24"
        )


def test_timestamps_are_not_a_clock_and_critical_path_is_not_total_work() -> None:
    first = derive_design_only_step_accounting(
        _decision(started_us=0, completed_us=1),
        method_id="fixed_budget_static_h1_p24",
        previous_selected_path=None,
    )
    second = derive_design_only_step_accounting(
        _decision(started_us=9_000_000, completed_us=99_000_000),
        method_id="fixed_budget_static_h1_p24",
        previous_selected_path=None,
    )
    assert first == second
    fallback = derive_design_only_step_accounting(
        _decision(path=None), method_id=CANDIDATE_ID, previous_selected_path=None
    )
    assert fallback.synthetic_decision_latency_us < (fallback.compute_cycles + 63) // 64
    assert fallback.frame_attempts == fallback.tx_byte_hop == fallback.rx_byte_hop == 0


def test_attempt_bytes_delivery_retry_and_listen_are_rederived_exactly() -> None:
    decision = _decision()
    result = derive_design_only_step_accounting(
        decision, method_id="fixed_budget_static_h1_p24", previous_selected_path=None
    )
    attempts = [attempt for frame in decision.frames for attempt in frame.attempts]
    assert result.frame_attempts == len(attempts)
    assert result.tx_byte_hop == sum(len(frame.attempts) * frame.frame_bytes for frame in decision.frames)
    assert result.rx_byte_hop == sum(
        sum(attempt.delivered for attempt in frame.attempts) * frame.frame_bytes
        for frame in decision.frames
    )
    assert result.retry_attempt == sum(attempt.retry_index > 0 for attempt in attempts)
    assert result.listen_time_us == sum(attempt.listen_time_us for attempt in attempts)


def test_relay_compute_comes_from_reached_frame_chain_not_requested_tuple() -> None:
    decision = _decision(path="p124")
    units = derive_design_only_frame_head_units(decision)
    relay_hops = [
        hop for frame in decision.frames for hop in frame.executed_chain
        if hop.action_head == "relay"
    ]
    assert relay_hops
    assert sum(units) == sum(
        PRIMITIVE_UNITS[{"query": "query_head", "respond": "respond_head", "relay": "relay_head_per_executed_chain_hop"}[hop.action_head]]
        for frame in decision.frames for hop in frame.executed_chain
    )


def test_source_mask_gate_rejects_inconsistent_proposal_and_fallback_has_no_radio() -> None:
    decision = _decision(path="p24", source_active=False)
    result = derive_design_only_step_accounting(
        decision, method_id=CANDIDATE_ID, previous_selected_path=None
    )
    assert all(frame.flow_kind != "response" for frame in decision.frames)
    assert result.selected_path == "p24"

    runtime = G2BEpisodeRuntime(generate_episode_schedule(phase="preflight", seed=101, episode_id=0))
    inconsistent = runtime.step(
        tuple(
            replace(action, sense=False, respond="p24") if node == 2 else action
            for node, action in enumerate(_actions("p24"))
        ),
        started_us=0, completed_us=1, compute_cycles_by_node=(0,) * 5,
    ).decision
    with pytest.raises(ValueError, match="source mask gate"):
        derive_design_only_step_accounting(
            inconsistent, method_id=CANDIDATE_ID, previous_selected_path=None
        )


def test_failed_query_never_creates_phantom_response_cost() -> None:
    found = None
    for episode_id in range(32):
        runtime = G2BEpisodeRuntime(
            generate_episode_schedule(phase="preflight", seed=101, episode_id=episode_id)
        )
        for step in range(256):
            decision = runtime.step(
                _actions("p24"), started_us=step, completed_us=step,
                compute_cycles_by_node=(0,) * 5,
            ).decision
            if decision.frames and not decision.frames[0].end_to_end_delivered:
                found = decision
                break
        if found is not None:
            break
    assert found is not None
    assert [frame.flow_kind for frame in found.frames] == ["query"]
    result = derive_design_only_step_accounting(
        found, method_id="fixed_budget_static_h1_p24", previous_selected_path=None
    )
    assert result.tx_byte_hop == sum(
        len(frame.attempts) * frame.frame_bytes for frame in found.frames
    )


def test_caller_cycles_event_mutation_and_integer_overflow_fail_closed() -> None:
    decision = _decision()
    with pytest.raises(ValueError, match="zero caller compute"):
        derive_design_only_step_accounting(
            replace(decision, compute_cycles_by_node=(1, 0, 0, 0, 0)),
            method_id="fixed_budget_static_h1_p24",
            previous_selected_path=None,
        )
    with pytest.raises(OverflowError, match="int64"):
        cost_clock._checked_add(cost_clock.MAX_INTERMEDIATE, 1)
    with pytest.raises(OverflowError, match="int64"):
        cost_clock._checked_mul(cost_clock.MAX_INTERMEDIATE, 2)
    with pytest.raises(ValueError, match="exact non-negative"):
        cost_clock._checked_add(False, 1)


def test_cli_is_deterministic_write_free_and_has_no_execute_or_output(tmp_path: Path) -> None:
    script = PROJECT_ROOT / "scripts/g2b_headroom_cost_clock_validate.py"
    before = tuple(sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")))
    first = subprocess.run(
        [sys.executable, str(script)], cwd=PROJECT_ROOT, check=True, text=True,
        capture_output=True,
    )
    second = subprocess.run(
        [sys.executable, str(script)], cwd=PROJECT_ROOT, check=True, text=True,
        capture_output=True,
    )
    assert first.stdout == second.stdout
    assert json.loads(first.stdout)["execute_authorized"] is False
    for flag in ("--execute", "--output"):
        rejected = subprocess.run(
            [sys.executable, str(script), flag], cwd=PROJECT_ROOT, text=True,
            capture_output=True,
        )
        assert rejected.returncode != 0
    after = tuple(sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")))
    assert after == before
