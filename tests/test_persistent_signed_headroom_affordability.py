from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import autorole.experiment.persistent_signed_headroom_execution as signed_execution
from autorole.experiment.persistent_signed_headroom_contract import (
    load_signed_headroom_contract,
)
from autorole.experiment.persistent_signed_headroom_episode import (
    SignedRolloutRuntime,
    build_signed_episode,
)
from autorole.experiment.persistent_signed_headroom_policy import (
    NodeActionLimits,
    NodePolicyInput,
    NodeRecurrentState,
    NodeRole,
    consume_pre_input,
    power_intent_battery_cost,
    power_intent_for,
    record_committed_power_intent,
)
from autorole.sim.episode_types import PowerIntent


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "configs/experiments/persistent_signed_paid_h3_headroom_train_v1.json"
)


def _full_reporter_intent() -> PowerIntent:
    return PowerIntent(
        sleep=False,
        sense=True,
        compute_tier="tiny",
        radio_on=True,
        listen_us=50_000,
        relay_ready=True,
        hop_limit=3,
    )


def _pre_input(
    battery_units: int,
    *,
    step: int = 45,
    local_reset: bool = False,
) -> NodePolicyInput:
    return NodePolicyInput(
        node_id=3,
        step=step,
        phase="pre_sense",
        battery_units=battery_units,
        previous_sample_q7=17,
        previous_sample_age=1,
        current_sample_q7=None,
        local_reset=local_reset,
        limits=NodeActionLimits(
            can_sleep=True,
            can_sense=True,
            can_radio=True,
            can_transmit=True,
            can_relay=True,
            can_tiny_compute=True,
            max_listen_us=100_000,
            max_payload_bytes=1,
            max_hops=3,
        ),
        messages=(),
        hop_feedback=(),
    )


def _reporter_role() -> NodeRole:
    return NodeRole(
        node_id=3,
        epoch=5,
        sink=False,
        reporter=True,
        scout=False,
        relay=True,
    )


def test_fit_failure_battery_two_projects_cost_three_intent_to_sleep() -> None:
    contract = load_signed_headroom_contract(CONFIG)
    desired = _full_reporter_intent()
    sleeping = PowerIntent.sleeping()
    costs = contract.resource_cost

    assert power_intent_battery_cost(desired, desired, costs) == 3
    assert power_intent_battery_cost(sleeping, desired, costs) == 0
    assert power_intent_for(
        _reporter_role(),
        _pre_input(2),
        contract.protocol,
        previous_requested_intent=desired,
        cost_model=costs,
    ) == sleeping
    assert power_intent_for(
        _reporter_role(),
        _pre_input(3),
        contract.protocol,
        previous_requested_intent=desired,
        cost_model=costs,
    ) == desired


def test_previous_requested_intent_controls_exact_mode_switch_cost() -> None:
    contract = load_signed_headroom_contract(CONFIG)
    costs = replace(contract.resource_cost, battery_per_mode_switch=3)
    desired = _full_reporter_intent()
    sleeping = PowerIntent.sleeping()

    assert power_intent_battery_cost(desired, desired, costs) == 3
    assert power_intent_battery_cost(desired, sleeping, costs) == 6
    assert power_intent_battery_cost(sleeping, desired, costs) == 3
    assert power_intent_battery_cost(sleeping, sleeping, costs) == 0
    assert power_intent_for(
        _reporter_role(),
        _pre_input(3),
        contract.protocol,
        previous_requested_intent=desired,
        cost_model=costs,
    ) == desired
    assert power_intent_for(
        _reporter_role(),
        _pre_input(3),
        contract.protocol,
        previous_requested_intent=sleeping,
        cost_model=costs,
    ) == sleeping
    with pytest.raises(ValueError, match="sleeping fallback exceed"):
        power_intent_for(
            _reporter_role(),
            _pre_input(2),
            contract.protocol,
            previous_requested_intent=desired,
            cost_model=costs,
        )


def test_committed_history_is_local_and_recovery_restores_sleeping() -> None:
    desired = _full_reporter_intent()
    initial = NodeRecurrentState.initial(3)
    assert initial.previous_requested_intent == PowerIntent.sleeping()

    committed = record_committed_power_intent(initial, desired)
    assert initial.previous_requested_intent == PowerIntent.sleeping()
    assert committed.previous_requested_intent == desired
    recovered = consume_pre_input(
        committed,
        _pre_input(2, step=46, local_reset=True),
    )
    assert recovered.previous_requested_intent == PowerIntent.sleeping()


def test_failed_all_node_power_commit_cannot_advance_history(monkeypatch) -> None:
    contract = load_signed_headroom_contract(CONFIG)
    runtime, evaluator = build_signed_episode(contract, contract.fit_cases[0])
    recorded: list[tuple[int, PowerIntent]] = []
    original_record = signed_execution.record_committed_power_intent

    def record(state: NodeRecurrentState, intent: PowerIntent) -> NodeRecurrentState:
        recorded.append((state.node_id, intent))
        return original_record(state, intent)

    def reject(
        self: SignedRolloutRuntime, intents: tuple[PowerIntent, ...]
    ) -> tuple[object, ...]:
        raise RuntimeError("synthetic all-node commit failure")

    monkeypatch.setattr(signed_execution, "record_committed_power_intent", record)
    monkeypatch.setattr(SignedRolloutRuntime, "commit_power_intents", reject)
    with pytest.raises(RuntimeError, match="synthetic all-node commit failure"):
        signed_execution.execute_engineering_smoke(
            contract,
            runtime,
            evaluator,
            arm="fit_grid_static_reporters",
            static_reporters=contract.protocol.static_candidate_reporters[0],
        )
    assert recorded == []


def test_all_ten_fit_rollouts_complete_with_exact_sleep_fallback(monkeypatch) -> None:
    contract = load_signed_headroom_contract(CONFIG)
    original_record = signed_execution.record_committed_power_intent
    target_intents: dict[tuple[int, int], PowerIntent] = {}
    node_steps = [0] * contract.protocol.node_count
    capture_target = False

    def record(state: NodeRecurrentState, intent: PowerIntent) -> NodeRecurrentState:
        step = node_steps[state.node_id]
        node_steps[state.node_id] += 1
        if capture_target:
            target_intents[(step, state.node_id)] = intent
        return original_record(state, intent)

    monkeypatch.setattr(signed_execution, "record_committed_power_intent", record)
    completed = []
    for reporters in contract.protocol.static_candidate_reporters:
        for case in contract.fit_cases:
            node_steps[:] = [0] * contract.protocol.node_count
            capture_target = (
                reporters == contract.protocol.static_candidate_reporters[0]
                and case.case_id == "fit_1"
            )
            runtime, evaluator = build_signed_episode(contract, case)
            result = signed_execution.execute_engineering_smoke(
                contract,
                runtime,
                evaluator,
                arm="fit_grid_static_reporters",
                static_reporters=reporters,
            ).result
            assert node_steps == [contract.protocol.steps] * contract.protocol.node_count
            assert result.case_id == case.case_id
            assert result.task.denominator == (
                contract.protocol.steps * contract.protocol.node_count
            )
            completed.append((reporters, case.case_id))

    assert len(completed) == 10
    assert target_intents[(44, 3)] == _full_reporter_intent()
    assert target_intents[(45, 3)] == PowerIntent.sleeping()
    assert target_intents[(46, 3)] == _full_reporter_intent()
    assert target_intents[(47, 3)] == PowerIntent.sleeping()
