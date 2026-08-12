"""Authoritative event and exact realized-cost ledger attacks for G2b."""

from copy import copy
from dataclasses import fields, replace

import pytest

from autorole.experiment.g2b_persistent_fault_contract import COST_COMPONENTS
from autorole.experiment.g2b_persistent_fault_simulator import generate_episode_schedule
from autorole.experiment.g2b_persistent_fault_simulator_ledger import (
    AttemptEvent,
    DecisionEvent,
    FrameEvent,
    HopAction,
    LedgerSnapshot,
    NodeAction,
    RawCosts,
    ScheduleBinding,
    costs_for_decision,
)
from autorole.experiment.g2b_persistent_fault_simulator_runtime import G2BEpisodeRuntime


ZERO_ROLE = (0.0, 0.0, 0.0, 0.0, 0.0)


def _schedule(episode_id: int = 0):
    return generate_episode_schedule(phase="preflight", seed=101, episode_id=episode_id)


def _idle_actions() -> tuple[NodeAction, ...]:
    return tuple(NodeAction.idle() for _ in range(5))


def _p0134_actions() -> tuple[NodeAction, ...]:
    path = "p0134"
    return (
        NodeAction(True, None, path, (), False, ZERO_ROLE),
        NodeAction(False, None, None, (path,), False, ZERO_ROLE),
        NodeAction.idle(),
        NodeAction(False, None, None, (path,), False, ZERO_ROLE),
        NodeAction(False, path, None, (), True, ZERO_ROLE),
    )


def _step(runtime: G2BEpisodeRuntime, actions: tuple[NodeAction, ...]):
    return runtime.step(
        actions,
        started_us=runtime.current_step * 1_000,
        completed_us=runtime.current_step * 1_000 + 50,
        compute_cycles_by_node=(10, 20, 30, 40, 50),
    )


def _attempt(
    binding: ScheduleBinding,
    *,
    traversal: int,
    path_hop: int,
    retry: int,
    edge: tuple[int, int],
    delivered: bool,
) -> AttemptEvent:
    return AttemptEvent._from_environment(
        binding=binding,
        step=0,
        path_id="p124",
        traversal_hop_index=traversal,
        path_hop_index=path_hop,
        retry_index=retry,
        edge=edge,
        link_draw=0.1 if delivered else 0.9,
        delivery_probability=0.5,
        delivered=delivered,
        listen_time_us=100,
    )


def test_full_path_ledger_counts_every_actual_attempt_byte_hop_and_local_work() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    result = _step(runtime, _p0134_actions())
    raw = costs_for_decision(result.decision)
    assert raw.as_dict() == {
        "tx_byte_hop": 81,
        "rx_byte_hop": 81,
        "listen_time_us": 600,
        "retry_attempt": 0,
        "decision_latency_us": 50,
        "compute_cycles": 150,
        "sense_operation": 1,
        "role_switch_l1": 0.0,
    }
    assert list(raw.as_dict()) == COST_COMPONENTS
    query, response = result.decision.frames
    assert query.frame_bytes == 10
    assert response.frame_bytes == 17
    assert query.planned_path_hops == response.planned_path_hops == 3


def test_retry_is_diagnostic_while_tx_and_rx_are_counted_from_attempts() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    for _ in range(93):
        _step(runtime, _idle_actions())
    path = "p34"
    actions = (
        NodeAction.idle(), NodeAction.idle(), NodeAction.idle(),
        NodeAction(True, None, path, (), False, ZERO_ROLE),
        NodeAction(False, path, None, (), False, ZERO_ROLE),
    )
    decision = _step(runtime, actions).decision
    query = decision.frames[0]
    assert [(item.retry_index, item.delivered) for item in query.attempts] == [
        (0, False), (1, True)
    ]
    raw = costs_for_decision(decision)
    assert raw.tx_byte_hop == sum(
        len(frame.attempts) * frame.frame_bytes for frame in decision.frames
    )
    assert raw.rx_byte_hop == sum(
        sum(attempt.delivered for attempt in frame.attempts) * frame.frame_bytes
        for frame in decision.frames
    )
    assert raw.retry_attempt == sum(
        attempt.retry_index > 0 for frame in decision.frames for attempt in frame.attempts
    ) == 2
    assert "energy" not in raw.as_dict()


def test_h0_local_decision_has_no_radio_but_keeps_exact_executed_work() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    roles = tuple(float(index == 0) * 0.1 for index in range(5))
    actions = list(_idle_actions())
    actions[4] = NodeAction(True, None, None, (), True, roles)
    decision = _step(runtime, tuple(actions)).decision
    raw = costs_for_decision(decision)
    assert decision.frames == ()
    assert raw.tx_byte_hop == raw.rx_byte_hop == raw.listen_time_us == 0
    assert raw.compute_cycles == 150
    assert raw.sense_operation == 1
    assert raw.decision_latency_us == 50
    assert raw.role_switch_l1 == pytest.approx(0.1)


def test_ledger_snapshot_is_bound_append_only_deterministic_and_two_way_stratified() -> None:
    first_runtime = G2BEpisodeRuntime(_schedule())
    second_runtime = G2BEpisodeRuntime(_schedule())
    for runtime in (first_runtime, second_runtime):
        _step(runtime, _idle_actions())
        _step(runtime, _p0134_actions())
    first = first_runtime.ledger_snapshot()
    second = second_runtime.ledger_snapshot()
    assert first == second
    assert first.decisions == 2
    assert first.binding == ScheduleBinding.from_schedule(_schedule())
    assert first.by_realized_attempted_hops[0].decision_latency_us == 100
    assert first.by_realized_attempted_hops[3].tx_byte_hop > 0
    assert first.by_realized_successful_hops[3].rx_byte_hop > 0
    document = first.as_dict()
    assert document["schema"] == "autorole.g2b-realized-cost-ledger.v2"
    assert set(document["by_realized_attempted_hops"]) == {"h0", "h1", "h2", "h3"}
    assert document["blind_hop_penalty"] is None
    assert document["provisional_energy_is_measured_energy"] is False
    assert len(first.event_sha256) == 64
    for component in COST_COMPONENTS:
        assert sum(getattr(row, component) for row in first.by_realized_attempted_hops) == pytest.approx(
            getattr(first.raw, component)
        )


def test_end_to_end_frame_rejects_more_than_two_total_retries() -> None:
    binding = ScheduleBinding.from_schedule(_schedule())
    attempts = (
        _attempt(binding, traversal=0, path_hop=0, retry=0, edge=(1, 2), delivered=False),
        _attempt(binding, traversal=0, path_hop=0, retry=1, edge=(1, 2), delivered=False),
        _attempt(binding, traversal=0, path_hop=0, retry=2, edge=(1, 2), delivered=True),
        _attempt(binding, traversal=1, path_hop=1, retry=0, edge=(2, 4), delivered=False),
        _attempt(binding, traversal=1, path_hop=1, retry=1, edge=(2, 4), delivered=True),
    )
    with pytest.raises(ValueError, match="two total retries"):
        FrameEvent._from_environment(
            binding=binding,
            step=0,
            flow_kind="response",
            path_id="p124",
            reverse=False,
            source_node=1,
            destination_node=4,
            header_bytes=1,
            payload_bytes=1,
            attempts=attempts,
            executed_chain=(
                HopAction(1, "respond", 0, (1, 2)),
                HopAction(2, "relay", 1, (2, 4)),
            ),
        )


def test_attempt_sequence_rejects_skips_wrong_edges_and_post_failure_hops() -> None:
    binding = ScheduleBinding.from_schedule(_schedule())
    base = dict(
        binding=binding, step=0, flow_kind="response", path_id="p124", reverse=False,
        source_node=1, destination_node=4, header_bytes=1, payload_bytes=1,
        executed_chain=(HopAction(1, "respond", 0, (1, 2)),),
    )
    skipped = _attempt(binding, traversal=0, path_hop=0, retry=1, edge=(1, 2), delivered=True)
    wrong = _attempt(binding, traversal=0, path_hop=0, retry=0, edge=(1, 3), delivered=True)
    failed = _attempt(binding, traversal=0, path_hop=0, retry=0, edge=(1, 2), delivered=False)
    later = _attempt(binding, traversal=1, path_hop=1, retry=0, edge=(2, 4), delivered=True)
    for attempts in ((skipped,), (wrong,), (failed, later), ()):
        with pytest.raises(ValueError):
            FrameEvent._from_environment(**base, attempts=attempts)


def test_events_and_snapshot_require_environment_authority_and_binding() -> None:
    binding = ScheduleBinding.from_schedule(_schedule())
    assert tuple(fields(ScheduleBinding))[0].name == "phase"
    assert "binding" in AttemptEvent.__dataclass_fields__
    assert "binding" in FrameEvent.__dataclass_fields__
    assert "binding" in DecisionEvent.__dataclass_fields__
    assert "binding" in LedgerSnapshot.__dataclass_fields__
    with pytest.raises((TypeError, ValueError), match="environment|argument"):
        AttemptEvent(
            binding, 0, "p24", 0, 0, 0, (2, 4), 0.1, 0.98, True, 1
        )
    with pytest.raises((TypeError, ValueError), match="environment|argument"):
        FrameEvent(binding, 0, "response", "p24", False, 2, 4, 1, 1, (), ())
    with pytest.raises((TypeError, ValueError), match="runtime|argument"):
        DecisionEvent(binding, 0, 0, 1, (1,) * 5, _idle_actions(), _idle_actions(), (ZERO_ROLE,) * 5, ())
    with pytest.raises((TypeError, ValueError), match="environment|argument"):
        LedgerSnapshot(binding, 0, RawCosts(), (RawCosts(),) * 4, (RawCosts(),) * 4, "0" * 64)


def test_decision_rejects_free_frames_unbacked_actions_and_nonprojection() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    decision = _step(runtime, _p0134_actions()).decision
    with pytest.raises(ValueError, match="exact actual frame"):
        replace(decision, frames=())
    with pytest.raises(ValueError, match="exact actual frame"):
        replace(decision, executed_actions=_idle_actions())
    proposals = list(decision.proposed_actions)
    proposals[4] = replace(proposals[4], query="p0124")
    with pytest.raises(ValueError, match="projection"):
        replace(decision, proposed_actions=tuple(proposals))
    executed = list(decision.executed_actions)
    executed[0] = replace(executed[0], fuse=True)
    with pytest.raises(ValueError):
        replace(decision, executed_actions=tuple(executed))


def test_decision_rejects_duplicate_query_and_mismatched_response_frame_chains() -> None:
    left = _step(G2BEpisodeRuntime(_schedule()), _p0134_actions()).decision
    right = _step(G2BEpisodeRuntime(_schedule()), (
        NodeAction(True, None, "p0124", (), False, ZERO_ROLE),
        NodeAction(False, None, None, ("p0124",), False, ZERO_ROLE),
        NodeAction(False, None, None, ("p0124",), False, ZERO_ROLE),
        NodeAction.idle(),
        NodeAction(False, "p0124", None, (), True, ZERO_ROLE),
    )).decision
    with pytest.raises(ValueError, match="causal query"):
        replace(left, frames=(left.frames[0], left.frames[0]))
    with pytest.raises(ValueError, match="causal query"):
        replace(left, frames=(left.frames[0], right.frames[1]))


def test_ledger_revalidates_link_draw_probability_and_schedule_identity() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    decision = _step(runtime, _p0134_actions()).decision
    frame = decision.frames[0]
    attempt = replace(frame.attempts[0], link_draw=0.0, delivered=True)
    forged_frame = replace(frame, attempts=(attempt,) + frame.attempts[1:])
    forged_decision = replace(decision, frames=(forged_frame,) + decision.frames[1:])
    with pytest.raises(ValueError, match="integrity"):
        runtime._ledger._record(forged_decision)
    with pytest.raises(ValueError, match="exact runtime"):
        G2BEpisodeRuntime(_schedule(1))._ledger._record(decision)


def test_ledger_is_append_only_and_rejects_duplicate_or_out_of_order_steps() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    _step(runtime, _idle_actions())
    second = _step(runtime, _idle_actions()).decision
    with pytest.raises(ValueError, match="contiguous"):
        runtime._ledger._record(second)
    with pytest.raises(ValueError, match="DecisionEvent"):
        runtime._ledger._record({})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step", True),
        ("step", 256),
        ("completed_us", -1),
        ("compute_cycles_by_node", (10, 20, 30, 40, False)),
        ("previous_roles", (ZERO_ROLE,) * 4),
        ("frames", []),
    ],
)
def test_decision_bool_type_shape_and_boundary_attacks(field, value) -> None:
    decision = _step(G2BEpisodeRuntime(_schedule()), _idle_actions()).decision
    with pytest.raises(ValueError):
        replace(decision, **{field: value})


def test_raw_costs_reject_bool_negative_fractional_and_nonfinite_values() -> None:
    for field, value in (
        ("tx_byte_hop", True),
        ("rx_byte_hop", -1),
        ("listen_time_us", 0.5),
        ("role_switch_l1", -0.1),
        ("role_switch_l1", float("nan")),
    ):
        with pytest.raises(ValueError):
            RawCosts(**{field: value})


def test_public_factory_cannot_forge_zero_cost_idle_execution_for_full_path_proposal() -> None:
    import autorole.experiment.g2b_persistent_fault_simulator_ledger as module

    assert not hasattr(DecisionEvent, "_from_runtime")
    assert "RealizedCostLedger" not in module.__all__
    runtime = G2BEpisodeRuntime(_schedule())
    valid = _step(runtime, _p0134_actions()).decision
    forged = replace(
        valid,
        completed_us=valid.started_us,
        compute_cycles_by_node=(0,) * 5,
        executed_actions=_idle_actions(),
        frames=(),
    )
    with pytest.raises(ValueError, match="integrity"):
        runtime._ledger._record(forged)


def test_event_capability_rejects_manual_copy_replay_and_other_runtime_attacks() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    decision = _step(runtime, _p0134_actions()).decision
    with pytest.raises(TypeError):
        DecisionEvent(
            decision.binding, 0, 0, 0, (0,) * 5, _p0134_actions(),
            _idle_actions(), (ZERO_ROLE,) * 5, (),
        )
    with pytest.raises(ValueError, match="contiguous"):
        runtime._ledger._record(copy(decision))
    token_copy = replace(decision, completed_us=decision.completed_us + 1)
    with pytest.raises(ValueError, match="integrity"):
        runtime._ledger._record(token_copy)
    with pytest.raises(ValueError, match="exact runtime"):
        G2BEpisodeRuntime(_schedule())._ledger._record(decision)
