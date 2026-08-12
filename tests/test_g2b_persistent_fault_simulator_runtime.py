"""Causal observation/runtime attacks for the pure-software G2b primitive."""

from dataclasses import fields, replace

import numpy as np
import pytest

from autorole.experiment.g2b_persistent_fault_contract import ACTIONS, ACTOR_INPUTS
from autorole.experiment.g2b_persistent_fault_simulator import (
    EPISODE_STEPS,
    build_no_fault_counterfactual,
    generate_episode_schedule,
)
from autorole.experiment.g2b_persistent_fault_simulator_geometry import fixed_neighbors
from autorole.experiment.g2b_persistent_fault_simulator_ledger import NodeAction
from autorole.experiment.g2b_persistent_fault_simulator_runtime import (
    CRITIC_VIEW_SUPPORTED,
    MESSAGE_TTL_STEPS,
    NO_MESSAGE_AGE,
    TASK_RECOVERY_METRICS_SUPPORTED,
    ActorHistory,
    ActorObservation,
    G2BEpisodeRuntime,
    actor_observation,
    require_matched_schedules,
    require_recovery_pair,
)


ZERO_ROLE = (0.0, 0.0, 0.0, 0.0, 0.0)


def _schedule(episode_id: int = 0):
    return generate_episode_schedule(phase="preflight", seed=101, episode_id=episode_id)


def _idle_actions() -> tuple[NodeAction, ...]:
    return tuple(NodeAction.idle() for _ in range(5))


def _p0134_actions(*, fuse: bool = True) -> tuple[NodeAction, ...]:
    path = "p0134"
    return (
        NodeAction(True, None, path, (), False, ZERO_ROLE),
        NodeAction(False, None, None, (path,), False, ZERO_ROLE),
        NodeAction.idle(),
        NodeAction(False, None, None, (path,), False, ZERO_ROLE),
        NodeAction(False, path, None, (), fuse, ZERO_ROLE),
    )


def _path_actions(path: str) -> tuple[NodeAction, ...]:
    source = int(path[1])
    nodes = tuple(int(node) for node in path[1:])
    internal = set(nodes[1:-1])
    actions = tuple(
        NodeAction(
            node == source,
            path if node == 4 else None,
            path if node == source else None,
            (path,) if node in internal else (),
            node == 4,
            ZERO_ROLE,
        )
        for node in range(5)
    )
    return actions


def _step(runtime: G2BEpisodeRuntime, actions: tuple[NodeAction, ...]):
    return runtime.step(
        actions,
        started_us=runtime.current_step * 1_000,
        completed_us=runtime.current_step * 1_000 + 50,
        compute_cycles_by_node=(10, 20, 30, 40, 50),
    )


def test_actor_surface_is_exact_allowlist_and_module_narrows_unsupported_claims() -> None:
    assert tuple(field.name for field in fields(ActorObservation)) == tuple(ACTOR_INPUTS)
    forbidden = {
        "global_fault_label", "failed_node_identity_from_generator", "failed_edge_identity_from_generator",
        "current_ack", "future_ack", "future_sensor_or_target", "global_state", "oracle_route",
        "oracle_schedule", "dynamically_rebuilt_neighbor_list",
    }
    assert forbidden.isdisjoint(field.name for field in fields(ActorObservation))
    assert CRITIC_VIEW_SUPPORTED is False
    assert TASK_RECOVERY_METRICS_SUPPORTED is False


def test_runtime_derives_exact_aligned_initial_history_and_masked_absence() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    observations = runtime.observe()
    assert len(observations) == 5
    for node, observation in enumerate(observations):
        count = len(fixed_neighbors(node))
        assert observation.fixed_neighbor_ids == fixed_neighbors(node)
        assert observation.local_recurrent_state == ZERO_ROLE
        assert observation.prior_received_messages == ((0.0, 0.0),) * count
        assert observation.prior_message_age == (NO_MESSAGE_AGE,) * count
        assert observation.prior_local_tx_outcome == (False,) * count
        assert observation.delayed_ack_t_minus_1_or_older == (False,) * count
        assert tuple(observation.as_dict()) == tuple(ACTOR_INPUTS)


def test_history_and_observation_reject_misalignment_leakage_bool_and_nonfinite() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    history = runtime._history(3)
    attacks = (
        {"node_id": 4},
        {"node_id": True},
        {"step": True},
        {"local_recurrent_state": (0.0,) * 4},
        {"local_recurrent_state": (0.0, 0.0, float("nan"), 0.0, 0.0)},
        {"prior_received_messages": ((0.0, 0.0),)},
        {"prior_message_age": (True, NO_MESSAGE_AGE)},
        {"prior_local_tx_outcome": (False, 0)},
        {"own_previous_executed_action": ("route_path",)},
    )
    for attack in attacks:
        with pytest.raises(ValueError):
            replace(history, **attack)
    observation = runtime.observe()[3]
    with pytest.raises(ValueError, match="masked sensor"):
        replace(observation, local_sensor_mask=False, local_sensor_value=(1.0, 0.0))
    with pytest.raises(ValueError, match="align"):
        replace(observation, prior_message_age=(NO_MESSAGE_AGE,))
    with pytest.raises(ValueError, match="align"):
        replace(observation, prior_local_tx_outcome=list(observation.prior_local_tx_outcome))
    with pytest.raises(ValueError, match="finite"):
        replace(observation, local_clock_phase=(float("inf"), 0.0))
    with pytest.raises(TypeError):
        ActorObservation(**(observation.__dict__ | {"fault_class": "no_fault"}))


def test_history_is_schedule_time_and_recipient_bound_not_actor_injectable() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    history = runtime._history(3)
    with pytest.raises(ValueError, match="different schedule"):
        actor_observation(_schedule(1), step=0, node_id=3, history=history)
    with pytest.raises(ValueError, match="different time or recipient"):
        actor_observation(_schedule(), step=0, node_id=1, history=history)
    _step(runtime, _idle_actions())
    with pytest.raises(ValueError, match="different time"):
        actor_observation(_schedule(), step=1, node_id=3, history=history)


def test_node_action_has_exact_six_heads_and_path_specific_semantics() -> None:
    assert tuple(field.name for field in fields(NodeAction)) == tuple(ACTIONS)
    action = NodeAction(True, "p0134", None, ("p0134",), False, ZERO_ROLE)
    assert action.executed_heads() == ("sense", "query", "relay", "role")
    for attack in (
        {"sense": 1},
        {"query": True},
        {"respond": "dynamic"},
        {"relay": ["p0134"]},
        {"relay": ("p0134", "p0134")},
        {"role": (0.0,) * 4},
        {"role": (0.0, 0.0, 0.0, 0.0, float("nan"))},
    ):
        with pytest.raises(ValueError):
            NodeAction(**(action.__dict__ | attack))


def test_full_query_relay_response_mailbox_ack_and_fuse_are_causal() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    result = _step(runtime, _p0134_actions())
    assert [(frame.flow_kind, frame.path_id) for frame in result.decision.frames] == [
        ("query", "p0134"), ("response", "p0134")
    ]
    assert all(frame.end_to_end_delivered for frame in result.decision.frames)
    assert [hop.action_head for hop in result.decision.frames[0].executed_chain] == [
        "query", "relay", "relay"
    ]
    assert [hop.action_head for hop in result.decision.frames[1].executed_chain] == [
        "respond", "relay", "relay"
    ]
    expected_payload = _schedule().sensor_at(0, 0)[0]
    assert result.fused_payload == expected_payload
    sink = result.next_observations[4]
    neighbor_slot = sink.fixed_neighbor_ids.index(3)
    assert sink.prior_received_messages[neighbor_slot] == expected_payload
    assert sink.prior_message_age[neighbor_slot] == 1
    assert sink.delayed_ack_t_minus_1_or_older[neighbor_slot] is True
    assert sink.own_previous_executed_action == ("query", "fuse", "role")


@pytest.mark.parametrize(("path", "hops"), [("p24", 1), ("p124", 2), ("p0124", 3)])
def test_authoritative_runtime_executes_frozen_h1_h2_h3_paths(path, hops) -> None:
    result = _step(G2BEpisodeRuntime(_schedule()), _path_actions(path))
    assert [frame.flow_kind for frame in result.decision.frames] == ["query", "response"]
    assert all(frame.planned_path_hops == hops for frame in result.decision.frames)
    assert all(frame.end_to_end_delivered for frame in result.decision.frames)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda rows: rows[:1] + (NodeAction.idle(),) + rows[2:],
        lambda rows: rows[:3] + (NodeAction.idle(),) + rows[4:],
        lambda rows: rows[:4] + (replace(rows[4], query="p0124"),),
    ],
)
def test_missing_or_unrelated_action_chain_cannot_create_free_communication(mutator) -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    result = _step(runtime, mutator(_p0134_actions()))
    assert result.decision.frames == ()
    assert all(action.query is None and action.respond is None and not action.relay for action in result.decision.executed_actions)
    assert result.fused_payload is None
    assert runtime.ledger_snapshot().raw.tx_byte_hop == 0


def test_legitimate_query_may_execute_but_unrelated_response_cannot_back_a_frame() -> None:
    actions = _p0134_actions()
    actions = (replace(actions[0], respond="p0124"),) + actions[1:]
    result = _step(G2BEpisodeRuntime(_schedule()), actions)
    assert [frame.flow_kind for frame in result.decision.frames] == ["query"]
    assert result.decision.executed_actions[0].respond is None
    assert result.fused_payload is None


def test_failed_first_edge_is_planned_h3_but_realized_h1_and_has_no_response() -> None:
    runtime = G2BEpisodeRuntime(_schedule(5))
    for _ in range(64):
        _step(runtime, _idle_actions())
    result = _step(runtime, _p0134_actions())
    assert len(result.decision.frames) == 1
    query = result.decision.frames[0]
    assert query.planned_path_hops == 3
    assert query.realized_attempted_hops == 1
    assert query.realized_successful_hops == 0
    assert len(query.attempts) == 3
    assert result.fused_payload is None
    snapshot = runtime.ledger_snapshot()
    assert snapshot.by_realized_attempted_hops[1].tx_byte_hop > 0
    assert snapshot.by_realized_attempted_hops[3].tx_byte_hop == 0


def test_no_fault_counterfactual_shares_only_common_schedules_and_is_immutable() -> None:
    faulted = _schedule(0)
    no_fault = build_no_fault_counterfactual(faulted)
    assert require_recovery_pair(faulted, no_fault) == faulted.common_counterfactual_identity
    np.testing.assert_array_equal(no_fault.source_xy, faulted.source_xy)
    np.testing.assert_array_equal(no_fault.link_uniform, faulted.link_uniform)
    np.testing.assert_array_equal(no_fault.policy_uniform, faulted.policy_uniform)
    np.testing.assert_array_equal(no_fault.sensor_value, faulted.background_sensor_value)
    assert no_fault.fault_schedule_sha256 != faulted.fault_schedule_sha256
    assert no_fault.environment_schedule_sha256 != faulted.environment_schedule_sha256
    with pytest.raises(ValueError, match="persistent fault"):
        build_no_fault_counterfactual(no_fault)
    with pytest.raises(ValueError, match="ordered"):
        require_recovery_pair(no_fault, faulted)
    with pytest.raises(ValueError, match="share"):
        require_recovery_pair(faulted, build_no_fault_counterfactual(_schedule(1)))


def test_method_arms_require_identical_fault_schedule_and_policy_rng() -> None:
    left = _schedule()
    assert require_matched_schedules(left, _schedule()) == left.matched_schedule_identity
    with pytest.raises(ValueError, match="matched"):
        require_matched_schedules(left, build_no_fault_counterfactual(left))
    with pytest.raises(ValueError, match="matched"):
        require_matched_schedules(left, _schedule(1))
    with pytest.raises(ValueError, match="at least"):
        require_matched_schedules()


def test_runtime_step_types_boundaries_and_episode_reset_fail_closed() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    with pytest.raises(ValueError, match="episode boundary"):
        runtime.reset(_schedule(1))
    for actions, kwargs in (
        (_idle_actions()[:-1], {}),
        (_idle_actions(), {"started_us": True}),
        (_idle_actions(), {"completed_us": -1}),
        (_idle_actions(), {"compute_cycles_by_node": (1, 2, 3, 4, False)}),
    ):
        base = dict(started_us=0, completed_us=1, compute_cycles_by_node=(1,) * 5)
        with pytest.raises(ValueError):
            runtime.step(actions, **(base | kwargs))


def test_mailbox_expires_after_exact_ttl_without_dynamic_neighbor_changes() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    result = _step(runtime, _p0134_actions())
    assert result.next_observations[4].prior_message_age[-1] == 1
    for _ in range(MESSAGE_TTL_STEPS):
        result = _step(runtime, _idle_actions())
    sink = result.next_observations[4]
    assert sink.fixed_neighbor_ids == (2, 3)
    assert sink.prior_message_age[-1] == NO_MESSAGE_AGE
    assert sink.prior_received_messages[-1] == (0.0, 0.0)


def test_sensor_dropout_suppresses_payload_and_persists_without_graph_rebuild() -> None:
    runtime = G2BEpisodeRuntime(_schedule(1))
    for _ in range(64):
        _step(runtime, _idle_actions())
    path = "p34"
    actions = list(_idle_actions())
    actions[3] = NodeAction(True, None, path, (), False, ZERO_ROLE)
    actions[4] = NodeAction(False, path, None, (), True, ZERO_ROLE)
    result = _step(runtime, tuple(actions))
    assert [frame.flow_kind for frame in result.decision.frames] == ["query"]
    assert result.fused_payload is None
    assert result.next_observations[3].fixed_neighbor_ids == (1, 4)
    assert result.next_observations[3].local_sensor_mask is False


def test_runtime_resets_history_mailbox_ack_and_roles_only_at_episode_boundary() -> None:
    runtime = G2BEpisodeRuntime(_schedule())
    first = _step(runtime, _p0134_actions())
    assert first.next_observations[4].prior_message_age[-1] == 1
    for _ in range(1, EPISODE_STEPS):
        last = _step(runtime, _idle_actions())
    assert last.next_observations is None
    with pytest.raises(ValueError, match="distinct episode"):
        runtime.reset(_schedule())
    runtime.reset(_schedule(1))
    assert runtime.current_step == 0
    assert runtime.binding == G2BEpisodeRuntime(_schedule(1)).binding
    for observation in runtime.observe():
        assert observation.local_recurrent_state == ZERO_ROLE
        assert all(age == NO_MESSAGE_AGE for age in observation.prior_message_age)
        assert not any(observation.delayed_ack_t_minus_1_or_older)
