from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.sim.episode_types import FastDecision, PowerIntent
from autorole.sim.resource_accounting import ResourceCostModel
from test_causal_physical_episode import (
    _awake,
    _episode,
    _finish,
    _manifest_digest,
    _silent,
    _sleep_step,
    _state,
)


def test_combined_power_budget_fails_before_any_current_truth_read(
    monkeypatch,
) -> None:
    episode = _episode(initial_battery_units=4)
    episode.begin_step()
    truth_reads = []
    monkeypatch.setattr(
        "autorole.sim.causal_physical_episode.apply_faulted_sample_q7",
        lambda *args, **kwargs: truth_reads.append(args) or 0,
    )
    costly = PowerIntent(
        sleep=False,
        sense=True,
        compute_tier="tiny",
        radio_on=True,
        listen_us=1_000,
        relay_ready=False,
        hop_limit=1,
    )

    with pytest.raises(ValueError, match="power intent exceeds remaining battery"):
        episode.commit_power_intents(
            (costly,) + tuple(PowerIntent.sleeping() for _ in range(3))
        )
    assert truth_reads == []
    assert episode.phase == "invalid"


def test_reset_cannot_replay_a_current_sample_or_discard_evaluator_rows() -> None:
    episode = _episode()
    episode.begin_step()
    post = episode.commit_power_intents(
        (_awake(sense=True),)
        + tuple(PowerIntent.sleeping() for _ in range(3))
    )
    assert post[0].observation.current_sample_q7 is not None
    with pytest.raises(RuntimeError, match="only after completion or invalidation"):
        episode.reset()
    assert episode.phase == "post_sense" and episode.step == 0

    episode.commit_fast_decisions(_silent(4))
    while episode.phase != "complete":
        _sleep_step(episode)
    with pytest.raises(RuntimeError, match="take evaluator results"):
        episode.reset()
    results = episode.take_evaluator_results()
    assert len(results) == episode.steps
    with pytest.raises(RuntimeError, match="already consumed"):
        episode.take_evaluator_results()
    episode.reset()
    assert episode.phase == "ready" and episode.step == 0


def test_post_transport_failure_makes_episode_terminal_invalid(monkeypatch) -> None:
    episode = _episode()
    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(4)))
    monkeypatch.setattr(
        episode,
        "_cache_deliveries",
        lambda batch: (_ for _ in ()).throw(RuntimeError("cache failed")),
    )
    with pytest.raises(RuntimeError, match="cache failed"):
        episode.commit_fast_decisions(_silent(4))
    assert episode.phase == "invalid"
    with pytest.raises(RuntimeError, match="terminal-invalid"):
        episode.begin_step()
    episode.reset()
    assert episode.phase == "ready"


@pytest.mark.parametrize("unreachable", [False, True])
def test_structurally_valid_unroutable_actions_settle_without_invalidating(
    unreachable: bool,
) -> None:
    episode = _episode(nodes=3, chain=True)
    if unreachable:
        episode._transport._adjacency = tuple(() for _ in range(3))
    paths = {
        (source, destination): episode._transport.fixed_path(source, destination)
        for source in range(3)
        for destination in range(3)
        if source != destination
    }
    if unreachable:
        src, dst, hops = 0, 1, 1
    else:
        (src, dst), path = next(
            (pair, value) for pair, value in paths.items()
            if value is not None and len(value) == 3
        )
        hops = 1
    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(3)))
    decisions = list(_silent(3))
    decisions[src] = FastDecision(b"x", dst, 23, "task", hops)
    episode.commit_fast_decisions(tuple(decisions))
    result = _finish(episode)[0]
    route = result.batch.routes[0]
    assert route.status == ("unreachable" if unreachable else "outside_horizon")
    assert result.batch.logical_work_for(src).origin_payload_bytes == 0
    assert result.reservations[src].reserved_work.origin_payload_bytes == 1


def test_relay_admission_stops_at_first_unavailable_path_node(monkeypatch) -> None:
    states = (
        _state(),
        _state(relay_budget_logical_byte_hops=0),
        _state(),
        _state(),
    )
    episode = _episode(nodes=4, states=states)
    monkeypatch.setattr(
        episode._transport,
        "fixed_path",
        lambda src, dst: (0, 1, 2, 3) if (src, dst) == (0, 3) else (src, dst),
    )
    episode.begin_step()
    episode.commit_power_intents(
        (_awake(), _awake(relay=False), _awake(), _awake())
    )
    decisions = list(_silent(4))
    decisions[0] = FastDecision(b"x", 3, 1, "task", 3)
    episode.commit_fast_decisions(tuple(decisions))
    result = _finish(episode)[0]

    [route] = result.batch.routes
    assert route.admitted_relays == frozenset()
    assert route.status == "relay_blocked"
    assert result.reservations[1].reserved_work.relay_payload_byte_hops == 0
    assert result.reservations[2].reserved_work.relay_payload_byte_hops == 0


def test_relay_per_packet_payload_limit_is_enforced() -> None:
    base = tuple(_state() for _ in range(3))
    probe = _episode(nodes=3, chain=True, states=base)
    (src, dst), path = next(
        ((source, destination), route)
        for source in range(3)
        for destination in range(3)
        if source != destination
        for route in (probe._transport.fixed_path(source, destination),)
        if route is not None and len(route) == 3
    )
    relay = path[1]
    states = list(base)
    states[relay] = _state(max_payload_bytes=1)
    episode = _episode(nodes=3, chain=True, states=tuple(states))
    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(3)))
    decisions = list(_silent(3))
    decisions[src] = FastDecision(b"xx", dst, 9, "task", 2)
    episode.commit_fast_decisions(tuple(decisions))
    result = _finish(episode)[0]

    assert result.batch.routes[0].status == "relay_blocked"
    assert result.reservations[relay].reserved_work.relay_payload_byte_hops == 0


def test_slow_cadence_and_manifest_identity_are_fail_closed() -> None:
    with pytest.raises(ValueError, match="slow cadence"):
        _episode(cadence_steps=4)

    baseline = _manifest_digest(_episode())
    assert baseline == _manifest_digest(_episode())
    variants = {
        _manifest_digest(_episode(states=(
            _state(sensing_budget=15), _state(), _state(), _state()
        ))),
        _manifest_digest(_episode(cost_model=replace(
            ResourceCostModel(), battery_per_sensing_op=3
        ))),
        _manifest_digest(_episode(retries=1)),
        _manifest_digest(_episode(loss_probability=0.1)),
    }
    assert baseline not in variants and len(variants) == 4
    episode = _episode()
    assert not any(hasattr(episode, name) for name in (
        "task_tape", "fault_tape", "link_tape", "resource_tape"
    ))


def test_evaluator_result_rejects_forged_node_and_time_context() -> None:
    result = _finish(_episode())[0]
    forged_observation = replace(
        result.pre_sense[0].observation, node_id=99, step=7
    )
    forged_context = replace(
        result.pre_sense[0], observation=forged_observation
    )
    forged_resource = replace(
        result.resources[0], pre_sense=forged_observation
    )

    with pytest.raises(ValueError, match="canonically node/time ordered"):
        replace(
            result,
            pre_sense=(forged_context,) + result.pre_sense[1:],
            resources=(forged_resource,) + result.resources[1:],
        )


def test_evaluator_result_rejects_forged_reservation_work() -> None:
    result = _finish(_episode())[0]
    reservation = result.reservations[0]
    forged = replace(
        reservation,
        reserved_work=replace(
            reservation.reserved_work, origin_payload_bytes=1
        ),
    )

    with pytest.raises(ValueError, match="reservations are not canonically"):
        replace(result, reservations=(forged,) + result.reservations[1:])
