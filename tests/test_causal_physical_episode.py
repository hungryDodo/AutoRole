from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json

import numpy as np
import pytest

from autorole.sim.causal_physical_episode import (
    CausalEpisodeSpec,
    CausalPhysicalEpisode,
)
from autorole.sim.episode_types import FastDecision, PowerIntent, ResourceState
from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.persistent_fault_tapes import (
    PersistentFaultSpec,
    generate_persistent_fault_tape,
)
from autorole.sim.persistent_link_tapes import (
    PersistentLinkAvailabilitySpec,
    generate_persistent_link_availability_tape,
)
from autorole.sim.persistent_physical_tasks import (
    SignedMultiEventSpec,
    generate_signed_multi_event_tape,
)
from autorole.sim.persistent_resource_tape import (
    PersistentResourceSpec,
    generate_persistent_resource_tape,
)
from autorole.sim.physical_world import (
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)
from autorole.sim.resource_accounting import ResourceCostModel


def _radio(*, retries: int = 0) -> RadioProfile:
    return RadioProfile(
        bitrate_bps=1_000_000,
        frame_overhead_bytes=2,
        ack_bytes=1,
        propagation_delay_us=0,
        ack_turnaround_us=1,
        retry_backoff_us=5,
        max_retries=retries,
    )


def _loss(probability: float = 0.0) -> BurstLossConfig:
    return BurstLossConfig(
        good_drop_probability=probability,
        bad_drop_probability=probability,
        good_to_bad_probability=0.0,
        bad_to_good_probability=0.0,
    )


def _state(**overrides) -> ResourceState:
    values = {
        "sensing_budget": 16,
        "compute_budget_units": 128,
        "listen_budget_us": 200_000,
        "tx_budget_bytes": 64,
        "relay_budget_logical_byte_hops": 32,
        "max_payload_bytes": 8,
        "max_hops": 3,
    }
    values.update(overrides)
    return ResourceState(**values)


def _world(nodes: int = 4) -> PhysicalWorld:
    return PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=nodes,
        layout_seed=901,
        extent_m=(80.0, 100.0),
        sensing_neighbors=min(3, nodes - 1),
    ))


def _episode(
    *,
    nodes: int = 4,
    chain: bool = False,
    node_fault_probability: float = 0.0,
    states: tuple[ResourceState, ...] | None = None,
    loss_probability: float = 0.0,
    retries: int = 0,
    cadence_steps: int = 8,
    initial_battery_units: int = 64,
    cost_model: ResourceCostModel | None = None,
) -> CausalPhysicalEpisode:
    world = _world(nodes)
    if chain:
        pairs = sorted(
            float(world.pairwise_distances_m[left, right])
            for left in range(nodes)
            for right in range(left + 1, nodes)
        )
        if nodes != 3:
            raise ValueError("the chain fixture requires three nodes")
        max_range = (pairs[1] + pairs[2]) / 2.0
    else:
        max_range = 200.0
    graph = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=903, max_range_m=max_range
    ))
    steps = 32
    task = generate_signed_multi_event_tape(
        world,
        SignedMultiEventSpec(steps=steps, event_seed=907, background_seed=911),
    )
    faults = generate_persistent_fault_tape(
        world,
        PersistentFaultSpec(
            steps=steps,
            fault_seed=919,
            sensor_fault_probability=0.0,
            node_fault_probability=node_fault_probability,
            minimum_duration=2,
            maximum_duration=2,
            recovery_tail_steps=4,
        ),
    )
    links = generate_persistent_link_availability_tape(
        graph,
        PersistentLinkAvailabilitySpec(
            steps=steps,
            fault_seed=929,
            link_fault_probability=0.0,
            minimum_duration=2,
            maximum_duration=2,
            recovery_tail_steps=4,
        ),
    )
    resources = generate_persistent_resource_tape(
        world,
        PersistentResourceSpec(
            steps=steps,
            resource_seed=937,
            cadence_steps=cadence_steps,
            scarcity_probability=0.0,
            minimum_scarce_epochs=1,
            maximum_scarce_epochs=1,
            recovery_tail_epochs=1,
            normal_harvest_units=4,
            scarce_harvest_units=1,
            initial_battery_units=initial_battery_units,
            battery_capacity_units=max(96, initial_battery_units),
        ),
    )
    return CausalPhysicalEpisode(
        world,
        graph,
        task,
        faults,
        links,
        resources,
        states or tuple(_state() for _ in range(nodes)),
        transport_seed=941,
        spec=CausalEpisodeSpec(step_duration_us=100_000, ack_delay_steps=1),
        radio=_radio(retries=retries),
        burst_loss=_loss(loss_probability),
        cost_model=cost_model,
    )


def _awake(*, sense: bool = False, relay: bool = True) -> PowerIntent:
    return PowerIntent(
        sleep=False,
        sense=sense,
        compute_tier="tiny",
        radio_on=True,
        listen_us=20_000,
        relay_ready=relay,
        hop_limit=3,
    )


def _silent(nodes: int) -> tuple[FastDecision, ...]:
    return tuple(FastDecision.silent() for _ in range(nodes))


def _sleep_step(episode: CausalPhysicalEpisode) -> None:
    episode.begin_step()
    episode.commit_power_intents(
        tuple(PowerIntent.sleeping() for _ in range(episode.node_count))
    )
    episode.commit_fast_decisions(_silent(episode.node_count))


def _finish(episode: CausalPhysicalEpisode):
    while episode.phase != "complete":
        _sleep_step(episode)
    return episode.take_evaluator_results()


def _manifest_digest(episode: CausalPhysicalEpisode) -> str:
    payload = json.dumps(
        episode.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_all_node_cuts_hide_truth_and_join_four_ledger_layers() -> None:
    episode = _episode()
    pre = episode.begin_step()
    assert len(pre) == 4
    assert all(row.observation.current_sample_q7 is None for row in pre)
    assert all(row.observation.local_reset for row in pre)

    intents = (_awake(sense=True),) + tuple(
        PowerIntent.sleeping() for _ in range(3)
    )
    post = episode.commit_power_intents(intents)
    assert post[0].observation.current_sample_q7 is not None
    assert all(row.observation.current_sample_q7 is None for row in post[1:])
    receipt = episode.commit_fast_decisions(_silent(4))
    assert asdict(receipt) == {
        "step": 0,
        "next_step": 1,
        "episode_complete": False,
    }
    assert not hasattr(receipt, "batch")
    with pytest.raises(RuntimeError, match="sealed"):
        episode.take_evaluator_results()
    result = _finish(episode)[0]

    assert result.step == receipt.step
    assert result.batch.routes == ()
    assert len(result.node_ledgers) == 4
    assert result.node_ledgers[0].requested_resource.sensing_ops == 1
    assert result.node_ledgers[0].reserved_logical.origin_payload_bytes == 0
    assert result.node_ledgers[0].transport.tx_frame_bytes == 0
    json.dumps(episode.manifest(), allow_nan=False, sort_keys=True)


def test_invalid_late_intent_exposes_no_current_sample_and_invalidates_episode(
    monkeypatch,
) -> None:
    episode = _episode()
    pre = episode.begin_step()
    calls = []
    original = episode._controllers[0].apply_power_intent
    monkeypatch.setattr(
        episode._controllers[0],
        "apply_power_intent",
        lambda *args, **kwargs: (calls.append(1), original(*args, **kwargs))[1],
    )
    invalid = PowerIntent(
        sleep=False,
        radio_on=True,
        listen_us=pre[1].action_mask.max_listen_us + 1,
        hop_limit=1,
    )
    intents = (_awake(sense=True), invalid) + tuple(
        PowerIntent.sleeping() for _ in range(2)
    )
    with pytest.raises(ValueError, match="listen window"):
        episode.commit_power_intents(intents)
    assert calls == []
    assert episode.phase == "invalid"
    episode.reset()
    assert episode.phase == "ready" and episode.step == 0


def test_delivery_and_hop_feedback_are_released_only_next_step() -> None:
    episode = _episode()
    pre = episode.begin_step()
    assert all(not row.observation.messages for row in pre)
    post = episode.commit_power_intents(tuple(_awake(sense=True) for _ in range(4)))
    sample = post[0].observation.current_sample_q7
    assert sample is not None
    decisions = list(_silent(4))
    decisions[0] = FastDecision(
        payload=bytes((sample & 0xFF,)),
        destination=1,
        semantic_slot=4,
        packet_class="task",
        hop_limit=1,
    )
    receipt = episode.commit_fast_decisions(tuple(decisions))
    assert receipt.step == 0

    following = episode.begin_step()
    [message] = following[1].observation.messages
    assert message.packet_step == 0 and message.available_step == 1
    assert message.age_steps == 0 and message.payload_q7 == (sample,)
    assert following[0].observation.hop_feedback
    assert following[0].observation.hop_feedback[0].packet_step == 0
    episode.commit_power_intents(
        tuple(PowerIntent.sleeping() for _ in range(episode.node_count))
    )
    episode.commit_fast_decisions(_silent(episode.node_count))
    first = _finish(episode)[0]
    assert len(first.batch.deliveries) == 1
    assert all(not row.observation.messages for row in first.post_sense)


def test_per_packet_relay_admission_is_capacity_bounded_and_deterministic() -> None:
    relay_state = _state(
        tx_budget_bytes=1,
        relay_budget_logical_byte_hops=1,
        max_payload_bytes=1,
    )
    states = (_state(), _state(), _state())
    episode = _episode(nodes=3, chain=True, states=states)
    paths = {
        (source, destination): episode._transport.fixed_path(source, destination)
        for source in range(3)
        for destination in range(3)
        if source != destination
    }
    (src, dst), path = next(
        (pair, value) for pair, value in paths.items()
        if value is not None and len(value) == 3
    )
    relay = path[1]
    adjusted = list(states)
    adjusted[relay] = relay_state
    episode = _episode(nodes=3, chain=True, states=tuple(adjusted))

    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(3)))
    decisions = list(_silent(3))
    decisions[src] = FastDecision(b"a", dst, 1, "task", 2)
    decisions[dst] = FastDecision(b"b", src, 2, "task", 2)
    episode.commit_fast_decisions(tuple(decisions))
    result = _finish(episode)[0]

    admitted = [route for route in result.batch.routes if relay in route.admitted_relays]
    blocked = [route for route in result.batch.routes if relay not in route.admitted_relays]
    assert len(admitted) == len(blocked) == 1
    assert blocked[0].status == "relay_blocked"
    assert result.reservations[relay].reserved_work.relay_payload_byte_hops == 1
    assert result.batch.logical_work_for(relay).relay_payload_byte_hops <= 1
    assert result.batch.logical_work_for(src).origin_payload_bytes == 1
    assert result.batch.logical_work_for(dst).origin_payload_bytes == 1


def test_retry_work_never_multiplies_logical_credit() -> None:
    episode = _episode(loss_probability=1.0, retries=2)
    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(4)))
    decisions = list(_silent(4))
    decisions[0] = FastDecision(b"z", 1, 7, "task", 1)
    episode.commit_fast_decisions(tuple(decisions))
    result = _finish(episode)[0]

    logical = result.batch.logical_work_for(0)
    physical = result.batch.work_for(0)
    assert logical.origin_payload_bytes == 1
    assert physical.data_tx_attempts == 3
    assert physical.originated_task_payload_byte_hops == 3
    assert result.node_ledgers[0].reserved_logical.origin_payload_bytes == 1


def test_self_addressed_packet_fails_before_transport_and_requires_reset(
    monkeypatch,
) -> None:
    episode = _episode()
    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(4)))
    calls = []
    monkeypatch.setattr(
        episode._transport,
        "execute_batch",
        lambda *args, **kwargs: calls.append(1),
    )
    decisions = list(_silent(4))
    decisions[0] = FastDecision(b"x", 0, 1, "task", 1)
    with pytest.raises(ValueError, match="self-addressed"):
        episode.commit_fast_decisions(tuple(decisions))
    assert calls == [] and episode.phase == "invalid"
    episode.reset()
    _sleep_step(episode)


def test_node_outage_discards_mailbox_and_recovery_emits_local_reset() -> None:
    episode = _episode(nodes=5, node_fault_probability=1.0)
    fault = episode._fault_tape.node_fault
    target = int(np.argwhere(fault)[0, 1])
    outage_start = int(np.flatnonzero(fault[:, target])[0])
    source = next(
        node for node in range(episode.node_count)
        if node != target and not fault[outage_start - 1, node]
    )
    for _ in range(outage_start - 1):
        _sleep_step(episode)

    episode.begin_step()
    episode.commit_power_intents(tuple(_awake() for _ in range(episode.node_count)))
    decisions = list(_silent(episode.node_count))
    decisions[source] = FastDecision(b"q", target, 3, "task", 1)
    delivered_step = episode.step
    episode.commit_fast_decisions(tuple(decisions))

    outage = episode.begin_step()
    assert outage[target].observation.messages == ()
    assert outage[target].observation.hop_feedback == ()
    episode.commit_power_intents(
        tuple(PowerIntent.sleeping() for _ in range(episode.node_count))
    )
    episode.commit_fast_decisions(_silent(episode.node_count))
    while episode.step < episode.steps and fault[episode.step, target]:
        _sleep_step(episode)
    recovered = episode.begin_step()
    assert recovered[target].observation.local_reset is True
    assert recovered[target].observation.messages == ()
    episode.commit_power_intents(
        tuple(PowerIntent.sleeping() for _ in range(episode.node_count))
    )
    episode.commit_fast_decisions(_silent(episode.node_count))
    delivered = _finish(episode)[delivered_step]
    assert delivered.batch.deliveries


def test_tapes_from_another_world_fail_binding_before_runtime() -> None:
    episode = _episode()
    other_world = PhysicalWorld.generate(replace(
        episode.world.spec, layout_seed=episode.world.spec.layout_seed + 1
    ))
    other_task = generate_signed_multi_event_tape(
        other_world,
        replace(episode._task_tape.spec, event_seed=999),
    )
    with pytest.raises(ValueError, match="coordinate hash"):
        CausalPhysicalEpisode(
            episode.world,
            episode.graph,
            other_task,
            episode._fault_tape,
            episode._link_tape,
            episode._resource_tape,
            tuple(_state() for _ in range(episode.node_count)),
            transport_seed=1,
        )
