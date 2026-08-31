from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.sim.episode_types import FaultState as EpisodeFaultState
from autorole.sim.persistent_fault_tapes import (
    AppliedFaultState,
    PersistentFaultSpec,
    apply_faulted_sample_q7,
    episode_fault_state_at,
    fault_state_at,
    generate_persistent_fault_tape,
)
from autorole.sim.physical_world import PhysicalWorld, PhysicalWorldSpec


def _world(nodes: int) -> PhysicalWorld:
    return PhysicalWorld.generate(
        PhysicalWorldSpec(
            node_count=nodes,
            layout_seed=71,
            extent_m=(80.0, 120.0),
            sensing_neighbors=min(4, nodes - 1),
        )
    )


def test_sensor_bias_is_clipped_and_only_node_outage_closes_episode_gates() -> None:
    world = _world(40)
    sensor_tape = generate_persistent_fault_tape(
        world,
        PersistentFaultSpec(
            steps=24,
            fault_seed=1201,
            sensor_fault_probability=1.0,
            node_fault_probability=0.0,
            maximum_duration=8,
        ),
    )
    positive = np.argwhere(sensor_tape.sensor_bias_q7 > 0)
    negative = np.argwhere(sensor_tape.sensor_bias_q7 < 0)
    assert positive.size and negative.size
    positive_step, positive_node = (int(value) for value in positive[0])
    negative_step, negative_node = (int(value) for value in negative[0])

    assert apply_faulted_sample_q7(
        np.int8(127), positive_step, positive_node, sensor_tape
    ) == 127
    assert apply_faulted_sample_q7(
        np.int8(-127), negative_step, negative_node, sensor_tape
    ) == -127
    assert apply_faulted_sample_q7(
        0, positive_step, positive_node, sensor_tape
    ) == sensor_tape.spec.sensor_bias_q7
    assert apply_faulted_sample_q7(
        0, negative_step, negative_node, sensor_tape
    ) == -sensor_tape.spec.sensor_bias_q7
    sensor_state = fault_state_at(positive_step, positive_node, sensor_tape)
    assert isinstance(sensor_state, AppliedFaultState)
    assert sensor_state.sample_available and sensor_state.sensor_fault
    assert not sensor_state.node_outage
    assert sensor_state.sensor_bias_q7 == sensor_tape.spec.sensor_bias_q7
    sensor_episode_state = episode_fault_state_at(
        positive_step, positive_node, sensor_tape
    )
    assert isinstance(sensor_episode_state, EpisodeFaultState)
    assert sensor_episode_state == EpisodeFaultState()
    assert sensor_tape.manifest()["sensor_fault_semantics"] == (
        "signed_q7_bias_int16_add_clip_-127_127"
    )

    node_tape = generate_persistent_fault_tape(
        world,
        PersistentFaultSpec(
            steps=24,
            fault_seed=1202,
            sensor_fault_probability=0.0,
            node_fault_probability=1.0,
            maximum_duration=8,
        ),
    )
    outage_step, outage_node = (
        int(value) for value in np.argwhere(node_tape.node_fault)[0]
    )
    outage_state = fault_state_at(outage_step, outage_node, node_tape)
    assert not outage_state.sample_available
    assert outage_state.node_outage
    assert not outage_state.sensor_fault
    assert outage_state.sensor_bias_q7 == 0
    outage_episode_state = episode_fault_state_at(
        outage_step, outage_node, node_tape
    )
    assert outage_episode_state == EpisodeFaultState.node_outage()
    assert not any(
        (
            outage_episode_state.node_available,
            outage_episode_state.sensor_available,
            outage_episode_state.compute_available,
            outage_episode_state.radio_available,
        )
    )


def test_sensor_and_node_intervals_end_before_frozen_recovery_tail() -> None:
    spec = PersistentFaultSpec(
        steps=26,
        fault_seed=1251,
        sensor_fault_probability=1.0,
        node_fault_probability=1.0,
        minimum_duration=3,
        maximum_duration=8,
        recovery_tail_steps=5,
    )
    tape = generate_persistent_fault_tape(_world(8), spec)

    for faults in (tape.latent_sensor_fault, tape.latent_node_fault):
        assert not np.any(faults[-spec.recovery_tail_steps :])
        for node in range(faults.shape[1]):
            active = np.flatnonzero(faults[:, node])
            assert spec.minimum_duration <= active.size <= spec.maximum_duration
            assert active[0] >= 1
            assert np.all(np.diff(active) == 1)
            recovery_start = int(active[-1]) + 1
            recovery_stop = recovery_start + spec.recovery_tail_steps
            assert recovery_stop <= spec.steps
            assert not np.any(faults[recovery_start:recovery_stop, node])
    assert not np.any(tape.latent_sensor_bias_q7[-spec.recovery_tail_steps :])

    invalid_node_fault = tape.latent_node_fault.copy()
    invalid_node_fault[-1, 0] = True
    with pytest.raises(ValueError, match="recovery tail"):
        replace(tape, latent_node_fault=invalid_node_fault)
