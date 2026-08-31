from __future__ import annotations

import json

import numpy as np
import pytest

from autorole.sim.persistent_fault_tapes import (
    PersistentFaultSpec,
    generate_persistent_fault_tape,
)
from autorole.sim.persistent_link_tapes import (
    PersistentLinkAvailabilitySpec,
    generate_persistent_link_availability_tape,
)
from autorole.sim.persistent_recovery_scoring import (
    RecoveryScoringSpec,
    score_task_quality_recovery,
)
from autorole.sim.physical_world import (
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)


def _tapes(*, enabled: bool = True):
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=4,
        layout_seed=1201,
        extent_m=(60.0, 80.0),
        sensing_neighbors=3,
    ))
    graph = world.radio_graph(RadioGraphSpec(max_range_m=200.0, seed=1203))
    faults = generate_persistent_fault_tape(
        world,
        PersistentFaultSpec(
            steps=20,
            fault_seed=1213,
            enabled=enabled,
            sensor_fault_probability=1.0,
            node_fault_probability=0.0,
            minimum_duration=2,
            maximum_duration=2,
            recovery_tail_steps=5,
        ),
    )
    links = generate_persistent_link_availability_tape(
        graph,
        PersistentLinkAvailabilitySpec(
            steps=20,
            fault_seed=1217,
            enabled=enabled,
            link_fault_probability=1.0,
            minimum_duration=2,
            maximum_duration=2,
            recovery_tail_steps=5,
        ),
    )
    return faults, links


def test_every_fault_interval_is_scored_and_immediate_recovery_is_zero() -> None:
    faults, links = _tapes()
    node_loss = np.ones(faults.sensor_fault.shape, dtype=np.float64)
    global_loss = np.ones(faults.spec.steps, dtype=np.float64)

    result = score_task_quality_recovery(node_loss, global_loss, faults, links)

    expected = int(np.count_nonzero(np.any(faults.sensor_fault, axis=0)))
    expected += links.edge_endpoints.shape[0]
    assert result["interval_count"] == expected
    assert result["censored_count"] == 0
    assert all(row["recovery_delay_steps"] == 0 for row in result["intervals"])
    json.dumps(result, allow_nan=False, sort_keys=True)


def test_unrecovered_intervals_are_retained_with_tail_plus_one() -> None:
    faults, links = _tapes()
    scoring = RecoveryScoringSpec(evaluation_tail_steps=4)
    increasing = np.power(2.0, np.arange(faults.spec.steps, dtype=np.float64))
    node_loss = np.broadcast_to(
        increasing[:, None], faults.sensor_fault.shape
    ).copy()
    global_loss = increasing.copy()

    result = score_task_quality_recovery(
        node_loss, global_loss, faults, links, spec=scoring
    )

    assert result["censored_count"] == result["interval_count"]
    assert all(
        row["recovery_delay_steps"] == scoring.evaluation_tail_steps + 1
        and row["censored"]
        for row in result["intervals"]
    )


def test_disabled_twin_has_explicit_empty_recovery_roster() -> None:
    faults, links = _tapes(enabled=False)
    result = score_task_quality_recovery(
        np.zeros(faults.sensor_fault.shape),
        np.zeros(faults.spec.steps),
        faults,
        links,
    )
    assert result["interval_count"] == 0
    assert result["mean_recovery_delay_steps"] is None


def test_recovery_scoring_fails_on_nonfinite_or_short_tail() -> None:
    faults, links = _tapes()
    node_loss = np.zeros(faults.sensor_fault.shape)
    global_loss = np.zeros(faults.spec.steps)
    node_loss[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        score_task_quality_recovery(node_loss, global_loss, faults, links)
    with pytest.raises(ValueError, match="tail exceeds"):
        score_task_quality_recovery(
            np.zeros(faults.sensor_fault.shape),
            global_loss,
            faults,
            links,
            spec=RecoveryScoringSpec(evaluation_tail_steps=6),
        )
