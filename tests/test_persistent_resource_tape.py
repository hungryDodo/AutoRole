from __future__ import annotations

import json

import numpy as np
import pytest

from autorole.sim.persistent_resource_tape import (
    PersistentResourceSpec,
    generate_persistent_resource_tape,
)
from autorole.sim.physical_world import PhysicalWorld, PhysicalWorldSpec


def _world(nodes: int):
    return PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=nodes,
        layout_seed=8801,
        extent_m=(80.0, 120.0),
        sensing_neighbors=min(4, nodes - 1),
    ))


def _spec(**overrides):
    values = {
        "steps": 64,
        "resource_seed": 8802,
        "cadence_steps": 8,
        "minimum_scarce_epochs": 2,
        "maximum_scarce_epochs": 4,
        "recovery_tail_epochs": 1,
    }
    values.update(overrides)
    return PersistentResourceSpec(**values)


def test_resource_tape_is_deterministic_immutable_and_json_safe() -> None:
    first = generate_persistent_resource_tape(_world(20), _spec())
    second = generate_persistent_resource_tape(_world(20), _spec())

    np.testing.assert_array_equal(first.scarce_epochs, second.scarce_epochs)
    np.testing.assert_array_equal(first.harvest_units, second.harvest_units)
    assert first.tape_sha256 == second.tape_sha256
    with pytest.raises(ValueError, match="read-only"):
        first.harvest_units[0, 0] = 0
    json.dumps(first.manifest(), sort_keys=True, allow_nan=False)


def test_node_streams_are_prefix_stable_across_scale() -> None:
    small = generate_persistent_resource_tape(_world(5), _spec())
    large = generate_persistent_resource_tape(_world(20), _spec())

    np.testing.assert_array_equal(
        small.latent_scarce_epochs, large.latent_scarce_epochs[:, :5]
    )
    np.testing.assert_array_equal(small.harvest_units, large.harvest_units[:, :5])


def test_disabled_twin_keeps_latent_regimes_but_applies_normal_harvest() -> None:
    enabled = generate_persistent_resource_tape(_world(20), _spec(enabled=True))
    disabled = generate_persistent_resource_tape(_world(20), _spec(enabled=False))

    np.testing.assert_array_equal(
        enabled.latent_scarce_epochs, disabled.latent_scarce_epochs
    )
    assert enabled.latent_sha256 == disabled.latent_sha256
    assert not np.any(disabled.scarce_epochs)
    assert np.all(disabled.harvest_units == disabled.spec.normal_harvest_units)
    assert enabled.tape_sha256 != disabled.tape_sha256


def test_every_scarcity_interval_is_persistent_and_has_recovery_tail() -> None:
    tape = generate_persistent_resource_tape(
        _world(50), _spec(scarcity_probability=1.0)
    )
    tail = tape.spec.recovery_tail_epochs
    for node in range(tape.node_count):
        active = np.flatnonzero(tape.scarce_epochs[:, node])
        assert len(active) >= tape.spec.minimum_scarce_epochs
        assert len(active) <= tape.spec.maximum_scarce_epochs
        np.testing.assert_array_equal(np.diff(active), np.ones(len(active) - 1))
        assert active[0] > 0
        assert active[-1] < tape.scarce_epochs.shape[0] - tail


def test_seed_changes_regime_not_world_identity() -> None:
    world = _world(20)
    first = generate_persistent_resource_tape(world, _spec(resource_seed=1))
    second = generate_persistent_resource_tape(world, _spec(resource_seed=2))

    assert first.coordinate_sha256 == second.coordinate_sha256 == world.coordinate_sha256
    assert first.latent_sha256 != second.latent_sha256


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"steps": 65}, "divisible"),
        ({"scarce_harvest_units": 4}, "lower"),
        ({"initial_battery_units": 65}, "capacity"),
        ({"maximum_scarce_epochs": 7}, "leave prefix"),
    ],
)
def test_invalid_resource_specs_fail_closed(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        _spec(**overrides)
