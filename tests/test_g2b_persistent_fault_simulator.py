"""Generator, fault, topology, and reproducibility attacks for G2b."""

from dataclasses import replace
from hashlib import sha256
import struct

import numpy as np
import pytest

from autorole.experiment.g2b_persistent_fault_contract import derive_stream_seed
from autorole.experiment.g2b_persistent_fault_simulator import (
    CANONICAL_EDGES,
    CONTRACT_ID,
    EPISODE_STEPS,
    FAULT_ONSET_STEP,
    NODE_POSITIONS,
    PATH_IDS,
    ROUTE_TABLE_SHA256,
    compute_sensor_values,
    fixed_neighbors,
    generate_episode_schedule,
    path_edges,
    path_nodes,
    reflect_coordinate,
)


def test_known_stream_seed_and_schedule_vectors() -> None:
    expected_payload = (
        CONTRACT_ID.encode()
        + b"\0"
        + struct.pack("<QQ", 101, 0)
        + b"\0fault"
    )
    expected_seed = int.from_bytes(sha256(expected_payload).digest()[:8], "little")
    assert expected_seed == 7104157782716136941
    assert derive_stream_seed(CONTRACT_ID, "preflight", 101, 0, "fault") == expected_seed

    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    assert schedule.scene_schedule_sha256 == (
        "e2f7b822b2e3e9040fcfac73b3cb84abb8db11f7063b259df8389061b4b76b40"
    )
    assert schedule.link_schedule_sha256 == (
        "6845c6b128227145ca496f06643de53205a7e55a81a53a35b2d5f52f106ef5c9"
    )
    assert schedule.environment_schedule_sha256 == (
        "87cb21d6079f6468856964c591e93d5052759674af14c0c31700335d5f263d14"
    )
    np.testing.assert_array_equal(
        schedule.source_xy[0], [0.5974519987451828, 0.06542065482179216]
    )
    assert schedule.source_heading[0] == -2.240450150540197
    assert schedule.fault.fault_class == "persistent_link_impairment"
    assert schedule.fault.target_edge == (1, 3)


def test_repeated_generation_is_array_exact_readonly_and_stream_disjoint() -> None:
    first = generate_episode_schedule(phase="formal", seed=7, episode_id=0)
    second = generate_episode_schedule(phase="formal", seed=7, episode_id=0)
    assert first.stream_seeds == second.stream_seeds
    assert len({value for _, value in first.stream_seeds}) == 6
    assert first.matched_schedule_identity == second.matched_schedule_identity
    for name in (
        "source_xy",
        "source_heading",
        "true_sensor_value",
        "sensor_value",
        "sensor_mask",
        "link_uniform",
        "policy_uniform",
    ):
        left, right = getattr(first, name), getattr(second, name)
        np.testing.assert_array_equal(left, right)
        assert left.flags.writeable is False
        with pytest.raises(ValueError):
            left.flat[0] = 0
        with pytest.raises(ValueError):
            left.setflags(write=True)

    different = generate_episode_schedule(phase="formal", seed=7, episode_id=1)
    assert different.environment_schedule_sha256 != first.environment_schedule_sha256
    assert different.policy_schedule_sha256 != first.policy_schedule_sha256


@pytest.mark.parametrize(
    ("phase", "seed", "episode"),
    [
        ("preflight", 7, 0),
        ("formal", 101, 0),
        ("formal", 7, -1),
        ("formal", 7, 640),
        ("preflight", 101, 32),
        ("bad", 7, 0),
        ("formal", True, 0),
        ("formal", 7, False),
    ],
)
def test_phase_seed_episode_boundaries_fail_closed(phase, seed, episode) -> None:
    with pytest.raises(ValueError):
        generate_episode_schedule(phase=phase, seed=seed, episode_id=episode)


def test_sensor_fault_is_persistent_but_other_nodes_keep_background_masks() -> None:
    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=1)
    assert schedule.fault.fault_class == "persistent_sensor_dropout"
    assert schedule.fault.target_node == 3
    assert schedule.sensor_mask[:FAULT_ONSET_STEP, 3].any()
    assert not schedule.sensor_mask[FAULT_ONSET_STEP:, 3].any()
    assert np.count_nonzero(schedule.sensor_value[FAULT_ONSET_STEP:, 3]) == 0
    assert schedule.sensor_mask[FAULT_ONSET_STEP:, 2].any()


def test_link_fault_is_persistent_and_does_not_change_graph_or_paths() -> None:
    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    assert schedule.fault.target_edge == (1, 3)
    assert schedule.delivery_probability(FAULT_ONSET_STEP - 1, (3, 1)) == 0.98
    assert schedule.delivery_probability(FAULT_ONSET_STEP, (1, 3)) == 0.20
    assert schedule.delivery_probability(EPISODE_STEPS - 1, (3, 1)) == 0.20
    assert schedule.delivery_probability(FAULT_ONSET_STEP, (2, 4)) == 0.98
    assert CANONICAL_EDGES == ((0, 1), (1, 2), (2, 4), (1, 3), (3, 4))
    assert fixed_neighbors(1) == (0, 2, 3)
    assert fixed_neighbors(3) == (1, 4)
    assert PATH_IDS == ("p4", "p24", "p34", "p124", "p134", "p0124", "p0134")
    assert ROUTE_TABLE_SHA256 == schedule.route_table_sha256


def test_h0_through_h3_paths_are_frozen_and_reverse_only_changes_direction() -> None:
    assert path_nodes("p4") == (4,)
    assert path_edges("p4") == ()
    assert path_edges("p24") == ((2, 4),)
    assert path_edges("p124") == ((1, 2), (2, 4))
    assert path_edges("p0124") == ((0, 1), (1, 2), (2, 4))
    assert path_edges("p0124", reverse=True) == ((4, 2), (2, 1), (1, 0))
    with pytest.raises(ValueError, match="frozen path"):
        path_nodes("dynamic-route")
    with pytest.raises(ValueError, match="registered"):
        generate_episode_schedule(
            phase="preflight", seed=101, episode_id=0
        ).delivery_probability(64, (0, 4))


def test_reflection_handles_repeated_overshoot_and_exact_corners() -> None:
    assert reflect_coordinate(0.5, 4.75) == pytest.approx((0.75, -4.75))
    assert reflect_coordinate(0.5, -4.75) == pytest.approx((0.25, 4.75))
    assert reflect_coordinate(1.0, 1.0) == pytest.approx((0.0, 1.0))
    assert reflect_coordinate(0.0, -1.0) == pytest.approx((1.0, -1.0))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        reflect_coordinate(1.01, 0.0)
    with pytest.raises(ValueError, match="finite"):
        reflect_coordinate(0.5, float("inf"))


def test_sensor_geometry_is_node_permutation_equivariant() -> None:
    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    zero_noise = np.zeros((EPISODE_STEPS, 5, 2), dtype=np.float64)
    full_mask = np.ones((EPISODE_STEPS, 5), dtype=np.bool_)
    original = compute_sensor_values(
        schedule.source_xy, np.asarray(NODE_POSITIONS, dtype=np.float64), zero_noise, full_mask
    )
    permutation = np.array([4, 1, 3, 0, 2])
    node_positions = np.asarray(NODE_POSITIONS, dtype=np.float64)
    permuted = compute_sensor_values(
        schedule.source_xy,
        node_positions[permutation],
        zero_noise[:, permutation],
        full_mask[:, permutation],
    )
    np.testing.assert_array_equal(permuted[0], original[0][:, permutation])
    np.testing.assert_array_equal(permuted[1], original[1][:, permutation])


def test_sensor_input_types_shapes_and_nonfinite_values_fail_closed() -> None:
    source = np.zeros((2, 2), dtype=np.float64)
    nodes = np.zeros((5, 2), dtype=np.float64)
    noise = np.zeros((2, 5, 2), dtype=np.float64)
    mask = np.ones((2, 5), dtype=np.bool_)
    attacks = [
        (source.astype(np.float32), nodes, noise, mask),
        (source, nodes[:, :1], noise, mask),
        (source, nodes, noise[:, :, :1], mask),
        (source, nodes, noise, mask.astype(np.int8)),
        (np.full_like(source, np.nan), nodes, noise, mask),
    ]
    for args in attacks:
        with pytest.raises(ValueError):
            compute_sensor_values(*args)


def test_schedule_hashes_reject_array_fault_and_route_relabeling() -> None:
    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    tampered = schedule.sensor_value.copy()
    tampered[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="persistent fault schedule"):
        replace(schedule, sensor_value=tampered)
    with pytest.raises(ValueError, match="hash mismatch"):
        replace(schedule, route_table_sha256="0" * 64)
    with pytest.raises(ValueError, match="hash mismatch"):
        replace(schedule, graph_sha256="0" * 64)
    with pytest.raises(ValueError, match="hash mismatch"):
        replace(schedule, environment_schedule_sha256="f" * 64)
    with pytest.raises(ValueError, match="stream seed"):
        replace(schedule, stream_seeds=schedule.stream_seeds[:-1])
    changed_truth = schedule.true_sensor_value.copy()
    changed_truth[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="hash mismatch"):
        replace(schedule, true_sensor_value=changed_truth)
    with pytest.raises(ValueError, match="dtype"):
        replace(schedule, source_xy=schedule.source_xy.astype(np.float32))
    with pytest.raises(ValueError, match="dtype"):
        replace(schedule, sensor_mask=schedule.sensor_mask.astype(np.int8))
