from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
import hashlib
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest

from autorole.graph.topology import Topology
from autorole.sim import causal_mesh
from autorole.sim.causal_field_benchmark import CausalFieldConfig, run_causal_field_benchmark
from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.event_network import DetailedEventNetworkBackend, NetworkScenario
from autorole.sim.physical_causal_field import (
    PhysicalCausalFieldConfig,
    run_physical_causal_field_benchmark,
)
from autorole.sim.physical_world import (
    PhysicalFieldSpec,
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)


ROOT = Path(__file__).resolve().parents[1]


def _world(nodes: int, *, layout_seed: int = 71) -> PhysicalWorld:
    return PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=nodes,
        layout_seed=layout_seed,
        extent_m=(80.0, 120.0),
        sensing_neighbors=min(4, nodes - 1),
    ))


def test_shared_nodes_keep_positions_and_complete_field_across_scale() -> None:
    small = _world(5)
    reference = small.field_trajectory(PhysicalFieldSpec(steps=9, task_seed=313))

    for nodes in (10, 20, 50, 100, 200):
        larger = _world(nodes)
        field = larger.field_trajectory(PhysicalFieldSpec(steps=9, task_seed=313))
        np.testing.assert_array_equal(larger.positions_m[:5], small.positions_m)
        np.testing.assert_array_equal(
            larger.positions_normalized[:5], small.positions_normalized
        )
        np.testing.assert_array_equal(field.centers_normalized, reference.centers_normalized)
        np.testing.assert_array_equal(field.centers_m, reference.centers_m)
        np.testing.assert_array_equal(field.amplitudes, reference.amplitudes)
        np.testing.assert_array_equal(field.backgrounds[:, :5], reference.backgrounds)
        np.testing.assert_array_equal(field.values_q7[:, :5], reference.values_q7)


def test_radio_intervention_cannot_relocate_nodes_or_change_field() -> None:
    world = _world(20)
    field_before = world.field_trajectory(PhysicalFieldSpec(steps=8, task_seed=919))
    tree = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=1, max_range_m=50.0
    ))
    dense = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=2, max_range_m=100.0
    ))
    field_after = world.field_trajectory(PhysicalFieldSpec(steps=8, task_seed=919))

    assert tree.graph_sha256 != dense.graph_sha256
    assert not np.array_equal(tree.topology.neighbors, dense.topology.neighbors)
    np.testing.assert_array_equal(field_before.values_q7, field_after.values_q7)
    np.testing.assert_array_equal(field_before.centers_m, field_after.centers_m)
    assert field_before.field_sha256 == field_after.field_sha256
    assert tree.coordinate_sha256 == dense.coordinate_sha256 == world.coordinate_sha256


def test_field_sampling_is_query_order_and_other_node_time_independent() -> None:
    field = _world(10).field_trajectory(PhysicalFieldSpec(steps=7, task_seed=41))
    nodes = tuple(range(10))
    base_steps = [2] * 10
    base = field.sample(nodes, base_steps)
    permuted_nodes = tuple(reversed(nodes))
    permuted = field.sample(permuted_nodes, reversed(base_steps))[::-1]
    changed_steps = base_steps.copy()
    changed_steps[4] = 5
    changed = field.sample(nodes, changed_steps)

    np.testing.assert_array_equal(permuted, base)
    np.testing.assert_array_equal(changed[:4], base[:4])
    np.testing.assert_array_equal(changed[5:], base[5:])


def test_sensing_and_radio_distances_use_the_same_metres() -> None:
    world = _world(12)
    graph = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=17, max_range_m=60.0
    ))

    for receiver in range(world.spec.node_count):
        for slot, source_value in enumerate(world.sensing_topology.neighbors[receiver]):
            source = int(source_value)
            distance = np.linalg.norm(world.positions_m[source] - world.positions_m[receiver])
            assert world.sensing_topology.distances[receiver, slot] == pytest.approx(distance)
    for source, receiver, stored in graph.directed_link_distances_m:
        distance = np.linalg.norm(world.positions_m[source] - world.positions_m[receiver])
        assert stored == pytest.approx(distance)

    scenario = NetworkScenario.from_physical_radio_graph(graph)
    scenario.validate()
    assert scenario.coordinate_sha256 == world.coordinate_sha256
    assert scenario.directed_link_distances_m == graph.directed_link_distances_m
    first_hash = DetailedEventNetworkBackend(scenario).scenario_hash
    foreign_world = _world(12, layout_seed=72)
    foreign_graph = foreign_world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=17, max_range_m=60.0
    ))
    foreign = NetworkScenario.from_physical_radio_graph(
        foreign_graph,
    )
    assert DetailedEventNetworkBackend(foreign).scenario_hash != first_hash


def test_physical_arrays_are_read_only_and_manifest_is_strict_json() -> None:
    world = _world(5)
    field = world.field_trajectory(PhysicalFieldSpec(steps=4, task_seed=3))
    graph = world.radio_graph(RadioGraphSpec(kind="geometric_radius", seed=4))

    with pytest.raises(ValueError, match="read-only"):
        world.positions_m[0, 0] = 1.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        world.positions_m.setflags(write=True)
    with pytest.raises(ValueError, match="read-only"):
        graph.topology.neighbors[0, 0] = 2
    with pytest.raises(FrozenInstanceError):
        graph.topology.neighbors = np.zeros((5, 1), dtype=np.int32)
    with pytest.raises(ValueError, match="read-only"):
        field.values_q7[0, 0] = 1
    json.dumps(
        {"world": world.manifest(), "field": field.manifest(), "radio": graph.manifest()},
        allow_nan=False,
    )


def test_exact_topology_injection_never_calls_named_builder(monkeypatch) -> None:
    world = _world(5)
    graph = world.radio_graph(RadioGraphSpec(kind="geometric_radius", seed=8))

    def fail_named_builder(*args, **kwargs):
        raise AssertionError("named topology must not be regenerated")

    monkeypatch.setattr(causal_mesh, "named_topology", fail_named_builder)
    simulator = CausalMeshSimulator(
        node_count=5,
        topology=None,
        physical_radio_graph=graph,
    )
    source, destination, _ = graph.directed_link_distances_m[0]
    route = simulator.route_payload(source, destination, payload_bytes=1, horizon=1)

    assert route.status == "delivered"
    assert route.path == (source, destination)
    assert simulator.scenario.directed_link_distances_m == graph.directed_link_distances_m
    assert simulator.scenario.coordinate_sha256 == world.coordinate_sha256


def test_exact_topology_rejects_asymmetry_and_foreign_size() -> None:
    asymmetric = Topology(
        neighbors=np.asarray([[1], [-1]], dtype=np.int32),
        distances=np.asarray([[1.0], [np.inf]], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="symmetric"):
        CausalMeshSimulator(node_count=2, topology=None, exact_topology=asymmetric)
    world = _world(5)
    graph = world.radio_graph(RadioGraphSpec(kind="geometric_radius", seed=9))
    with pytest.raises(ValueError, match="node count"):
        CausalMeshSimulator(node_count=6, topology=None, exact_topology=graph.topology)


def test_generic_exact_topology_cannot_claim_physical_distance_provenance() -> None:
    world = _world(5)
    graph = world.radio_graph(RadioGraphSpec(kind="geometric_radius", seed=10))
    simulator = CausalMeshSimulator(
        node_count=5, topology=None, exact_topology=graph.topology
    )

    assert simulator.scenario.coordinate_sha256 is None
    assert simulator.scenario.directed_link_distances_m == ()


def test_sensing_k_does_not_change_coordinate_or_field_identity() -> None:
    low_k = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=10, layout_seed=33, extent_m=(80.0, 120.0), sensing_neighbors=2
    ))
    high_k = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=10, layout_seed=33, extent_m=(80.0, 120.0), sensing_neighbors=4
    ))
    low_field = low_k.field_trajectory(PhysicalFieldSpec(steps=5, task_seed=34))
    high_field = high_k.field_trajectory(PhysicalFieldSpec(steps=5, task_seed=34))

    np.testing.assert_array_equal(low_k.positions_m, high_k.positions_m)
    np.testing.assert_array_equal(low_field.values_q7, high_field.values_q7)
    assert low_k.coordinate_sha256 == high_k.coordinate_sha256
    assert low_field.field_sha256 == high_field.field_sha256
    assert low_k.sensing_graph_sha256 != high_k.sensing_graph_sha256


def test_radio_edges_for_existing_nodes_are_monotone_across_scale() -> None:
    small = _world(5).radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=81, max_range_m=60.0
    ))
    large = _world(20).radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=81, max_range_m=60.0
    ))
    small_edges = {(source, destination) for source, destination, _
                   in small.directed_link_distances_m}
    common_large = {(source, destination) for source, destination, _
                    in large.directed_link_distances_m if source < 5 and destination < 5}

    assert common_large == small_edges


def test_mutable_input_and_large_velocity_cannot_break_world_identity_or_bounds() -> None:
    extent = [80.0, 120.0]
    spec = PhysicalWorldSpec(
        node_count=5, layout_seed=91, extent_m=extent, sensing_neighbors=4
    )
    world = PhysicalWorld.generate(spec)
    before = world.manifest()
    extent[0] = 999.0
    field = world.field_trajectory(PhysicalFieldSpec(
        steps=5,
        task_seed=92,
        velocity_std=0.8,
        velocity_noise_std=0.8,
        maximum_speed=0.8,
    ))

    assert world.manifest() == before
    assert world.spec.extent_m == (80.0, 120.0)
    assert np.all(field.centers_normalized >= field.spec.boundary_low)
    assert np.all(field.centers_normalized <= field.spec.boundary_high)
    with pytest.raises(ValueError, match="velocity scales"):
        PhysicalFieldSpec(
            steps=2, task_seed=93, velocity_std=1e308,
            velocity_noise_std=0.1, maximum_speed=0.1,
        )
    with pytest.raises(ValueError, match="normalized field scales"):
        PhysicalFieldSpec(
            steps=2, task_seed=93, background_initial_std=1e308,
        )
    with pytest.raises(ValueError, match="normalized field scales"):
        PhysicalFieldSpec(steps=2, task_seed=93, field_sigma=1e308)


def test_large_finite_extent_has_finite_stable_distances() -> None:
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=5,
        layout_seed=94,
        extent_m=(1e308, 1e308),
        sensing_neighbors=4,
    ))

    assert np.all(np.isfinite(world.positions_m))
    assert np.all(np.isfinite(world.pairwise_distances_m))
    assert np.all(np.isfinite(world.sensing_topology.distances))


def test_radius_graph_hash_ignores_inert_generator_parameters() -> None:
    world = _world(10)
    first = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=1, max_range_m=60.0,
        link_retention_probability=0.1,
    ))
    second = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=999, max_range_m=60.0,
        link_retention_probability=0.9,
    ))

    np.testing.assert_array_equal(first.topology.neighbors, second.topology.neighbors)
    np.testing.assert_array_equal(first.topology.distances, second.topology.distances)
    assert first.graph_sha256 == second.graph_sha256


def test_public_v2_config_canonicalizes_world_values() -> None:
    config = PhysicalCausalFieldConfig(
        node_count=5,
        extent_m=["80", "120"],
        radio_max_range_m=np.float64(60),
        radio_link_retention_probability=np.float64(0.85),
    )

    assert config.extent_m == (80.0, 120.0)
    assert config.radio_max_range_m == 60.0
    assert config.radio_link_retention_probability == 0.85


def test_repository_state_capture_rejects_a_head_race(monkeypatch) -> None:
    namespace = runpy.run_path(str(
        ROOT / "scripts/sim/run_physical_causal_field_benchmark.py"
    ))
    repository_state = namespace["_repository_state"]
    commits = iter(("before", "after"))
    monkeypatch.setitem(repository_state.__globals__, "_git_commit", lambda: next(commits))
    monkeypatch.setitem(repository_state.__globals__, "_worktree_status", lambda: "")

    with pytest.raises(RuntimeError, match="HEAD changed"):
        repository_state()


def test_coordinate_hash_is_canonical_hex_in_network_scenario() -> None:
    world = _world(5)
    graph = world.radio_graph(RadioGraphSpec(kind="geometric_radius", seed=93))
    canonical = NetworkScenario.from_physical_radio_graph(graph)
    uppercase = NetworkScenario(
        node_count=5,
        directed_links=canonical.directed_links,
        directed_link_distances_m=canonical.directed_link_distances_m,
        coordinate_sha256=world.coordinate_sha256.upper(),
    )

    assert uppercase.coordinate_sha256 == world.coordinate_sha256
    assert DetailedEventNetworkBackend(uppercase).scenario_hash == (
        DetailedEventNetworkBackend(canonical).scenario_hash
    )
    with pytest.raises(ValueError, match="hexadecimal SHA-256"):
        NetworkScenario(
            node_count=5,
            directed_links=canonical.directed_links,
            directed_link_distances_m=canonical.directed_link_distances_m,
            coordinate_sha256="00 " * 32,
        )


@pytest.mark.parametrize("horizon", [0, 1, 2, 3, "adaptive"])
def test_v2_selected_routes_are_legal_at_every_horizon(horizon) -> None:
    result = run_physical_causal_field_benchmark(
        PhysicalCausalFieldConfig(
            node_count=5,
            steps=6,
            horizon=horizon,
            radio_graph_kind="geometric_radius",
            radio_max_range_m=1000.0,
            drop_probability=0.0,
            max_retries=0,
        ),
        policies=("periodic",),
    )

    row = result["raw"]["periodic"]
    assert all(status != "outside_horizon" for statuses in row["route_statuses"]
               for status in statuses)
    assert row["coordinate_sha256"] == result["physical_world"]["coordinate_sha256"]
    assert row["network_scenario_hash"] == result["network_scenario_hash"]


def test_v2_all_arms_share_world_field_radio_and_scenario() -> None:
    result = run_physical_causal_field_benchmark(PhysicalCausalFieldConfig(
        node_count=5,
        steps=5,
        horizon=2,
        radio_max_range_m=1000.0,
        drop_probability=0.0,
        max_retries=0,
    ))

    assert result["schema"] == "autorole.physical-causal-field.exploration.v2"
    assert result["physical_semantics"] == "shared_world_v1"
    assert result["field"]["field_sha256"]
    assert result["radio_graph"]["coordinate_sha256"] == (
        result["physical_world"]["coordinate_sha256"]
    )
    assert {row["coordinate_sha256"] for row in result["raw"].values()} == {
        result["physical_world"]["coordinate_sha256"]
    }
    assert {row["network_scenario_hash"] for row in result["raw"].values()} == {
        result["network_scenario_hash"]
    }
    json.dumps(result, allow_nan=False)


def test_legacy_v1_remains_explicit_and_has_no_physical_provenance_fields() -> None:
    result = run_causal_field_benchmark(CausalFieldConfig(
        node_count=5,
        steps=4,
        horizon=2,
        topology="ring",
        seed=101,
        drop_probability=0.0,
        max_retries=0,
    ), policies=("periodic",))

    assert result["schema"] == "autorole.scalable-causal-field.exploration.v1"
    assert "physical_world" not in result
    assert "coordinate_sha256" not in result["raw"]["periodic"]


def test_legacy_v1_full_result_golden_digest_is_unchanged() -> None:
    result = run_causal_field_benchmark(CausalFieldConfig(
        node_count=5,
        steps=8,
        horizon=2,
        topology="ring",
        seed=101,
        drop_probability=0.0,
        max_retries=1,
    ))
    payload = json.dumps(
        result, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")

    assert hashlib.sha256(payload).hexdigest() == (
        "cb335587584f09194629724f11c0d53687600266e4818bbc6b43f4c160bf05bc"
    )


def test_v2_runner_dry_run_constructs_world_and_checks_cross_n_prefix() -> None:
    completed = subprocess.run([
        sys.executable,
        str(ROOT / "scripts/sim/run_physical_causal_field_benchmark.py"),
        "--nodes", "5", "10",
        "--hops", "1",
        "--steps", "4",
        "--dry-run",
    ], cwd=ROOT, check=True, capture_output=True, text=True)
    plan = json.loads(completed.stdout)

    assert plan["dry_run"] is True
    assert plan["scientific_run"] is False
    assert len(plan["readiness"]) == 2
    assert plan["readiness"][1]["cross_n_prefix_verified"] is True


def test_v2_runner_actual_smoke_writes_strict_json_once(tmp_path: Path) -> None:
    output = tmp_path / "physical-smoke.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/sim/run_physical_causal_field_benchmark.py"),
        "--nodes", "5",
        "--hops", "1",
        "--policies", "periodic",
        "--steps", "4",
        "--drop-probability", "0",
        "--max-retries", "0",
        "--engineering-smoke",
        "--output-json", str(output),
    ]
    completed = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    )
    summary = json.loads(completed.stdout)
    retained = json.loads(output.read_text(encoding="utf-8"))

    assert summary["runs"] == 1
    assert retained["schema"] == "autorole.physical-causal-field.exploration-matrix.v2"
    assert retained["runs"][0]["physical_semantics"] == "shared_world_v1"
    assert retained["repository_state_verified_unchanged"] is True
    duplicate = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert duplicate.returncode != 0
    assert "refusing to overwrite" in duplicate.stderr
