from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_spatial_sketch_topology import (
    RootedPhysicalTree,
    build_rooted_tree,
    rooted_tree_sha256,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    load_spatial_sketch_contract,
)
from autorole.sim.physical_world import (
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_step_end_spatial_sketch_train_v1.json"


def _complete_graph(nodes: int = 6):
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=nodes,
        layout_seed=9101,
        sensing_neighbors=min(3, nodes - 1),
    ))
    return world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=9103, max_range_m=1_000.0,
    ))


def _sparse_depth_four_graph():
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=10,
        layout_seed=19,
        sensing_neighbors=4,
    ))
    return world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=0, max_range_m=26.0,
    ))


def test_tree_is_hash_stable_acyclic_and_every_edge_is_one_physical_hop() -> None:
    graph = _complete_graph()
    first = build_rooted_tree(graph, root_node=0, max_depth=3)
    second = build_rooted_tree(graph, root_node=0, max_depth=3)
    assert first == second
    assert first.tree_sha256 == second.tree_sha256
    assert first.maximum_observed_depth == 1
    assert first.parents == (-1, 0, 0, 0, 0, 0)
    assert first.depths == (0, 1, 1, 1, 1, 1)
    assert first.path_to_root(5) == (5, 0)
    assert first.children_of(0) == (1, 2, 3, 4, 5)
    assert first.nodes_at_depth(1) == (1, 2, 3, 4, 5)
    first.require_physical_graph(graph)
    directed = {(source, destination) for source, destination, _ in graph.directed_link_distances_m}
    assert all((child, parent) in directed for child, parent in first.tree_edges)
    assert first.manifest()["tree_sha256"] == first.tree_sha256


def test_depth_above_h3_fails_instead_of_compressing_physical_paths() -> None:
    graph = _sparse_depth_four_graph()
    with pytest.raises(ValueError, match="exceeds the frozen H limit"):
        build_rooted_tree(graph, root_node=0, max_depth=3)


def test_structural_hash_cycle_and_physical_edge_checks_fail_closed() -> None:
    graph = _sparse_depth_four_graph()
    nodes = graph.world_spec.node_count
    star_parents = (-1,) + (0,) * (nodes - 1)
    star_depths = (0,) + (1,) * (nodes - 1)
    forged = RootedPhysicalTree(
        graph_sha256=graph.graph_sha256,
        root_node=0,
        max_depth=3,
        parents=star_parents,
        depths=star_depths,
        tree_sha256=rooted_tree_sha256(
            graph_sha256=graph.graph_sha256,
            root_node=0,
            max_depth=3,
            parents=star_parents,
            depths=star_depths,
        ),
    )
    with pytest.raises(ValueError, match="nonphysical"):
        forged.require_physical_graph(graph)

    valid = build_rooted_tree(_complete_graph(), root_node=0, max_depth=3)
    with pytest.raises(ValueError, match="tree_sha256"):
        replace(valid, tree_sha256="0" * 64)

    cyclic_parents = (-1, 2, 1)
    cyclic_depths = (0, 1, 2)
    with pytest.raises(ValueError, match="parent depth|cycle"):
        RootedPhysicalTree(
            graph_sha256="a" * 64,
            root_node=0,
            max_depth=3,
            parents=cyclic_parents,
            depths=cyclic_depths,
            tree_sha256=rooted_tree_sha256(
                graph_sha256="a" * 64,
                root_node=0,
                max_depth=3,
                parents=cyclic_parents,
                depths=cyclic_depths,
            ),
        )


def test_tree_is_bound_to_exact_physical_graph_identity() -> None:
    graph = _complete_graph()
    tree = build_rooted_tree(graph, root_node=0, max_depth=3)
    other_world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=6, layout_seed=9102, sensing_neighbors=3,
    ))
    other_graph = other_world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=9103, max_range_m=1_000.0,
    ))
    with pytest.raises(ValueError, match="identities differ"):
        tree.require_physical_graph(other_graph)


def test_all_ten_frozen_cases_pass_topology_only_dry_preflight() -> None:
    """Read only layout/radio fields; no task tape or outcome is constructed."""

    contract = load_spatial_sketch_contract(CONFIG)
    cases = contract.fit_cases + contract.tune_cases + contract.admission_cases
    assert [case.case_id for case in cases] == [
        "fit_0", "fit_1", "tune_0", "tune_1",
        "train_0", "train_1", "train_2", "train_3", "train_4", "train_5",
    ]
    physical = contract.document["physical"]
    graph_hashes: list[str] = []
    for case in cases:
        world = PhysicalWorld.generate(PhysicalWorldSpec(
            node_count=contract.protocol.node_count,
            layout_seed=case.layout_seed,
            extent_m=tuple(physical["extent_m"]),
            sensing_neighbors=physical["sensing_neighbors"],
        ))
        graph = world.radio_graph(RadioGraphSpec(
            kind=physical["radio_graph_kind"],
            seed=case.radio_seed,
            max_range_m=physical["radio_max_range_m"],
            link_retention_probability=physical["radio_link_retention_probability"],
        ))
        tree = build_rooted_tree(
            graph,
            root_node=contract.protocol.sink_node,
            max_depth=contract.protocol.max_hops,
        )
        tree.require_physical_graph(graph)
        assert tree.node_count == contract.protocol.node_count
        assert tree.maximum_observed_depth <= 3
        physical_edges = {
            (source, destination)
            for source, destination, _ in graph.directed_link_distances_m
        }
        assert all(
            (child, parent) in physical_edges and (parent, child) in physical_edges
            for child, parent in tree.tree_edges
        )
        graph_hashes.append(graph.graph_sha256)
    assert len(graph_hashes) == len(set(graph_hashes)) == 10
