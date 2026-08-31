"""Canonical physical one-hop tree for step-end spatial-sketch aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable

from autorole.sim.physical_world import PhysicalRadioGraph


TREE_SCHEMA = "autorole.persistent-signed-spatial-sketch-tree.v1"
MAXIMUM_SUPPORTED_DEPTH = 3


def _sha256_hex(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest") from error
    if len(decoded) != 32 or value != value.lower():
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _integer_tuple(values: Iterable[int], name: str) -> tuple[int, ...]:
    result = tuple(values)
    if any(type(value) is not int for value in result):
        raise ValueError(f"{name} must contain only integers")
    return result


def _tree_document(
    *, graph_sha256: str, root_node: int, max_depth: int,
    parents: tuple[int, ...], depths: tuple[int, ...],
) -> dict[str, object]:
    return {
        "schema": TREE_SCHEMA,
        "physical_edge_semantics": "each_child_parent_pair_is_one_graph_edge",
        "construction": "lexicographic_bfs_shortest_hop",
        "graph_sha256": graph_sha256,
        "root_node": root_node,
        "max_depth": max_depth,
        "node_count": len(parents),
        "parents": list(parents),
        "depths": list(depths),
        "tree_edges_child_to_parent": [
            [node, parents[node]] for node in range(len(parents)) if node != root_node
        ],
    }


def rooted_tree_sha256(
    *, graph_sha256: str, root_node: int, max_depth: int,
    parents: Iterable[int], depths: Iterable[int],
) -> str:
    """Hash all routing-relevant tree content in canonical node order."""

    parent_tuple = _integer_tuple(parents, "parents")
    depth_tuple = _integer_tuple(depths, "depths")
    document = _tree_document(
        graph_sha256=_sha256_hex(graph_sha256, "graph_sha256"),
        root_node=root_node, max_depth=max_depth,
        parents=parent_tuple, depths=depth_tuple,
    )
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RootedPhysicalTree:
    """One immutable parent per non-root node, bound to a physical graph hash."""

    graph_sha256: str
    root_node: int
    max_depth: int
    parents: tuple[int, ...]
    depths: tuple[int, ...]
    tree_sha256: str

    def __post_init__(self) -> None:
        graph_sha = _sha256_hex(self.graph_sha256, "graph_sha256")
        tree_sha = _sha256_hex(self.tree_sha256, "tree_sha256")
        parents = _integer_tuple(self.parents, "parents")
        depths = _integer_tuple(self.depths, "depths")
        if not parents or len(parents) != len(depths):
            raise ValueError("parents and depths must have one row per node")
        if type(self.root_node) is not int or not 0 <= self.root_node < len(parents):
            raise ValueError("root_node is outside the tree")
        if type(self.max_depth) is not int or not 1 <= self.max_depth <= MAXIMUM_SUPPORTED_DEPTH:
            raise ValueError("max_depth must be an integer in [1, 3]")
        if parents[self.root_node] != -1 or depths[self.root_node] != 0:
            raise ValueError("the root must have parent -1 and depth zero")
        for node, (parent, depth) in enumerate(zip(parents, depths)):
            if node == self.root_node:
                continue
            if not 0 <= parent < len(parents) or parent == node:
                raise ValueError("every non-root parent must be another known node")
            if not 1 <= depth <= self.max_depth:
                raise ValueError("a node exceeds the frozen tree depth")
            if depths[parent] != depth - 1:
                raise ValueError("parent depth must be exactly one less than child depth")
        for node in range(len(parents)):
            seen: set[int] = set()
            cursor = node
            while cursor != self.root_node:
                if cursor in seen:
                    raise ValueError("rooted tree contains a cycle")
                seen.add(cursor)
                cursor = parents[cursor]
                if not 0 <= cursor < len(parents):
                    raise ValueError("a parent chain does not terminate at the root")
        expected = rooted_tree_sha256(
            graph_sha256=graph_sha, root_node=self.root_node,
            max_depth=self.max_depth, parents=parents, depths=depths,
        )
        if tree_sha != expected:
            raise ValueError("tree_sha256 does not match the canonical rooted tree")
        object.__setattr__(self, "graph_sha256", graph_sha)
        object.__setattr__(self, "tree_sha256", tree_sha)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "depths", depths)

    @property
    def node_count(self) -> int:
        return len(self.parents)

    @property
    def maximum_observed_depth(self) -> int:
        return max(self.depths)

    @property
    def tree_edges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (node, self.parents[node])
            for node in range(self.node_count)
            if node != self.root_node
        )

    def parent_of(self, node: int) -> int | None:
        self._validate_node(node)
        return None if node == self.root_node else self.parents[node]

    def children_of(self, node: int) -> tuple[int, ...]:
        self._validate_node(node)
        return tuple(child for child, parent in enumerate(self.parents) if parent == node)

    def nodes_at_depth(self, depth: int) -> tuple[int, ...]:
        if type(depth) is not int or not 0 <= depth <= self.max_depth:
            raise ValueError("depth is outside the tree schedule")
        return tuple(node for node, value in enumerate(self.depths) if value == depth)

    def path_to_root(self, node: int) -> tuple[int, ...]:
        self._validate_node(node)
        path = [node]
        while path[-1] != self.root_node:
            path.append(self.parents[path[-1]])
        return tuple(path)

    def require_physical_graph(self, graph: PhysicalRadioGraph) -> None:
        """Recheck that every hashed tree edge is exactly one physical hop."""

        if not isinstance(graph, PhysicalRadioGraph):
            raise TypeError("graph must be PhysicalRadioGraph")
        if graph.graph_sha256 != self.graph_sha256 or graph.world_spec.node_count != self.node_count:
            raise ValueError("tree and physical graph identities differ")
        directed = frozenset(
            (source, destination)
            for source, destination, _ in graph.directed_link_distances_m
        )
        for child, parent in self.tree_edges:
            if (child, parent) not in directed or (parent, child) not in directed:
                raise ValueError("tree contains a nonphysical or asymmetric hop")

    def manifest(self) -> dict[str, object]:
        result = _tree_document(
            graph_sha256=self.graph_sha256, root_node=self.root_node,
            max_depth=self.max_depth, parents=self.parents, depths=self.depths,
        )
        result["tree_sha256"] = self.tree_sha256
        result["maximum_observed_depth"] = self.maximum_observed_depth
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result

    def _validate_node(self, node: int) -> None:
        if type(node) is not int or not 0 <= node < self.node_count:
            raise ValueError("node is outside the rooted tree")


def build_rooted_tree(
    graph: PhysicalRadioGraph, *, root_node: int = 0, max_depth: int = 3,
) -> RootedPhysicalTree:
    """Build the stable shortest-hop tree and reject any H>3/disconnected graph."""

    if not isinstance(graph, PhysicalRadioGraph):
        raise TypeError("graph must be PhysicalRadioGraph")
    node_count = graph.world_spec.node_count
    if type(root_node) is not int or not 0 <= root_node < node_count:
        raise ValueError("root_node is outside the physical graph")
    if type(max_depth) is not int or not 1 <= max_depth <= MAXIMUM_SUPPORTED_DEPTH:
        raise ValueError("max_depth must be an integer in [1, 3]")
    adjacency = [set() for _ in range(node_count)]
    for source, destination, _ in graph.directed_link_distances_m:
        adjacency[source].add(destination)
    parents = [-2] * node_count
    depths = [-1] * node_count
    parents[root_node], depths[root_node] = -1, 0
    queue = [root_node]
    offset = 0
    while offset < len(queue):
        parent = queue[offset]
        offset += 1
        for child in sorted(adjacency[parent]):
            if parents[child] == -2:
                parents[child] = parent
                depths[child] = depths[parent] + 1
                queue.append(child)
    if any(parent == -2 for parent in parents):
        raise ValueError("physical graph is disconnected from the aggregation root")
    if max(depths) > max_depth:
        raise ValueError("physical shortest-hop tree exceeds the frozen H limit")
    parent_tuple, depth_tuple = tuple(parents), tuple(depths)
    tree = RootedPhysicalTree(
        graph_sha256=graph.graph_sha256, root_node=root_node, max_depth=max_depth,
        parents=parent_tuple, depths=depth_tuple,
        tree_sha256=rooted_tree_sha256(
            graph_sha256=graph.graph_sha256, root_node=root_node,
            max_depth=max_depth, parents=parent_tuple, depths=depth_tuple,
        ),
    )
    tree.require_physical_graph(graph)
    return tree


build_spatial_sketch_tree = build_rooted_tree

__all__ = [
    "MAXIMUM_SUPPORTED_DEPTH", "TREE_SCHEMA", "RootedPhysicalTree",
    "build_rooted_tree", "build_spatial_sketch_tree", "rooted_tree_sha256",
]
