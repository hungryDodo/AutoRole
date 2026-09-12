from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Topology:
    neighbors: np.ndarray  # [N, M_max], -1 means empty slot
    distances: np.ndarray  # [N, M_max]

    @property
    def num_nodes(self) -> int:
        return int(self.neighbors.shape[0])

    @property
    def max_degree(self) -> int:
        return int(self.neighbors.shape[1])


def knn_topology(positions: np.ndarray, k: int) -> Topology:
    n = positions.shape[0]
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    order = np.argsort(d, axis=1)[:, :k]
    dist = np.take_along_axis(d, order, axis=1)
    return Topology(neighbors=order.astype(np.int32), distances=dist.astype(np.float32))


def radius_topology(positions: np.ndarray, radius: float, max_neighbors: int) -> Topology:
    n = positions.shape[0]
    neigh = -np.ones((n, max_neighbors), dtype=np.int32)
    dist_out = np.full((n, max_neighbors), np.inf, dtype=np.float32)
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    for i in range(n):
        ids = [j for j in np.argsort(d[i]).tolist() if j != i and d[i, j] <= radius]
        ids = ids[:max_neighbors]
        for s, j in enumerate(ids):
            neigh[i, s] = j
            dist_out[i, s] = d[i, j]
    return Topology(neighbors=neigh, distances=dist_out)


def build_topology(positions: np.ndarray, strategy: Literal["knn", "radius"], max_neighbors: int, radius_m: float) -> Topology:
    if strategy == "knn":
        return knn_topology(positions, max_neighbors)
    if strategy == "radius":
        return radius_topology(positions, radius_m, max_neighbors)
    raise ValueError(f"Unknown neighbor strategy: {strategy}")


def edge_index_to_topology(
    edge_index: np.ndarray,
    num_nodes: int,
    max_neighbors: int,
    edge_weight=None,
) -> Topology:
    """Convert directed ``source -> destination`` edges to receiver mailbox rows.

    ``Topology.neighbors[receiver]`` contains the source node IDs whose messages the
    receiver may consume. This direction matches ``route_neighbor_messages`` and is
    observable for asymmetric measured-connectivity graphs.
    """
    edges = np.asarray(edge_index, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if num_nodes <= 0 or max_neighbors <= 0:
        raise ValueError("num_nodes and max_neighbors must be positive")
    if edges.shape[1]:
        valid = (
            (edges[0] >= 0)
            & (edges[0] < num_nodes)
            & (edges[1] >= 0)
            & (edges[1] < num_nodes)
        )
        if not np.all(valid):
            raise ValueError("edge_index contains an out-of-range endpoint")
        if np.any(edges[0] == edges[1]):
            raise ValueError("edge_index contains a self-loop")
        pairs = [tuple(int(value) for value in edge) for edge in edges.T]
        if len(pairs) != len(set(pairs)):
            raise ValueError("edge_index contains duplicate directed edges")
    neigh = -np.ones((num_nodes, max_neighbors), dtype=np.int32)
    dist = np.full((num_nodes, max_neighbors), np.inf, dtype=np.float32)
    counts = np.zeros((num_nodes,), dtype=np.int32)
    weights = (
        np.ones((edges.shape[1],), dtype=np.float32)
        if edge_weight is None
        else np.asarray(edge_weight, dtype=np.float32).reshape(-1)
    )
    if weights.size != edges.shape[1]:
        raise ValueError("edge_weight must contain one value per edge")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("edge_weight values must be finite and non-negative")
    indegree = np.bincount(edges[1], minlength=num_nodes)
    if indegree.size and int(indegree.max()) > max_neighbors:
        raise ValueError("edge_index indegree exceeds max_neighbors; refusing to truncate")
    for edge, (source, destination) in enumerate(edges.T):
        source, destination = int(source), int(destination)
        slot = int(counts[destination])
        neigh[destination, slot] = source
        dist[destination, slot] = 1.0 / max(float(weights[edge]), 1e-6)
        counts[destination] += 1
    return Topology(neighbors=neigh, distances=dist)


def degree_from_edge_index(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    degree = np.zeros((num_nodes,), dtype=np.int32)
    if edge_index is None:
        return degree
    for src in edge_index[0]:
        degree[int(src)] += 1
    return degree


def drop_links(topology: Topology, drop_prob: float, rng=None) -> Topology:
    rng = np.random.default_rng(rng)
    mask = rng.random(topology.neighbors.shape) < drop_prob
    neigh = topology.neighbors.copy()
    dist = topology.distances.copy()
    neigh[mask] = -1
    dist[mask] = np.inf
    return Topology(neighbors=neigh, distances=dist)


def _topology_from_edges(num_nodes: int, edges: set[tuple[int, int]], max_neighbors: int) -> Topology:
    neighbors = -np.ones((num_nodes, max_neighbors), dtype=np.int32)
    distances = np.full((num_nodes, max_neighbors), np.inf, dtype=np.float32)
    adjacency = [set() for _ in range(num_nodes)]
    for left, right in edges:
        if left == right:
            continue
        adjacency[left].add(right)
        adjacency[right].add(left)
    largest_degree = max((len(row) for row in adjacency), default=0)
    if largest_degree > max_neighbors:
        raise ValueError(
            f"topology requires degree {largest_degree}, exceeding max_neighbors={max_neighbors}"
        )
    for node, adjacent in enumerate(adjacency):
        for slot, neighbor in enumerate(sorted(adjacent)):
            neighbors[node, slot] = neighbor
            distances[node, slot] = 1.0
    return Topology(neighbors=neighbors, distances=distances)


def named_topology(
    num_nodes: int,
    kind: Literal["line", "star", "ring", "mesh", "random_connected"],
    max_neighbors: int | None = None,
    seed: int = 0,
    extra_edge_prob: float = 0.25,
) -> Topology:
    """Build deterministic host/hardware-smoke communication graphs."""

    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    max_neighbors = int(max_neighbors if max_neighbors is not None else max(num_nodes - 1, 1))
    if max_neighbors <= 0:
        raise ValueError("max_neighbors must be positive")

    edges: set[tuple[int, int]] = set()
    if kind == "line":
        if num_nodes > 2 and max_neighbors < 2:
            raise ValueError("line topology needs max_neighbors >= 2 for more than two nodes")
        edges.update((node, node + 1) for node in range(num_nodes - 1))
    elif kind == "star":
        if num_nodes > 1 and max_neighbors < num_nodes - 1:
            raise ValueError("exact star topology exceeds max_neighbors at its center")
        edges.update((0, node) for node in range(1, num_nodes))
    elif kind == "ring":
        if num_nodes > 2 and max_neighbors < 2:
            raise ValueError("ring topology needs max_neighbors >= 2")
        edges.update((node, (node + 1) % num_nodes) for node in range(num_nodes) if num_nodes > 1)
    elif kind == "mesh":
        if num_nodes > 1 and max_neighbors < num_nodes - 1:
            raise ValueError("exact mesh topology exceeds max_neighbors")
        edges.update((left, right) for left in range(num_nodes) for right in range(left + 1, num_nodes))
    elif kind == "random_connected":
        if num_nodes > 2 and max_neighbors < 2:
            raise ValueError(
                "connected random topology needs max_neighbors >= 2 for more than two nodes"
            )
        rng = np.random.default_rng(seed)
        order = rng.permutation(num_nodes).tolist()
        edges.update(
            tuple(sorted((order[index - 1], order[index])))
            for index in range(1, num_nodes)
        )
        degree = np.zeros(num_nodes, dtype=np.int32)
        for left, right in edges:
            degree[left] += 1
            degree[right] += 1
        candidates = [
            (left, right)
            for left in range(num_nodes)
            for right in range(left + 1, num_nodes)
            if (left, right) not in edges
        ]
        rng.shuffle(candidates)
        for left, right in candidates:
            if (
                degree[left] < max_neighbors
                and degree[right] < max_neighbors
                and rng.random() < extra_edge_prob
            ):
                edges.add((left, right))
                degree[left] += 1
                degree[right] += 1
    else:
        raise ValueError(f"unknown named topology: {kind}")
    return _topology_from_edges(num_nodes, edges, max_neighbors)


def is_connected(topology: Topology) -> bool:
    if topology.num_nodes == 0:
        return False
    visited = {0}
    frontier = [0]
    while frontier:
        node = frontier.pop()
        for neighbor in topology.neighbors[node]:
            neighbor = int(neighbor)
            if neighbor >= 0 and neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return len(visited) == topology.num_nodes


def copy_symmetric_topology(
    topology: Topology,
    *,
    expected_nodes: int | None = None,
    require_connected: bool = True,
) -> Topology:
    """Validate and freeze an externally supplied undirected topology.

    ``Topology.neighbors[receiver]`` normally supports directed mailbox graphs.  The
    causal mesh currently uses the same rows for bidirectional BFS routing, so its
    exact-topology seam deliberately rejects asymmetric input instead of silently
    reversing or inventing links.
    """

    if type(require_connected) is not bool:
        raise ValueError('require_connected must be boolean')
    if not isinstance(topology, Topology):
        raise TypeError("topology must be Topology")
    neighbors = np.asarray(topology.neighbors)
    distances = np.asarray(topology.distances)
    if neighbors.ndim != 2 or distances.shape != neighbors.shape:
        raise ValueError("topology arrays must have one matching two-dimensional shape")
    if expected_nodes is not None and neighbors.shape[0] != expected_nodes:
        raise ValueError("exact topology node count does not match node_count")
    if not np.issubdtype(neighbors.dtype, np.integer):
        raise ValueError("topology neighbors must use an integer dtype")
    if not np.issubdtype(distances.dtype, np.floating):
        raise ValueError("topology distances must use a floating dtype")
    node_count = int(neighbors.shape[0])
    rows: list[dict[int, float]] = []
    for receiver in range(node_count):
        row: dict[int, float] = {}
        for source_value, distance_value in zip(neighbors[receiver], distances[receiver]):
            source, distance = int(source_value), float(distance_value)
            if source < 0:
                if not math.isinf(distance):
                    raise ValueError("empty topology slots must have infinite distance")
                continue
            if not 0 <= source < node_count:
                raise ValueError("topology contains an out-of-range neighbor")
            if source == receiver:
                raise ValueError("topology contains a self-loop")
            if source in row:
                raise ValueError("topology contains a duplicate neighbor")
            if not math.isfinite(distance) or distance <= 0.0:
                raise ValueError("populated topology distances must be finite and positive")
            row[source] = distance
        rows.append(row)
    for receiver, row in enumerate(rows):
        for source, distance in row.items():
            reverse = rows[source].get(receiver)
            if reverse is None:
                raise ValueError("causal mesh exact topology must be symmetric")
            if not math.isclose(distance, reverse, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("symmetric topology distances must match")
    copied = Topology(
        neighbors=_immutable_array_copy(neighbors, np.int32),
        distances=_immutable_array_copy(distances),
    )
    if require_connected and not is_connected(copied):
        raise ValueError("causal mesh exact topology must be connected")
    return copied


def _immutable_array_copy(array: np.ndarray, dtype=None) -> np.ndarray:
    contiguous = np.ascontiguousarray(array, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(contiguous.shape)
