from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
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


def edge_index_to_topology(edge_index: np.ndarray, num_nodes: int, max_neighbors: int, edge_weight=None) -> Topology:
    neigh = -np.ones((num_nodes, max_neighbors), dtype=np.int32)
    dist = np.full((num_nodes, max_neighbors), np.inf, dtype=np.float32)
    counts = np.zeros((num_nodes,), dtype=np.int32)
    weights = np.ones((edge_index.shape[1],), dtype=np.float32) if edge_weight is None else np.asarray(edge_weight, dtype=np.float32)
    for e, (src, dst) in enumerate(edge_index.T):
        src = int(src)
        slot = int(counts[src])
        if src < 0 or src >= num_nodes or slot >= max_neighbors:
            continue
        neigh[src, slot] = int(dst)
        dist[src, slot] = 1.0 / max(float(weights[e]), 1e-6)
        counts[src] += 1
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
