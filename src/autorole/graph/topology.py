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


def drop_links(topology: Topology, drop_prob: float, rng=None) -> Topology:
    rng = np.random.default_rng(rng)
    mask = rng.random(topology.neighbors.shape) < drop_prob
    neigh = topology.neighbors.copy()
    dist = topology.distances.copy()
    neigh[mask] = -1
    dist[mask] = np.inf
    return Topology(neighbors=neigh, distances=dist)
