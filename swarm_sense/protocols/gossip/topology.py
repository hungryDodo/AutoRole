"""Network topologies for gossip/consensus simulation."""
from __future__ import annotations
from typing import List, Dict, Tuple
import numpy as np


class Topology:
    """Base class for network topologies."""

    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def adjacency(self) -> np.ndarray:
        """(N, N) adjacency matrix where adj[i,j]=1 means nodes i and j communicate."""
        raise NotImplementedError

    @property
    def edges_per_round(self) -> int:
        """Number of edges that communicate per round (undirected, counted once)."""
        raise NotImplementedError

    def neighbors(self, node_id: int) -> List[int]:
        """Return list of neighbor node IDs for the given node."""
        raise NotImplementedError

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the topology."""
        return self._num_nodes


class FullTopology(Topology):
    """All nodes connected to all other nodes (complete graph).

    Edges per round: N*(N-1)/2
    Diameter: 1 (all nodes reach all others in 1 hop)
    """

    def __init__(self, num_nodes: int):
        self._num_nodes = num_nodes
        adj = np.ones((num_nodes, num_nodes), dtype=np.uint8)
        np.fill_diagonal(adj, 0)
        self._adjacency = adj

    @property
    def name(self) -> str:
        return "full"

    @property
    def adjacency(self) -> np.ndarray:
        return self._adjacency

    @property
    def edges_per_round(self) -> int:
        return self._num_nodes * (self._num_nodes - 1) // 2

    def neighbors(self, node_id: int) -> List[int]:
        return [j for j in range(self._num_nodes) if j != node_id]


class RingTopology(Topology):
    """Each node connected to left and right neighbor (N edges for N nodes).

    Layout: 0 -- 1 -- 2 -- ... -- N-1 -- 0 (wrap-around)
    Edges per round: N
    Diameter: floor(N/2) (opposite nodes)
    """

    def __init__(self, num_nodes: int):
        self._num_nodes = num_nodes
        adj = np.zeros((num_nodes, num_nodes), dtype=np.uint8)
        for i in range(num_nodes):
            left = (i - 1) % num_nodes
            right = (i + 1) % num_nodes
            adj[i, left] = 1
            adj[i, right] = 1
        self._adjacency = adj

    @property
    def name(self) -> str:
        return "ring"

    @property
    def adjacency(self) -> np.ndarray:
        return self._adjacency

    @property
    def edges_per_round(self) -> int:
        return self._num_nodes

    def neighbors(self, node_id: int) -> List[int]:
        left = (node_id - 1) % self._num_nodes
        right = (node_id + 1) % self._num_nodes
        return [left, right]


class LineTopology(Topology):
    """Nodes in a line: interior nodes have 2 neighbors, ends have 1.

    Layout: 0 -- 1 -- 2 -- ... -- N-1
    Edges per round: N-1
    Diameter: N-1 (end to end)
    Interior degree: 2, End degree: 1
    """

    def __init__(self, num_nodes: int):
        self._num_nodes = num_nodes
        adj = np.zeros((num_nodes, num_nodes), dtype=np.uint8)
        for i in range(num_nodes):
            if i > 0:
                adj[i, i - 1] = 1
            if i < num_nodes - 1:
                adj[i, i + 1] = 1
        self._adjacency = adj

    @property
    def name(self) -> str:
        return "line"

    @property
    def adjacency(self) -> np.ndarray:
        return self._adjacency

    @property
    def edges_per_round(self) -> int:
        return self._num_nodes - 1

    def neighbors(self, node_id: int) -> List[int]:
        neighbors = []
        if node_id > 0:
            neighbors.append(node_id - 1)
        if node_id < self._num_nodes - 1:
            neighbors.append(node_id + 1)
        return neighbors


class StarTopology(Topology):
    """One central hub connected to all outer nodes (N edges for N nodes).

    Layout: hub (0) connected to all outer nodes (1, 2, ..., N-1)
    Edges per round: N-1
    Diameter: 2 (outer to outer via hub)
    Hub degree: N-1, Outer degree: 1
    """

    def __init__(self, num_nodes: int):
        self._num_nodes = num_nodes
        adj = np.zeros((num_nodes, num_nodes), dtype=np.uint8)
        # Hub (node 0) connected to all others
        for j in range(1, num_nodes):
            adj[0, j] = 1
            adj[j, 0] = 1
        self._adjacency = adj

    @property
    def name(self) -> str:
        return "star"

    @property
    def adjacency(self) -> np.ndarray:
        return self._adjacency

    @property
    def edges_per_round(self) -> int:
        return self._num_nodes - 1

    def neighbors(self, node_id: int) -> List[int]:
        if node_id == 0:
            # Hub: connected to all outer nodes
            return list(range(1, self._num_nodes))
        else:
            # Outer nodes: only connected to hub
            return [0]


_TOPOLOGY_REGISTRY: Dict[str, type] = {
    "full": FullTopology,
    "ring": RingTopology,
    "line": LineTopology,
    "star": StarTopology,
}


def get_topology(name: str, num_nodes: int) -> Topology:
    """Get topology instance by name.

    Args:
        name: Topology name ("full", "ring", "line", "star")
        num_nodes: Number of nodes

    Returns:
        Topology instance

    Raises:
        ValueError: If name is not a known topology
    """
    if name not in _TOPOLOGY_REGISTRY:
        raise ValueError(
            f"Unknown topology: {name}. Available: {list(_TOPOLOGY_REGISTRY.keys())}"
        )
    return _TOPOLOGY_REGISTRY[name](num_nodes)


def list_topologies() -> List[str]:
    """Return list of available topology names."""
    return list(_TOPOLOGY_REGISTRY.keys())
