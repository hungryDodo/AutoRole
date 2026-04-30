"""Tests for gossip topologies."""
import numpy as np

# Import from the protocol design module when available
try:
    from swarm_sense.protocols.gossip.topology import (
        Topology, FullTopology, RingTopology, LineTopology, StarTopology, get_topology
    )
    HAS_TOPOLOGY = True
except ImportError:
    HAS_TOPOLOGY = False


def test_full_topology_adjacency():
    """Full topology: all N*(N-1)/2 edges, all nodes neighbors with all others."""
    assert HAS_TOPOLOGY, "topology module not yet implemented by protocol-design-agent"
    topo = FullTopology(num_nodes=3)
    adj = topo.adjacency
    # No self-loops
    assert np.diag(adj).sum() == 0
    # All off-diagonal = 1 (bidirectional)
    assert adj.sum() == 6  # 3*2/2 = 3 edges * 2 (bidirectional)
    # All nodes are neighbors of all others
    assert topo.neighbors(0) == [1, 2]
    assert topo.neighbors(1) == [0, 2]
    assert topo.neighbors(2) == [0, 1]


def test_ring_topology_adjacency():
    """Ring topology: N edges, each node has 2 neighbors (or 1 for N=2)."""
    assert HAS_TOPOLOGY, "topology module not yet implemented by protocol-design-agent"
    topo = RingTopology(num_nodes=4)
    # 4 edges for 4 nodes
    assert topo.edges_per_round == 4
    # Each node has 2 neighbors
    for i in range(4):
        assert len(topo.neighbors(i)) == 2


def test_line_topology_adjacency():
    """Line topology: N-1 edges, interior nodes have 2 neighbors, ends have 1."""
    assert HAS_TOPOLOGY, "topology module not yet implemented by protocol-design-agent"
    topo = LineTopology(num_nodes=4)
    assert topo.edges_per_round == 3  # N-1
    # Ends have 1 neighbor, interior have 2
    assert len(topo.neighbors(0)) == 1
    assert len(topo.neighbors(3)) == 1
    assert len(topo.neighbors(1)) == 2
    assert len(topo.neighbors(2)) == 2


def test_star_topology_adjacency():
    """Star topology: N-1 edges, hub connected to all others, outer nodes only to hub."""
    assert HAS_TOPOLOGY, "topology module not yet implemented by protocol-design-agent"
    topo = StarTopology(num_nodes=4)
    assert topo.edges_per_round == 3  # N-1 (hub to each outer)
    # Hub (node 0) connected to all others
    assert set(topo.neighbors(0)) == {1, 2, 3}
    # Outers only connected to hub
    assert topo.neighbors(1) == [0]
    assert topo.neighbors(2) == [0]
    assert topo.neighbors(3) == [0]


def test_topology_get_topology_factory():
    """get_topology() returns correct topology type."""
    assert HAS_TOPOLOGY, "topology module not yet implemented by protocol-design-agent"
    assert isinstance(get_topology("full", 3), FullTopology)
    assert isinstance(get_topology("ring", 3), RingTopology)
    assert isinstance(get_topology("line", 3), LineTopology)
    assert isinstance(get_topology("star", 3), StarTopology)


def test_edges_per_round_full_ring_line():
    """Verify edges_per_round calculation for full, ring, and line topologies."""
    assert HAS_TOPOLOGY, "topology module not yet implemented by protocol-design-agent"
    for n in [3, 5, 8]:
        assert FullTopology(n).edges_per_round == n * (n - 1) // 2
        assert RingTopology(n).edges_per_round == n
        assert LineTopology(n).edges_per_round == n - 1