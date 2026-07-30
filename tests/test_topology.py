import numpy as np
from autorole.graph.topology import is_connected, knn_topology, named_topology, radius_topology


def test_knn_topology_shape_and_no_self():
    pos = np.array([[0,0],[1,0],[0,1],[1,1]], dtype=np.float32)
    topo = knn_topology(pos, k=2)
    assert topo.neighbors.shape == (4, 2)
    for i in range(4):
        assert i not in topo.neighbors[i]


def test_radius_topology_empty_slots():
    pos = np.array([[0,0],[10,0],[20,0]], dtype=np.float32)
    topo = radius_topology(pos, radius=1.0, max_neighbors=2)
    assert (topo.neighbors == -1).all()


def test_named_five_node_topologies_and_seeded_random_are_connected():
    for kind in ("line", "star", "ring", "mesh", "random_connected"):
        topology = named_topology(5, kind, max_neighbors=4, seed=23)
        assert topology.neighbors.shape == (5, 4)
        assert is_connected(topology), kind

    first = named_topology(5, "random_connected", max_neighbors=4, seed=23)
    second = named_topology(5, "random_connected", max_neighbors=4, seed=23)
    np.testing.assert_array_equal(first.neighbors, second.neighbors)
