import numpy as np
from autorole.graph.topology import knn_topology, radius_topology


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
