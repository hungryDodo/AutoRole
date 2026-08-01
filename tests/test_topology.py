import numpy as np
import pytest
from autorole.graph.topology import (
    edge_index_to_topology,
    is_connected,
    knn_topology,
    named_topology,
    radius_topology,
)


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


def test_directed_edges_become_receiver_mailbox_sources():
    edges = np.asarray([[0, 2], [1, 1]], dtype=np.int64)
    topology = edge_index_to_topology(edges, 3, 2, np.asarray([0.5, 0.25]))

    assert topology.neighbors[0].tolist() == [-1, -1]
    assert topology.neighbors[1].tolist() == [0, 2]
    np.testing.assert_allclose(topology.distances[1], [2.0, 4.0])


def test_large_random_connected_respects_mailbox_degree_and_connectivity():
    topology = named_topology(54, "random_connected", max_neighbors=4, seed=23)

    assert is_connected(topology)
    assert np.max(np.sum(topology.neighbors >= 0, axis=1)) <= 4


@pytest.mark.parametrize("kind", ["star", "mesh"])
def test_exact_dense_named_topology_refuses_silent_degree_truncation(kind):
    with pytest.raises(ValueError, match="exceeds max_neighbors"):
        named_topology(54, kind, max_neighbors=4, seed=23)


def test_edge_index_conversion_refuses_invalid_or_truncated_provenance():
    with pytest.raises(ValueError, match="out-of-range"):
        edge_index_to_topology(np.asarray([[0, 4], [1, 2]]), 3, 2)
    with pytest.raises(ValueError, match="refusing to truncate"):
        edge_index_to_topology(np.asarray([[0, 1], [2, 2]]), 3, 1)
