import numpy as np

from autorole.data.intel import build_graph
from autorole.graph.topology import edge_index_to_topology


def test_graph_building_modes_variable_degree():
    node_ids = ["1", "2", "3", "4"]
    coords = np.asarray([[0, 0], [1, 0], [2, 0], [10, 0]], dtype=np.float32)
    edge_index, edge_weight = build_graph(node_ids, coords=coords, mode="coord_radius", radius=1.5, max_degree=3)
    assert edge_index.shape[0] == 2
    degree = np.bincount(edge_index[1], minlength=4)
    assert len(set(degree.tolist())) > 1
    assert int(degree.max()) <= 3
    topo = edge_index_to_topology(edge_index, 4, 3, edge_weight)
    assert topo.neighbors.shape == (4, 3)


def test_undirected_graph_never_loses_only_one_direction_when_bounded():
    node_ids = ["1", "2", "3"]
    coords = np.asarray([[0, 0], [1, 0], [2, 0]], dtype=np.float32)
    edge_index, _ = build_graph(
        node_ids,
        coords=coords,
        mode="coord_knn",
        max_degree=1,
        directed=False,
    )
    edges = {tuple(int(value) for value in edge) for edge in edge_index.T}

    assert edges
    assert all((destination, source) in edges for source, destination in edges)
