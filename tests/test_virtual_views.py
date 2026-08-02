from __future__ import annotations

import numpy as np
import pytest

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.data.virtual_views import CausalVirtualViewConfig, virtualize_sensor_node
from autorole.graph.topology import edge_index_to_topology, is_connected, named_topology
from autorole.tasks.temporal_multitask import build_temporal_multitask


def _source(shared_group: bool = False) -> SensorGraphData:
    values = np.arange(18, dtype=np.float32).reshape(18, 1, 1)
    groups = ["a"] * 6 + ["b"] * 6 + ["c"] * 6
    if shared_group:
        groups[6] = "a"
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(18, dtype=np.float64),
        node_ids=["sensor"],
        channel_names=["value"],
        labels={"event": (np.arange(18) >= 9).astype(np.int64)},
        metadata={"dataset": "fixture", "groups_by_time": groups},
        split=SplitInfo(
            train=np.arange(0, 6),
            val=np.arange(6, 12),
            test=np.arange(12, 18),
        ),
    )


def test_virtual_views_are_causal_group_safe_and_connected() -> None:
    config = CausalVirtualViewConfig(
        num_nodes=5,
        max_lag=3,
        noise_std=0.0,
        gain_min=1.0,
        gain_max=1.0,
        topology_kind="random_connected",
        max_neighbors=4,
        seed=17,
    )
    result = virtualize_sensor_node(_source(), 0, config, source_fingerprint="abc")

    assert result.x.shape == (18, 5, 1)
    assert result.metadata["source_fingerprint"] == "abc"
    assert result.metadata["topology_claim"].startswith("communication_domain")
    np.testing.assert_array_equal(result.x[:, 0, 0], np.arange(18))
    for node, lag in enumerate(result.metadata["virtual_lags"]):
        for group_start in (0, 6, 12):
            assert not result.mask[group_start : group_start + lag, node].any()
        valid = np.flatnonzero(result.mask[:, node, 0])
        np.testing.assert_allclose(result.x[valid, node, 0], valid - lag)
    np.testing.assert_array_equal(
        result.labels["event"][:, 0], result.labels["event"][:, -1]
    )
    topology = edge_index_to_topology(result.edge_index, 5, 4, result.edge_weight)
    assert is_connected(topology)
    expected = named_topology(
        5, "random_connected", max_neighbors=4, seed=17
    )
    expected_edges = {
        (int(source), destination)
        for destination, row in enumerate(expected.neighbors)
        for source in row
        if int(source) >= 0
    }
    assert set(map(tuple, result.edge_index.T)) == expected_edges
    assert np.all(np.bincount(result.edge_index[1], minlength=5) > 0)


def test_virtual_views_are_seeded_and_reject_cross_split_groups() -> None:
    config = CausalVirtualViewConfig(num_nodes=4, max_lag=3, seed=29)
    first = virtualize_sensor_node(_source(), 0, config)
    second = virtualize_sensor_node(_source(), 0, config)

    np.testing.assert_array_equal(first.x, second.x)
    np.testing.assert_array_equal(first.coords, second.coords)
    with pytest.raises(ValueError, match="multiple splits"):
        virtualize_sensor_node(_source(shared_group=True), 0, config)


def test_graph_distance_views_bind_lag_and_attenuation_to_topology() -> None:
    config = CausalVirtualViewConfig(
        num_nodes=5,
        topology_kind="line",
        max_neighbors=2,
        lag_strategy="graph_distance",
        lag_per_hop=2,
        attenuation_per_hop=0.5,
        gain_min=1.0,
        gain_max=1.0,
        noise_std=0.0,
        seed=17,
    )

    result = virtualize_sensor_node(_source(), 0, config)

    assert result.metadata["virtual_graph_hops"] == [0, 1, 2, 3, 4]
    assert result.metadata["virtual_lags"] == [0, 2, 4, 6, 8]
    np.testing.assert_allclose(
        result.metadata["virtual_gains"], [1.0, 0.5, 0.25, 0.125, 0.0625]
    )
    assert "joint_synthetic" in result.metadata["topology_claim"]
    assert np.count_nonzero(result.edge_index[1] == 0) == 0
    assert np.all(np.bincount(result.edge_index[1], minlength=5)[1:] > 0)
    topology = edge_index_to_topology(result.edge_index, 5, 2, result.edge_weight)
    task = build_temporal_multitask(
        result,
        topology=topology,
        topology_provenance=result.metadata["graph_provenance"],
    )
    assert task.provenance["topology_claim"] == result.metadata["topology_claim"]
