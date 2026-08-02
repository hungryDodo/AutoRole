from __future__ import annotations

import numpy as np

from autorole.data.neighbor_regression import audit_causal_neighbor_regression
from autorole.data.types import SensorGraphData, SplitInfo
from autorole.data.virtual_views import CausalVirtualViewConfig, virtualize_sensor_node


def _source() -> SensorGraphData:
    rng = np.random.default_rng(23)
    values = rng.normal(size=180).astype(np.float32)
    groups = np.repeat(["train_run", "val_run", "test_run"], 60)
    return SensorGraphData(
        x=values[:, None, None],
        mask=np.ones((180, 1, 1), dtype=np.float32),
        timestamps=np.arange(180),
        node_ids=["source"],
        channel_names=["signal"],
        metadata={"dataset": "fixture", "groups_by_time": groups.tolist()},
        split=SplitInfo(
            train=np.arange(0, 60, dtype=np.int64),
            val=np.arange(60, 120, dtype=np.int64),
            test=np.arange(120, 180, dtype=np.int64),
        ),
    )


def test_graph_propagation_has_incremental_neighbor_value_without_test() -> None:
    virtual = virtualize_sensor_node(
        _source(),
        0,
        CausalVirtualViewConfig(
            num_nodes=5,
            topology_kind="line",
            max_neighbors=2,
            lag_strategy="graph_distance",
            lag_per_hop=1,
            attenuation_per_hop=1.0,
            gain_min=1.0,
            gain_max=1.0,
            noise_std=0.0,
            seed=17,
        ),
    )

    report = audit_causal_neighbor_regression(
        virtual, channel=0, min_train_samples=16, min_val_samples=16
    )

    assert report["held_out_test_consulted"] is False
    assert report["decision"]["passes_incremental_neighbor_gate"] is True
    assert report["combined_vs_local_rmse_reduction"] > 0.9
    assert report["aggregate_metrics"]["combined"]["rmse"] < 1e-5
    assert report["improved_node_fraction"] >= 0.8
