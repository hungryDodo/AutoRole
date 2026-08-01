from __future__ import annotations

import numpy as np
import pytest

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.graph.regimes import topology_sha256
from autorole.train.replay_manifest import build_replay_schedule_manifest
from autorole.train.replay_topology import ReplayTopologySpec, resolve_replay_topologies
from autorole.train.replay_topology import has_explicit_real_topology
from autorole.utils.config import load_config


def _config() -> dict:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"].update(num_nodes=4, num_steps=24)
    cfg["model"].update(sensor_dim=2, message_dim=4, hidden_dim=8)
    cfg["graph"]["max_neighbors"] = 3
    cfg["hardware"]["max_mailbox_neighbors"] = 3
    return cfg


def _data(*, with_edges: bool = True) -> SensorGraphData:
    edge_index = np.asarray(
        [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
        dtype=np.int64,
    )
    return SensorGraphData(
        x=np.zeros((24, 4, 2), dtype=np.float32),
        mask=np.ones((24, 4, 2), dtype=np.float32),
        timestamps=np.arange(24, dtype=np.float64),
        node_ids=[f"node-{index}" for index in range(4)],
        channel_names=["a", "b"],
        edge_index=edge_index if with_edges else None,
        edge_weight=np.ones(edge_index.shape[1], dtype=np.float32) if with_edges else None,
        labels={"event": np.tile(np.arange(24)[:, None] % 2, (1, 4)).astype(np.float32)},
        metadata={
            "dataset": "topology-fixture",
            "graph_provenance": "fixture/edges.csv",
            "groups_by_time": ["train"] * 12 + ["val"] * 6 + ["test"] * 6,
            "sequence_reset_indices": [0, 12, 18],
        },
        split=SplitInfo(
            train=np.arange(12, dtype=np.int64),
            val=np.arange(12, 18, dtype=np.int64),
            test=np.arange(18, 24, dtype=np.int64),
        ),
    )


def test_real_replay_topology_preserves_dataset_provenance() -> None:
    physical, regime = resolve_replay_topologies(
        _data(), _config(), ReplayTopologySpec(mode="real")
    )

    assert regime is not None
    selected = regime.sample(episode=7, split="train")
    assert selected.origin == "dataset_nonvirtual"
    assert selected.provenance["source"]["dataset"] == "topology-fixture"
    assert selected.provenance["source"]["graph_provenance"] == "fixture/edges.csv"
    assert topology_sha256(physical) == selected.graph_hash


def test_virtual_replay_uses_held_out_family_only_for_test() -> None:
    spec = ReplayTopologySpec(
        mode="seeded_virtual",
        train_families=("ring", "random_connected"),
        held_out_families=("star",),
        topology_seed=29,
    )
    physical, regime = resolve_replay_topologies(_data(with_edges=False), _config(), spec)

    assert physical.num_nodes == 4
    assert regime is not None
    assert regime.sample(3, split="train").family in spec.train_families
    assert regime.sample(3, split="test").family == "star"
    assert regime.sample(3, split="test").graph_hash == regime.sample(3, split="test").graph_hash


def test_virtual_view_edges_do_not_masquerade_as_real_or_hybrid() -> None:
    data = _data()
    data.metadata.update(
        graph_provenance="seeded_virtual:random_connected:seed=23",
        topology_claim="communication_domain_randomization_not_physical_geometry",
    )
    assert has_explicit_real_topology(data) is False

    _, regime = resolve_replay_topologies(
        data,
        _config(),
        ReplayTopologySpec(
            mode="seeded_virtual",
            train_families=("ring",),
            held_out_families=("star",),
        ),
    )
    assert regime is not None
    assert regime.sample(7, split="train").origin == "seeded_virtual"

    with pytest.raises(ValueError, match="non-empty dataset real graph"):
        resolve_replay_topologies(
            data,
            _config(),
            ReplayTopologySpec(
                mode="episode_hybrid",
                train_families=("ring",),
                held_out_families=("star",),
            ),
        )


def test_hybrid_requires_real_edges_and_selects_whole_graph() -> None:
    spec = ReplayTopologySpec(
        mode="episode_hybrid",
        train_families=("ring",),
        held_out_families=("star",),
        virtual_probability=0.5,
    )
    with pytest.raises(ValueError, match="non-empty dataset real graph"):
        resolve_replay_topologies(_data(with_edges=False), _config(), spec)

    physical, regime = resolve_replay_topologies(_data(), _config(), spec)
    assert regime is not None
    selections = [regime.sample(episode, split="train") for episode in range(12)]
    assert {item.origin for item in selections} == {
        "dataset_nonvirtual",
        "seeded_virtual",
    }
    for item in selections:
        if item.origin == "dataset_nonvirtual":
            assert item.graph_hash == topology_sha256(physical)
        else:
            assert item.family == "ring"
        assert item.provenance["composition"] == "whole_episode_single_origin_no_edge_mixing"


def test_real_graph_refuses_silent_mailbox_truncation() -> None:
    cfg = _config()
    cfg["graph"]["max_neighbors"] = 1

    with pytest.raises(ValueError, match="refusing to truncate"):
        resolve_replay_topologies(_data(), cfg, ReplayTopologySpec(mode="real"))


def test_real_graph_refuses_invalid_edges_instead_of_misreporting_count() -> None:
    data = _data()
    data.edge_index = np.asarray([[0, 9], [1, 2]], dtype=np.int64)
    data.edge_weight = np.ones(2, dtype=np.float32)

    with pytest.raises(ValueError, match="out-of-range"):
        resolve_replay_topologies(data, _config(), ReplayTopologySpec(mode="real"))


def test_schedule_hash_covers_each_episode_graph_but_not_resource_cost() -> None:
    spec = ReplayTopologySpec(
        mode="seeded_virtual",
        train_families=("ring", "random_connected"),
        held_out_families=("star",),
        topology_seed=31,
    )
    common = dict(
        data=_data(),
        cfg=_config(),
        split="train",
        seeds=[7, 13],
        horizon=3,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        topology_spec=spec,
    )
    baseline = build_replay_schedule_manifest(
        **common, resource_coefficient=0.0, resource_weights=(1, 1, 1, 1, 1)
    )
    measured = build_replay_schedule_manifest(
        **common, resource_coefficient=0.5, resource_weights=(1, 2, 3, 4, 5)
    )

    assert baseline["sha256"] == measured["sha256"]
    assert baseline["resource_cost"] != measured["resource_cost"]
    hashes = [row["policy_topology_hash"] for row in baseline["episodes"]]
    assert all(len(value) == 64 for value in hashes)
    assert all(row["policy_topology_manifest"]["regime"] == "seeded_virtual" for row in baseline["episodes"])
