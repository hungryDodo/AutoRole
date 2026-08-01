from __future__ import annotations

import numpy as np
import pytest

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.graph.regimes import RealTopology, TopologyRegime, topology_sha256
from autorole.graph.topology import named_topology
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.train.replay_evaluation import RealizedResourceCost, make_replay_env
from autorole.utils.config import load_config


def _config(node_count: int = 4, steps: int = 2) -> dict:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = node_count
    cfg["data"]["num_steps"] = steps
    cfg["model"]["sensor_dim"] = 2
    cfg["graph"]["max_neighbors"] = max(node_count - 1, 1)
    cfg["hardware"]["max_mailbox_neighbors"] = max(node_count - 1, 1)
    return cfg


def _replay_data() -> SensorGraphData:
    steps, nodes, channels = 12, 4, 2
    values = np.arange(steps * nodes * channels, dtype=np.float32).reshape(
        steps, nodes, channels
    )
    return SensorGraphData(
        x=values / values.max(),
        mask=np.ones_like(values),
        timestamps=np.arange(steps, dtype=np.float64),
        node_ids=[f"sensor-{index}" for index in range(nodes)],
        channel_names=["temperature", "vibration"],
        labels={"event": (values[..., 0] > values.mean()).astype(np.float32)},
        metadata={
            "dataset": "topology-regime-fixture",
            "expected_period_seconds": 1.0,
            "sequence_reset_indices": [0],
        },
        split=SplitInfo(
            train=np.arange(0, 4, dtype=np.int64),
            val=np.arange(4, 8, dtype=np.int64),
            test=np.arange(8, 12, dtype=np.int64),
        ),
    )


def test_static_topologies_keep_existing_reset_behavior_and_separate_manifests() -> None:
    cfg = _config()
    physical = named_topology(4, "line", max_neighbors=3)
    policy = named_topology(4, "ring", max_neighbors=3)
    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=physical,
        communication_topology=policy,
    )

    _, infos = env.reset(seed=13)

    assert env.physical_topology is physical
    assert env.communication_topology is policy
    assert env.policy_topology_selection is None
    assert env.physical_topology_hash == topology_sha256(physical)
    assert env.policy_topology_hash == topology_sha256(policy)
    assert infos["node_0"]["physical_topology_manifest"]["role"] == "physical"
    assert (
        infos["node_0"]["policy_topology_manifest"]["role"]
        == "policy_communication"
    )
    assert infos["node_0"]["policy_topology_manifest"]["source"] == "provided_static"

    regime = TopologyRegime.seeded_virtual(
        num_nodes=4,
        max_neighbors=3,
        train_families=("ring",),
    )
    with pytest.raises(ValueError, match="either a static communication topology"):
        AutoRoleParallelEnv(
            cfg,
            communication_topology=policy,
            policy_topology_regime=regime,
        )


def test_reset_uses_episode_seed_to_select_one_complete_policy_graph() -> None:
    cfg = _config()
    physical = named_topology(4, "line", max_neighbors=3)
    regime = TopologyRegime.seeded_virtual(
        num_nodes=4,
        max_neighbors=3,
        train_families=("random_connected", "ring"),
        held_out_families=("star",),
        selection_seed=29,
    )
    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=physical,
        policy_topology_regime=regime,
    )

    _, first_infos = env.reset(seed=17)
    expected = regime.sample(17, split="train")
    np.testing.assert_array_equal(
        env.communication_topology.neighbors,
        expected.topology.neighbors,
    )
    assert env.policy_topology_hash == expected.graph_hash
    assert env.policy_topology_manifest == {
        **expected.manifest(),
        "role": "policy_communication",
    }
    assert env.physical_topology_hash == topology_sha256(physical)
    assert first_infos["node_0"]["physical_topology_hash"] != ""
    assert first_infos["node_0"]["policy_topology_hash"] == expected.graph_hash

    env.reset(seed=17)
    assert env.policy_topology_selection.seed == expected.seed
    assert env.policy_topology_hash == expected.graph_hash

    env.reset(seed=18)
    next_expected = regime.sample(18, split="train")
    assert env.policy_topology_selection.seed == next_expected.seed
    assert env.policy_topology_selection.episode == 18
    assert env.physical_topology_hash == topology_sha256(physical)


def test_hybrid_env_never_combines_real_and_virtual_edges() -> None:
    cfg = _config()
    physical = named_topology(4, "mesh", max_neighbors=3)
    measured = RealTopology(
        topology=named_topology(4, "star", max_neighbors=3),
        family="measured_fixture",
        provenance={"dataset": "fixture", "source": "edge-list"},
    )
    regime = TopologyRegime.episode_hybrid(
        measured,
        num_nodes=4,
        max_neighbors=3,
        train_families=("line", "random_connected"),
        selection_seed=101,
        virtual_probability=0.5,
    )
    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=physical,
        policy_topology_regime=regime,
    )
    origins = set()

    for episode_seed in range(32):
        env.reset(seed=episode_seed)
        expected = regime.sample(episode_seed, split="train")
        origins.add(env.policy_topology_selection.origin)
        np.testing.assert_array_equal(
            env.communication_topology.neighbors,
            expected.topology.neighbors,
        )
        assert env.policy_topology_hash == expected.graph_hash
        assert (
            env.policy_topology_manifest["provenance"]["composition"]
            == "whole_episode_single_origin_no_edge_mixing"
        )

    assert origins == {"dataset_nonvirtual", "seeded_virtual"}


def test_replay_helper_keeps_physical_graph_and_samples_policy_graph_by_split() -> None:
    cfg = _config()
    data = _replay_data()
    physical = named_topology(4, "line", max_neighbors=3)
    regime = TopologyRegime.seeded_virtual(
        num_nodes=4,
        max_neighbors=3,
        train_families=("ring",),
        held_out_families=("star",),
        selection_seed=7,
    )
    cost = RealizedResourceCost(0.0, int(cfg["model"]["message_dim"]))
    env = make_replay_env(
        data,
        cfg,
        split="test",
        horizon=2,
        selection_seed=3,
        topology_kind="mesh",
        topology_seed=5,
        cost_model=cost,
        physical_topology=physical,
        policy_topology_regime=regime,
    )

    _, infos = env.reset(seed=23)

    assert env.topology_split == "test"
    assert env.physical_topology_hash == topology_sha256(physical)
    assert env.policy_topology_selection.family == "star"
    assert env.policy_topology_hash != env.physical_topology_hash
    assert infos["node_0"]["replay_kind"] == "real_sensor_graph_causal"
    assert infos["node_0"]["policy_topology_manifest"]["split"] == "test"

    static_env = make_replay_env(
        data,
        cfg,
        split="all",
        horizon=2,
        selection_seed=3,
        topology_kind="line",
        topology_seed=5,
        cost_model=cost,
    )
    static_env.reset(seed=23)
    assert static_env.policy_topology_selection is None
    assert static_env.policy_topology_hash == static_env.physical_topology_hash

    with pytest.raises(ValueError, match="explicit train, val, or test split"):
        make_replay_env(
            data,
            cfg,
            split="all",
            horizon=2,
            selection_seed=3,
            topology_kind="line",
            topology_seed=5,
            cost_model=cost,
            policy_topology_regime=regime,
        )
