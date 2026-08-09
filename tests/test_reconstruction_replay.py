from __future__ import annotations

from copy import deepcopy

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.graph.topology import edge_index_to_topology
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.sim.reconstruction_replay import ReconstructionReplayFactory
from autorole.utils.config import load_config


def _line_edges(nodes: int) -> np.ndarray:
    edges = []
    for node in range(nodes - 1):
        edges.extend(((node, node + 1), (node + 1, node)))
    return np.asarray(edges, dtype=np.int64).T


def _data() -> SensorGraphData:
    steps, nodes = 30, 4
    source = np.arange(steps, dtype=np.float32)
    values = np.stack(
        [np.roll(source, node) for node in range(nodes)], axis=1
    )[..., None]
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values, dtype=np.float32),
        timestamps=np.arange(steps),
        node_ids=[f"n{node}" for node in range(nodes)],
        channel_names=["signal"],
        coords=np.stack(
            [np.arange(nodes, dtype=np.float32), np.zeros(nodes, dtype=np.float32)],
            axis=1,
        ),
        edge_index=_line_edges(nodes),
        metadata={
            "dataset": "reconstruction_fixture",
            "graph_provenance": "fixture_bidirectional_line",
            "sequence_reset_indices": [0, 16, 26],
        },
        split=SplitInfo(
            train=np.arange(0, 16, dtype=np.int64),
            val=np.arange(16, 26, dtype=np.int64),
            test=np.arange(26, 30, dtype=np.int64),
        ),
    )


def _cfg() -> dict:
    cfg = deepcopy(load_config("configs/continuous_role_smoke.yaml"))
    cfg["data"]["num_nodes"] = 4
    cfg["model"]["sensor_dim"] = 1
    cfg["model"]["task_dim"] = 1
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    return cfg


def test_reconstruction_factory_is_split_safe_and_exposes_only_masked_inputs() -> None:
    data = _data()
    factory = ReconstructionReplayFactory(
        data,
        split="val",
        episode_steps=4,
        mask_seed=100_023,
        selection_seed=7,
        mask_ratio=0.25,
        block_length=2,
        mask_channel=0,
    )

    first = factory(_cfg(), seed=13)
    repeated = factory(_cfg(), seed=13)

    assert factory.describe()["split"] == "val"
    assert factory.describe()["held_out_test_consulted"] is False
    assert np.all(np.isin(first.source_indices, data.split.val))
    assert not np.any(np.isin(first.source_indices, data.split.test))
    np.testing.assert_array_equal(first.source_indices, repeated.source_indices)
    np.testing.assert_array_equal(first.task_score_mask, repeated.task_score_mask)
    assert first.task_score_mask.any()
    assert np.all(first.x[..., 0][first.task_score_mask] == 0.0)
    assert np.all(first.mask[..., 0][first.task_score_mask] == 0.0)


def test_parallel_env_scores_only_reconstruction_mask_nodes() -> None:
    data = _data()
    cfg = _cfg()
    factory = ReconstructionReplayFactory(
        data,
        split="val",
        episode_steps=2,
        mask_seed=100_023,
        selection_seed=7,
        mask_ratio=0.25,
        block_length=2,
        mask_channel=0,
    )
    topology = edge_index_to_topology(data.edge_index, 4, 2)
    env = AutoRoleParallelEnv(
        cfg,
        batch_factory=factory,
        physical_topology=topology,
        communication_topology=topology,
    )
    observations, _ = env.reset(seed=19)
    batch = env.batch
    assert batch is not None
    actions = {
        agent: {
            "task": np.asarray([0.0], dtype=np.float32),
            "message": np.zeros(cfg["model"]["message_dim"], dtype=np.float32),
            "role_action": np.ones(5, dtype=np.float32),
        }
        for agent in env.possible_agents
    }

    _, rewards, _, _, infos = env.step(actions)

    score_mask = batch.task_score_mask[0]
    assert score_mask.any() and (~score_mask).any()
    for index, agent in enumerate(env.possible_agents):
        assert infos[agent]["task_score_active"] is bool(score_mask[index])
        if not score_mask[index]:
            assert infos[agent]["task_error"] == 0.0
            assert rewards[agent] == 0.0
        else:
            assert infos[agent]["task_error"] == abs(float(batch.event_region[0, index]))
