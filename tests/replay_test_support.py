"""Shared deterministic fixtures for replay-policy tests."""

from __future__ import annotations

import numpy as np
import torch

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config


def replay_config() -> dict:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"].update(num_nodes=3, num_steps=24)
    cfg["model"].update(
        sensor_dim=2,
        hidden_dim=8,
        message_dim=4,
        task_dim=2,
        sensor_embed_dim=8,
        msg_embed_dim=8,
        role_count=5,
        role_latent_dim=5,
        state_depth=2,
    )
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    return cfg


def replay_data() -> SensorGraphData:
    rng = np.random.default_rng(19)
    values = rng.normal(size=(24, 3, 2)).astype(np.float32)
    labels = (np.arange(24)[:, None] % 3 == 0).astype(np.float32)
    labels = np.repeat(labels, 3, axis=1)
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(24, dtype=np.float64),
        node_ids=["node-0", "node-1", "node-2"],
        channel_names=["temperature", "particulate"],
        labels={"event": labels},
        metadata={
            "dataset": "replay_ppo_fixture",
            "groups_by_time": ["train-run"] * 12
            + ["val-run"] * 6
            + ["test-run"] * 6,
            "sequence_reset_indices": [0, 12, 18],
        },
        split=SplitInfo(
            train=np.arange(0, 12, dtype=np.int64),
            val=np.arange(12, 18, dtype=np.int64),
            test=np.arange(18, 24, dtype=np.int64),
        ),
    )


def warm_start(cfg: dict) -> dict[str, torch.Tensor]:
    torch.manual_seed(29)
    return AutoRoleCell(cfg).state_dict()


def binary_segment_data() -> SensorGraphData:
    data = replay_data()
    data.labels["event"][:6] = 0
    data.labels["event"][6:12] = 1
    data.labels["event"][12:15] = 0
    data.labels["event"][15:18] = 1
    data.metadata["groups_by_time"] = (
        ["train-normal"] * 6
        + ["train-fault"] * 6
        + ["val-normal"] * 3
        + ["val-fault"] * 3
        + ["test-run"] * 6
    )
    data.metadata["sequence_reset_indices"] = [0, 6, 12, 15, 18]
    return data


def policy_inputs(_cfg: dict | None = None):
    torch.manual_seed(31)
    sensor = torch.randn(2, 3, 2)
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(2, 3, 8)
    messages = torch.randn(2, 3, 2, 4)
    metadata = torch.ones(2, 3, 2, 4)
    return sensor, mask, hidden, messages, metadata


__all__ = [
    "binary_segment_data",
    "policy_inputs",
    "replay_config",
    "replay_data",
    "warm_start",
]
