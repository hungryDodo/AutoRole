from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn

from autorole.models.cell import AutoRoleCell
from autorole.models.teacher import CentralizedTeacher


class DecentralizedActor(nn.Module):
    """Shared actor whose signature contains no global state."""

    def __init__(self, cfg: Dict):
        super().__init__()
        self.cell = AutoRoleCell(cfg)

    def forward(self, sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata):
        return self.cell.forward_step(
            sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata
        )

    def decode_role(self, role_signal):
        return self.cell.decode_role(role_signal)


class CentralizedCritic(nn.Module):
    """Training-only critic over global sensor, mask and optional global features."""

    def __init__(self, cfg: Dict, global_feature_dim: int = 0):
        super().__init__()
        node_count = int(cfg["data"]["num_nodes"])
        sensor_dim = int(cfg["model"]["sensor_dim"])
        hidden_dim = max(32, int(cfg["model"]["hidden_dim"]) * 2)
        input_dim = node_count * sensor_dim * 2 + int(global_feature_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_sensor, global_mask, global_features=None):
        batch = global_sensor.shape[0]
        parts = [global_sensor.reshape(batch, -1), global_mask.reshape(batch, -1)]
        if global_features is not None:
            parts.append(global_features.reshape(batch, -1))
        return self.net(torch.cat(parts, dim=-1))


@dataclass
class CTDEModules:
    actor: DecentralizedActor
    critic: CentralizedCritic
    teacher: CentralizedTeacher


def build_ctde_modules(cfg: Dict, global_feature_dim: int = 0) -> CTDEModules:
    return CTDEModules(
        actor=DecentralizedActor(cfg),
        critic=CentralizedCritic(cfg, global_feature_dim=global_feature_dim),
        teacher=CentralizedTeacher(cfg),
    )


__all__ = [
    "CTDEModules",
    "CentralizedCritic",
    "DecentralizedActor",
    "build_ctde_modules",
]
