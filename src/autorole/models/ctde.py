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
    """Permutation-invariant training-only critic over a variable node set."""

    def __init__(self, cfg: Dict, global_feature_dim: int = 0):
        super().__init__()
        sensor_dim = int(cfg["model"]["sensor_dim"])
        hidden_dim = max(32, int(cfg["model"]["hidden_dim"]) * 2)
        self.global_feature_dim = int(global_feature_dim)
        self.node_encoder = nn.Sequential(
            nn.Linear(sensor_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1 + self.global_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_sensor, global_mask, global_features=None, node_mask=None):
        if global_sensor.ndim != 3 or global_mask.shape != global_sensor.shape:
            raise ValueError("global sensor and mask must both have shape [batch, nodes, channels]")
        batch = global_sensor.shape[0]
        observed = (global_mask > 0).to(global_sensor.dtype)
        encoded = self.node_encoder(torch.cat([global_sensor * observed, observed], dim=-1))
        if node_mask is None:
            node_mask = observed.any(dim=-1)
        if node_mask.shape != global_sensor.shape[:2]:
            raise ValueError("node mask must have shape [batch, nodes]")
        active = node_mask.to(
            device=global_sensor.device, dtype=global_sensor.dtype
        ).unsqueeze(-1)
        count = active.sum(dim=1).clamp_min(1.0)
        mean = (encoded * active).sum(dim=1) / count
        maximum = encoded.masked_fill(active <= 0, float("-inf")).max(dim=1).values
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        parts = [mean, maximum, torch.log1p(count)]
        if self.global_feature_dim:
            if global_features is None:
                global_features = torch.zeros(
                    batch,
                    self.global_feature_dim,
                    dtype=global_sensor.dtype,
                    device=global_sensor.device,
                )
            flattened = global_features.to(
                device=global_sensor.device, dtype=global_sensor.dtype
            ).reshape(batch, -1)
            if flattened.shape[-1] != self.global_feature_dim:
                raise ValueError(
                    f"expected {self.global_feature_dim} global features, "
                    f"got {flattened.shape[-1]}"
                )
            parts.append(flattened)
        elif global_features is not None and global_features.numel():
            raise ValueError("critic was constructed without global features")
        return self.value_head(torch.cat(parts, dim=-1))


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
