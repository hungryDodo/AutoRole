from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn


ACTION_NAMES = ("sensing", "communication", "compute", "message", "task")


@dataclass(frozen=True)
class RoleActionTensor:
    """Continuous role-controlled gates with shape ``[..., 5]``."""

    gates: torch.Tensor

    def __post_init__(self) -> None:
        if self.gates.shape[-1] != len(ACTION_NAMES):
            raise ValueError(f"expected {len(ACTION_NAMES)} role action gates")

    @property
    def sensing(self) -> torch.Tensor:
        return self.gates[..., 0]

    @property
    def communication(self) -> torch.Tensor:
        return self.gates[..., 1]

    @property
    def compute(self) -> torch.Tensor:
        return self.gates[..., 2]

    @property
    def message(self) -> torch.Tensor:
        return self.gates[..., 3]

    @property
    def task(self) -> torch.Tensor:
        return self.gates[..., 4]


class ContinuousRoleDecoder(nn.Module):
    """Minimal reversible decoder for a continuous, five-dimensional role latent.

    The linear clamp matches firmware: Q7 latent ``[-128, 127]`` maps to q8 gate
    ``[0, 255]``. A learned or nonlinear decoder can replace this module without
    changing the actor or environment interfaces.
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        self.latent_dim = int(latent_dim)

    def forward(self, latent: torch.Tensor) -> RoleActionTensor:
        if latent.shape[-1] != self.latent_dim:
            raise ValueError(f"expected latent dim {self.latent_dim}, got {latent.shape[-1]}")
        if self.latent_dim < len(ACTION_NAMES):
            indices = torch.arange(len(ACTION_NAMES), device=latent.device) % self.latent_dim
            latent = latent.index_select(-1, indices)
        else:
            latent = latent[..., : len(ACTION_NAMES)]
        return RoleActionTensor(((latent + 1.0) * 0.5).clamp(0.0, 1.0))


class LegacyDiscreteRoleDecoder(nn.Module):
    """Discrete role behavior retained as an explicit baseline."""

    def __init__(self, cfg: Dict):
        super().__init__()
        rows = []
        for role_name in cfg["roles"]["names"]:
            behavior = cfg["roles"]["behavior"][role_name]
            rows.append(
                [
                    min(1.0, 1.0 / max(float(behavior["sample_period"]), 1.0)),
                    min(1.0, float(behavior["rx_window_ms"]) / 16.0),
                    min(1.0, 1.0 / max(float(behavior["infer_period"]), 1.0)),
                    min(1.0, max(0.0, float(behavior["tx_prob"]))),
                    min(1.0, max(0.0, float(behavior["tx_prob"]))),
                ]
            )
        self.register_buffer("action_table", torch.tensor(rows, dtype=torch.float32))

    def forward(self, role_logits: torch.Tensor) -> RoleActionTensor:
        if role_logits.shape[-1] != self.action_table.shape[0]:
            raise ValueError("role logit count does not match the legacy role table")
        probabilities = torch.softmax(role_logits, dim=-1)
        return RoleActionTensor(probabilities @ self.action_table)


def build_role_decoder(cfg: Dict) -> nn.Module:
    mode = cfg.get("roles", {}).get("mode", "legacy_discrete")
    if mode == "legacy_discrete":
        return LegacyDiscreteRoleDecoder(cfg)
    if mode == "continuous":
        return ContinuousRoleDecoder(int(cfg["model"].get("role_latent_dim", 5)))
    raise ValueError(f"unknown role mode: {mode}")


__all__ = [
    "ACTION_NAMES",
    "ContinuousRoleDecoder",
    "LegacyDiscreteRoleDecoder",
    "RoleActionTensor",
    "build_role_decoder",
]
