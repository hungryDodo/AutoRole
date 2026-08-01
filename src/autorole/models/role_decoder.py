from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict

import torch
from torch import nn


ACTION_NAMES = ("sensing", "communication", "compute", "message", "task")


def legacy_action_table_q8(cfg: Dict) -> torch.Tensor:
    """Build the firmware-exported legacy scheduler table in unsigned Q8.

    Period and receive-window gates intentionally use integer division. Legacy
    transmission probabilities use the historical Q0.8 encoding (scale 256,
    half-up for non-negative values) and then saturate to the q8 gate range.
    Keeping this conversion in one place prevents Python, export, and firmware
    from silently assigning different behavior to the same discrete role.
    """

    rows: list[list[int]] = []
    roles = cfg["roles"]
    for role_name in roles["names"]:
        behavior = roles["behavior"][role_name]
        sample_period = max(int(behavior["sample_period"]), 1)
        infer_period = max(int(behavior["infer_period"]), 1)
        rx_window_ms = max(int(behavior["rx_window_ms"]), 0)
        tx_probability = min(max(float(behavior["tx_prob"]), 0.0), 1.0)
        tx_q8 = min(255, int(math.floor(tx_probability * 256.0 + 0.5)))
        rows.append(
            [
                255 // sample_period,
                255 if rx_window_ms >= 16 else rx_window_ms * 255 // 16,
                255 // infer_period,
                tx_q8,
                tx_q8,
            ]
        )
    return torch.tensor(rows, dtype=torch.uint8)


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
        # The deployed int8 latent q maps to the uint8 gate q + 128. Dividing
        # by 255 (rather than 2) keeps QAT forward values exactly traceable.
        return RoleActionTensor(((latent * 128.0 + 128.0) / 255.0).clamp(0.0, 1.0))


class LegacyDiscreteRoleDecoder(nn.Module):
    """Discrete role behavior retained as an explicit baseline."""

    def __init__(self, cfg: Dict):
        super().__init__()
        action_q8 = legacy_action_table_q8(cfg)
        self.register_buffer("action_table", action_q8.to(torch.float32) / 255.0)

    @property
    def action_table_q8(self) -> torch.Tensor:
        return torch.round(self.action_table * 255.0).to(torch.uint8)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # The table is a deterministic config/export contract, not a learned
        # parameter. Accept historical checkpoints that persisted its older
        # floating representation, but never let one override the current cfg.
        key = prefix + "action_table"
        if key in state_dict:
            state_dict[key] = self.action_table.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, role_logits: torch.Tensor) -> RoleActionTensor:
        if role_logits.shape[-1] != self.action_table.shape[0]:
            raise ValueError("role logit count does not match the legacy role table")
        probabilities = torch.softmax(role_logits, dim=-1)
        hard = torch.nn.functional.one_hot(
            torch.argmax(role_logits, dim=-1), num_classes=self.action_table.shape[0]
        ).to(role_logits.dtype)
        selection = probabilities + (hard - probabilities).detach()
        return RoleActionTensor(selection @ self.action_table)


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
    "legacy_action_table_q8",
]
