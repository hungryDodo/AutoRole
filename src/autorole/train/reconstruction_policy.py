"""Host CTDE gate actor around frozen deployable QAT reconstruction content."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, Mapping

import torch
from torch import nn
from torch.distributions import Beta, Independent

from autorole.models.cell import AutoRoleCell


@dataclass
class ReconstructionPolicyOutput:
    hidden: torch.Tensor
    distribution: Independent
    outgoing: torch.Tensor
    task_output: torch.Tensor
    gate_mean: torch.Tensor
    role_latent: torch.Tensor

    @property
    def task_probability(self) -> torch.Tensor:
        """Compatibility alias for the environment action adapter."""

        return self.task_output


class ReconstructionRolePolicy(nn.Module):
    """Optimize scheduling gates without changing QAT task/message content."""

    actor_observation_fields = (
        "sensor",
        "sensor_mask",
        "hidden",
        "mailbox_message",
        "mailbox_metadata",
    )

    def __init__(
        self,
        cfg: Dict,
        *,
        role_mode: str,
        concentration: float,
        state_dict: Mapping[str, torch.Tensor],
        latent_dim: int = 5,
    ):
        super().__init__()
        if role_mode not in {"direct", "latent"}:
            raise ValueError("role_mode must be direct or latent")
        if concentration <= 0:
            raise ValueError("concentration must be positive")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        model_cfg = cfg.get("model", {})
        if model_cfg.get("quantization", {}).get("mode") != "qat_q7":
            raise ValueError("reconstruction CTDE requires a QAT-Q7 parent")
        if int(model_cfg.get("task_dim", 0)) != 1:
            raise ValueError("reconstruction CTDE requires task_dim=1")
        if cfg.get("roles", {}).get("mode") != "continuous":
            raise ValueError("reconstruction CTDE requires continuous roles")
        if int(model_cfg.get("role_count", 5)) != 5:
            raise ValueError("reconstruction CTDE requires five resource gates")

        self.cell = AutoRoleCell(cfg)
        self.cell.load_state_dict(state_dict, strict=True)
        for parameter in self.cell.parameters():
            parameter.requires_grad_(False)
        self.cell.eval()
        self.role_mode = role_mode
        self.latent_dim = int(latent_dim)
        self.concentration = float(concentration)
        self.gate_head: nn.Linear | None = None
        self.role_encoder: nn.Linear | None = None
        self.role_decoder: nn.Linear | None = None
        if role_mode == "direct":
            self.gate_head = deepcopy(self.cell.role_head)
            for parameter in self.gate_head.parameters():
                parameter.requires_grad_(True)
        else:
            self.role_encoder = nn.Linear(self.cell.hidden_dim, self.latent_dim)
            self.role_decoder = nn.Linear(self.latent_dim, 5)
            self._initialize_latent_path()

    @torch.no_grad()
    def _initialize_latent_path(self) -> None:
        assert self.role_encoder is not None and self.role_decoder is not None
        source = self.cell.role_head
        self.role_encoder.weight.zero_()
        self.role_encoder.bias.zero_()
        self.role_decoder.weight.zero_()
        self.role_decoder.bias.copy_(source.bias)
        width = min(self.latent_dim, source.out_features)
        if self.latent_dim >= source.out_features:
            self.role_encoder.weight[:width].copy_(source.weight)
            self.role_encoder.bias[:width].copy_(source.bias)
            self.role_decoder.bias.zero_()
            self.role_decoder.weight[:, :width].copy_(
                torch.eye(width, device=source.weight.device)
            )
            return
        left, values, right = torch.linalg.svd(source.weight, full_matrices=False)
        self.role_encoder.weight.copy_(right[:width])
        self.role_decoder.weight.copy_(left[:, :width] * values[:width])

    def train(self, mode: bool = True):
        super().train(mode)
        self.cell.eval()
        return self

    def reset(self) -> None:
        self.cell.reset_head_execution_schedule()

    def step(
        self,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        hidden: torch.Tensor,
        mailbox_message: torch.Tensor,
        mailbox_metadata: torch.Tensor,
    ) -> ReconstructionPolicyOutput:
        with torch.no_grad():
            next_hidden, _, outgoing, task = self.cell.forward_step(
                sensor,
                sensor_mask,
                hidden,
                mailbox_message,
                mailbox_metadata,
            )
        actor_hidden = next_hidden.detach()
        if self.gate_head is not None:
            role_latent = torch.tanh(self.gate_head(actor_hidden))
            centered = role_latent
        else:
            assert self.role_encoder is not None and self.role_decoder is not None
            role_latent = torch.tanh(self.role_encoder(actor_hidden))
            centered = self.role_decoder(role_latent).clamp(-1.0, 1.0)
        gate_mean = ((centered + 1.0) * 0.5).clamp(0.01, 0.99)
        alpha = 1.0 + gate_mean * self.concentration
        beta = 1.0 + (1.0 - gate_mean) * self.concentration
        return ReconstructionPolicyOutput(
            hidden=next_hidden,
            distribution=Independent(Beta(alpha, beta), 1),
            outgoing=outgoing,
            task_output=task[..., 0],
            gate_mean=gate_mean,
            role_latent=role_latent,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]


__all__ = ["ReconstructionPolicyOutput", "ReconstructionRolePolicy"]
