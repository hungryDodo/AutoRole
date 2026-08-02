"""Shared local gate policy and local critic for real-data PPO experiments."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from typing import Dict, Mapping

import torch
from torch import nn
from torch.distributions import Beta, Independent

from autorole.models.cell import AutoRoleCell
from autorole.models.conditional_execution import ConditionalHeadExecution


ROLE_INTERVENTIONS = (
    "normal",
    "freeze_latent",
    "shuffle_latent",
    "zero_latent",
    "neutral_gates",
    "all_off_gates",
    "all_on_gates",
)


@dataclass
class ReplayPolicyOutput:
    hidden: torch.Tensor
    distribution: Independent
    outgoing: torch.Tensor
    task_probability: torch.Tensor
    gate_mean: torch.Tensor
    raw_role: torch.Tensor
    used_role: torch.Tensor


class ReplayRolePolicy(nn.Module):
    """Host-side stochastic gate wrapper around the deployable local cell.

    The supervised trunk/task/message heads are frozen, including a private copy of
    the warm-start role head used only for fixed message content. PPO therefore
    optimizes stochastic scheduling gates and does not silently change an action
    whose likelihood is absent from the objective.

    * ``direct`` maps local hidden state directly to five centred gates.
    * ``latent`` maps hidden state to a configurable role vector, then decodes gates.

    A five-dimensional latent starts exactly equal to the direct warm start. Other
    dimensions use a deterministic low-rank/zero-padded initialization. The learned
    decoder is host-research-only until a winning form is exported and integer-tested.
    """

    def __init__(
        self,
        cfg: Dict,
        *,
        role_mode: str,
        latent_dim: int = 5,
        concentration: float = 8.0,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ):
        super().__init__()
        if role_mode not in {"direct", "latent"}:
            raise ValueError("role_mode must be direct or latent")
        if concentration <= 0:
            raise ValueError("concentration must be positive")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if cfg.get("roles", {}).get("mode") != "continuous":
            raise ValueError("real replay PPO requires roles.mode=continuous")
        if ConditionalHeadExecution.from_config(cfg).enabled:
            raise ValueError(
                "replay PPO does not yet optimize the scheduled conditional-head contract"
            )
        if cfg.get("model", {}).get("quantization", {}).get("mode", "float") != "float":
            raise ValueError("replay PPO currently requires a float warm-start checkpoint")
        if int(cfg["model"]["task_dim"]) != 2:
            raise ValueError("real replay PPO currently supports binary task_dim=2")
        role_count = int(cfg["model"].get("role_count", 5))
        if role_count != 5:
            raise ValueError("resource gate comparison requires five role outputs")

        self.cell = AutoRoleCell(cfg)
        if state_dict is not None:
            self.cell.load_state_dict(state_dict, strict=True)
        self.role_mode = role_mode
        self.latent_dim = int(latent_dim)
        self.concentration = float(concentration)
        for parameter in self.cell.parameters():
            parameter.requires_grad_(False)

        self.gate_head: nn.Linear | None = None
        self.role_encoder: nn.Linear | None = None
        self.role_decoder: nn.Linear | None = None
        if role_mode == "direct":
            self.gate_head = deepcopy(self.cell.role_head)
            for parameter in self.gate_head.parameters():
                parameter.requires_grad_(True)
        else:
            self.role_encoder = nn.Linear(self.cell.hidden_dim, self.latent_dim)
            self.role_decoder = nn.Linear(self.latent_dim, role_count)
            self._initialize_latent_path()

    @torch.no_grad()
    def _initialize_latent_path(self) -> None:
        assert self.role_encoder is not None and self.role_decoder is not None
        source = self.cell.role_head
        self.role_encoder.weight.zero_()
        self.role_encoder.bias.zero_()
        self.role_decoder.weight.zero_()
        self.role_decoder.bias.zero_()
        if self.latent_dim >= source.out_features:
            self.role_encoder.weight[: source.out_features].copy_(source.weight)
            self.role_encoder.bias[: source.out_features].copy_(source.bias)
            self.role_decoder.weight[:, : source.out_features].copy_(
                torch.eye(source.out_features, device=source.weight.device)
            )
            return
        left, values, right = torch.linalg.svd(source.weight, full_matrices=False)
        width = self.latent_dim
        self.role_encoder.weight.copy_(right[:width])
        self.role_decoder.weight.copy_(left[:, :width] * values[:width])
        self.role_decoder.bias.copy_(source.bias)

    def _state_step(
        self,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        hidden: torch.Tensor,
        mailbox_message: torch.Tensor,
        mailbox_metadata: torch.Tensor,
    ) -> torch.Tensor:
        observed = (sensor_mask > 0).to(sensor.dtype)
        encoded_sensor = self.cell.sensor_encoder(
            torch.cat([sensor * observed, observed], dim=-1)
        )
        aggregate = self.cell.aggregate(mailbox_message, mailbox_metadata)
        delta = self.cell.state_update(
            torch.cat([hidden, encoded_sensor, aggregate], dim=-1)
        )
        return torch.tanh(hidden + delta)

    def _intervene(
        self,
        raw_role: torch.Tensor,
        *,
        intervention: str,
        frozen_role: torch.Tensor | None,
        permutation: torch.Tensor | None,
    ) -> torch.Tensor:
        if intervention not in ROLE_INTERVENTIONS:
            raise ValueError(f"unknown role intervention: {intervention}")
        if self.role_mode == "direct" and intervention not in {
            "normal",
            "all_on_gates",
        }:
            raise ValueError("role interventions apply only to the latent policy")
        if intervention in {"normal", "all_on_gates"}:
            return raw_role
        if intervention in {"zero_latent", "neutral_gates", "all_off_gates"}:
            return torch.zeros_like(raw_role)
        if intervention == "freeze_latent":
            if frozen_role is None:
                return raw_role
            if frozen_role.shape != raw_role.shape:
                raise ValueError("freeze intervention requires a shape-matched frozen_role")
            return frozen_role
        if permutation is None or permutation.ndim != 1:
            raise ValueError("shuffle intervention requires a one-dimensional permutation")
        if permutation.numel() != raw_role.shape[1]:
            raise ValueError("shuffle permutation must contain one index per node")
        return raw_role.index_select(1, permutation.to(raw_role.device))

    def step(
        self,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        hidden: torch.Tensor,
        mailbox_message: torch.Tensor,
        mailbox_metadata: torch.Tensor,
        *,
        intervention: str = "normal",
        frozen_role: torch.Tensor | None = None,
        permutation: torch.Tensor | None = None,
    ) -> ReplayPolicyOutput:
        next_hidden = self._state_step(
            sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata
        )
        if self.gate_head is not None:
            raw_role = torch.tanh(self.gate_head(next_hidden))
        else:
            assert self.role_encoder is not None
            raw_role = torch.tanh(self.role_encoder(next_hidden))
        used_role = self._intervene(
            raw_role,
            intervention=intervention,
            frozen_role=frozen_role,
            permutation=permutation,
        )
        if self.role_decoder is None:
            centred_gates = used_role
        else:
            centred_gates = self.role_decoder(used_role).clamp(-1.0, 1.0)
        gate_mean = ((centred_gates + 1.0) * 0.5).clamp(0.0, 1.0)
        if intervention == "neutral_gates":
            gate_mean = torch.full_like(gate_mean, 0.5)
        elif intervention == "all_off_gates":
            gate_mean = torch.zeros_like(gate_mean)
        elif intervention == "all_on_gates":
            gate_mean = torch.ones_like(gate_mean)
        distribution_mean = gate_mean.clamp(0.01, 0.99)
        alpha = 1.0 + distribution_mean * self.concentration
        beta = 1.0 + (1.0 - distribution_mean) * self.concentration
        distribution = Independent(Beta(alpha, beta), 1)
        message_condition = self.cell.role_head(next_hidden).clamp(-1.0, 1.0).detach()
        outgoing = torch.tanh(
            self.cell.msg_head(torch.cat([next_hidden, message_condition], dim=-1))
        )
        task_logits = self.cell.task_head(next_hidden)
        task_probability = torch.softmax(task_logits, dim=-1)[..., 1]
        return ReplayPolicyOutput(
            hidden=next_hidden,
            distribution=distribution,
            outgoing=outgoing,
            task_probability=task_probability,
            gate_mean=gate_mean,
            raw_role=raw_role,
            used_role=used_role,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]


class LocalValueCritic(nn.Module):
    """Shared IPPO critic that receives only each node's local sensor and mask."""

    def __init__(self, cfg: Dict):
        super().__init__()
        sensor_dim = int(cfg["model"]["sensor_dim"])
        hidden_dim = max(32, int(cfg["model"]["hidden_dim"]) * 2)
        self.network = nn.Sequential(
            nn.Linear(sensor_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sensor: torch.Tensor, sensor_mask: torch.Tensor) -> torch.Tensor:
        if sensor.ndim != 3 or sensor_mask.shape != sensor.shape:
            raise ValueError("local critic inputs must have shape [batch, nodes, channels]")
        observed = (sensor_mask > 0).to(sensor.dtype)
        return self.network(torch.cat([sensor * observed, observed], dim=-1)).squeeze(-1)


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def trainable_parameter_fingerprint(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        if not parameter.requires_grad:
            continue
        value = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


__all__ = [
    "LocalValueCritic",
    "ROLE_INTERVENTIONS",
    "ReplayPolicyOutput",
    "ReplayRolePolicy",
    "trainable_parameter_fingerprint",
    "trainable_parameter_count",
]
