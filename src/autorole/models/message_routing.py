"""Export-compatible role routing for outgoing Q7 messages."""

from __future__ import annotations

import math

import torch
from torch import nn

from autorole.models.quant import Q7_DENOMINATOR, fake_quant_q7, q7_linear


AFFINE_ROLE_CONDITIONED_V1 = "affine_role_conditioned_v1"
HARD_DUAL_EXPERT_V1 = "hard_dual_expert_v1"
ROLE_GATED_RESIDUAL_V1 = "role_gated_residual_v1"


def message_head_mode_from_config(cfg: dict) -> str:
    mode = str(cfg.get("model", {}).get("message_head_mode", AFFINE_ROLE_CONDITIONED_V1))
    if mode not in {
        AFFINE_ROLE_CONDITIONED_V1,
        HARD_DUAL_EXPERT_V1,
        ROLE_GATED_RESIDUAL_V1,
    }:
        raise ValueError(f"unknown model.message_head_mode: {mode}")
    return mode


class HardDualExpertMessageHead(nn.Module):
    """Select one of two shared message experts with a hard role comparison.

    A two-logit Q7 router consumes the continuous role, then deployment selects
    the first argmax (including ties). Training uses a sigmoid surrogate only
    for its gradient; the forward value remains the exact hard bit. The router
    is deliberately separate from all five resource-action coordinates.
    """

    def __init__(
        self,
        hidden_dim: int,
        role_count: int,
        message_dim: int,
        *,
        temperature: float,
    ):
        super().__init__()
        if hidden_dim <= 0 or role_count < 2 or message_dim <= 0:
            raise ValueError("hard dual-expert message dimensions are invalid")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("model.message_route_temperature must be finite and positive")
        self.hidden_dim = int(hidden_dim)
        self.role_count = int(role_count)
        self.out_features = int(message_dim)
        self.temperature = float(temperature)
        self.router = nn.Linear(self.role_count, 2)
        self.expert0 = nn.Linear(self.hidden_dim, self.out_features)
        self.expert1 = nn.Linear(self.hidden_dim, self.out_features)

    def _split(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = self.hidden_dim + self.role_count
        if inputs.shape[-1] != expected:
            raise ValueError(f"hard dual-expert input must have final dimension {expected}")
        return inputs[..., : self.hidden_dim], inputs[..., self.hidden_dim :]

    def selector(self, route_logits: torch.Tensor) -> torch.Tensor:
        if route_logits.shape[-1] != 2:
            raise ValueError("hard dual-expert router must emit two logits")
        difference = route_logits[..., 0] - route_logits[..., 1]
        hard = (difference >= 0).to(route_logits.dtype)
        soft = torch.sigmoid(difference / self.temperature)
        return soft + (hard - soft).detach()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, role_signal = self._split(inputs)
        selector = self.selector(self.router(role_signal)).unsqueeze(-1)
        first = self.expert0(hidden)
        second = self.expert1(hidden)
        return selector * first + (1.0 - selector) * second

    def q7_forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, role_signal = self._split(inputs)
        route_logits = q7_linear(role_signal, self.router, relu=False)
        selector = self.selector(route_logits).unsqueeze(-1)
        first = q7_linear(hidden, self.expert0, relu=False)
        second = q7_linear(hidden, self.expert1, relu=False)
        # The exact forward selector is 0/1, so selecting Q7 expert bytes needs
        # no additional requantization in Python or firmware.
        return selector * first + (1.0 - selector) * second


class RoleGatedResidualMessageHead(nn.Module):
    """Add a continuously role-gated residual to a shared base message.

    The message action coordinate maps the deployed signed Q7 role byte ``q``
    to the unsigned Q8 gate ``q + 128``. QAT uses a denominator-255 multiply
    with magnitude rounding and a saturating Q7 add. The exact forward is
    retained with a straight-through gradient, so both branches and the gate
    remain trainable without a hard expert-selection dead zone.
    """

    def __init__(self, hidden_dim: int, role_count: int, message_dim: int):
        super().__init__()
        if hidden_dim <= 0 or role_count <= 0 or message_dim <= 0:
            raise ValueError("role-gated residual message dimensions are invalid")
        self.hidden_dim = int(hidden_dim)
        self.role_count = int(role_count)
        self.out_features = int(message_dim)
        self.gate_index = 3 % self.role_count
        self.base = nn.Linear(self.hidden_dim, self.out_features)
        self.residual = nn.Linear(self.hidden_dim, self.out_features)

    def _split(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = self.hidden_dim + self.role_count
        if inputs.shape[-1] != expected:
            raise ValueError(
                f"role-gated residual input must have final dimension {expected}"
            )
        return inputs[..., : self.hidden_dim], inputs[..., self.hidden_dim :]

    def gate(self, role_signal: torch.Tensor) -> torch.Tensor:
        role_coordinate = role_signal[..., self.gate_index]
        return ((role_coordinate * Q7_DENOMINATOR + 128.0) / 255.0).clamp(
            0.0, 1.0
        )

    @staticmethod
    def _q7_q8_residual_add(
        base: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        base_q7 = fake_quant_q7(base)
        residual_q7 = fake_quant_q7(residual)
        gate_q8 = torch.round(gate * 255.0).clamp(0.0, 255.0)
        base_int = torch.round(base_q7 * Q7_DENOMINATOR)
        residual_int = torch.round(residual_q7 * Q7_DENOMINATOR)
        scaled_int = torch.sign(residual_int) * torch.floor(
            (torch.abs(residual_int) * gate_q8.unsqueeze(-1) + 127.0) / 255.0
        )
        exact = (base_int + scaled_int).clamp(-128.0, 127.0) / Q7_DENOMINATOR
        surrogate = base_q7 + residual_q7 * gate.unsqueeze(-1)
        return surrogate + (exact - surrogate).detach()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, role_signal = self._split(inputs)
        gate = self.gate(role_signal)
        return self.base(hidden) + gate.unsqueeze(-1) * self.residual(hidden)

    def q7_forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, role_signal = self._split(inputs)
        base = q7_linear(hidden, self.base, relu=False)
        residual = q7_linear(hidden, self.residual, relu=False)
        return self._q7_q8_residual_add(base, residual, self.gate(role_signal))

def build_message_head(cfg: dict, hidden_dim: int, role_count: int, message_dim: int) -> nn.Module:
    mode = message_head_mode_from_config(cfg)
    if mode == AFFINE_ROLE_CONDITIONED_V1:
        return nn.Linear(hidden_dim + role_count, message_dim)
    if str(cfg.get("roles", {}).get("mode", "legacy_discrete")) != "continuous":
        raise ValueError(f"{mode} message routing requires continuous role mode")
    if mode == ROLE_GATED_RESIDUAL_V1:
        return RoleGatedResidualMessageHead(hidden_dim, role_count, message_dim)
    temperature_raw = cfg.get("model", {}).get("message_route_temperature", 0.1)
    if isinstance(temperature_raw, bool):
        raise ValueError("model.message_route_temperature must be finite and positive")
    try:
        temperature = float(temperature_raw)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "model.message_route_temperature must be finite and positive"
        ) from error
    return HardDualExpertMessageHead(
        hidden_dim,
        role_count,
        message_dim,
        temperature=temperature,
    )


__all__ = [
    "AFFINE_ROLE_CONDITIONED_V1",
    "HARD_DUAL_EXPERT_V1",
    "ROLE_GATED_RESIDUAL_V1",
    "HardDualExpertMessageHead",
    "RoleGatedResidualMessageHead",
    "build_message_head",
    "message_head_mode_from_config",
]
