"""Exact-forward, differentiable-backward duty-cycle scheduler for host training."""

from __future__ import annotations

import torch

from autorole.sim.role_schedule import ACTION_NAMES


class _ExactForwardSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, hard: torch.Tensor) -> torch.Tensor:
        smooth = torch.sigmoid(logits)
        ctx.save_for_backward(smooth)
        return hard.clone()

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        (smooth,) = ctx.saved_tensors
        return gradient * smooth * (1.0 - smooth), None


def exact_forward_sigmoid(hard: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Return hard bits exactly while differentiating as sigmoid(logits)."""

    return _ExactForwardSigmoid.apply(logits, hard)


class _ExactForwardSelect(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, mask: torch.Tensor, enabled: torch.Tensor, disabled: torch.Tensor
    ) -> torch.Tensor:
        hard = mask > 0.5
        ctx.save_for_backward(hard, enabled, disabled)
        return torch.where(hard, enabled, disabled)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        hard, enabled, disabled = ctx.saved_tensors
        hard_float = hard.to(gradient.dtype)
        return (
            gradient * (enabled - disabled),
            gradient * hard_float,
            gradient * (1.0 - hard_float),
        )


def exact_forward_select(
    mask: torch.Tensor, enabled: torch.Tensor, disabled: torch.Tensor
) -> torch.Tensor:
    """Select exactly by hard mask while retaining a mask derivative."""

    if mask.shape != enabled.shape or enabled.shape != disabled.shape:
        raise ValueError("exact-forward select inputs must have identical shapes")
    return _ExactForwardSelect.apply(mask, enabled, disabled)


class StraightThroughDutyCycleScheduler:
    """Match deployment active bits while using a smooth threshold derivative."""

    def __init__(self, node_count: int, *, temperature: float = 0.1):
        if node_count <= 0:
            raise ValueError("node_count must be positive")
        if temperature <= 0:
            raise ValueError("straight-through temperature must be positive")
        self.node_count = int(node_count)
        self.temperature = float(temperature)
        self._credit: torch.Tensor | None = None

    def reset(self) -> None:
        self._credit = None

    @property
    def credit(self) -> torch.Tensor | None:
        return self._credit

    def step(self, gates: torch.Tensor) -> torch.Tensor:
        if gates.shape != (self.node_count, len(ACTION_NAMES)):
            raise ValueError(
                f"role_action gates must have shape {(self.node_count, len(ACTION_NAMES))}"
            )
        if not torch.is_floating_point(gates) or not torch.isfinite(gates).all():
            raise ValueError("role_action gates must be finite floating-point values")
        if torch.any(gates < 0.0) or torch.any(gates > 1.0):
            raise ValueError("role_action gates must be in [0,1]")
        if self._credit is None:
            self._credit = torch.zeros_like(gates)
        elif self._credit.device != gates.device or self._credit.dtype != gates.dtype:
            raise ValueError("scheduler gates changed device or dtype without reset")
        accumulated = self._credit + gates
        hard = (accumulated >= (1.0 - 1e-12)).to(gates.dtype)
        active = exact_forward_sigmoid(
            hard, (accumulated - 1.0) / self.temperature
        )
        self._credit = accumulated - active
        return active


__all__ = [
    "StraightThroughDutyCycleScheduler",
    "exact_forward_select",
    "exact_forward_sigmoid",
]
