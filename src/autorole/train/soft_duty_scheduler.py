"""Exact-forward, differentiable-backward duty-cycle scheduler for host training."""

from __future__ import annotations

import torch

from autorole.sim.role_schedule import ACTION_NAMES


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
        smooth = torch.sigmoid((accumulated - 1.0) / self.temperature)
        active = hard + smooth - smooth.detach()
        self._credit = accumulated - active
        return active


__all__ = ["StraightThroughDutyCycleScheduler"]
