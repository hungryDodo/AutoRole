"""Train-time role holds and masked PPO objectives.

The local policy state still advances every step. Only the five resource gates are
held, and only timesteps that accepted a newly sampled gate vector contribute a
policy likelihood or entropy term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from autorole.sim.role_transition import RoleUpdateConfig, RoleUpdateController


@dataclass(frozen=True)
class AppliedRoleUpdates:
    gates: torch.Tensor
    update_mask: torch.Tensor
    transition_cost: torch.Tensor
    switch_l1: torch.Tensor
    event_score: torch.Tensor


class BatchedRoleUpdateController:
    """Apply one stateful local hold controller per replay environment."""

    def __init__(
        self,
        batch_size: int,
        node_count: int,
        gate_count: int,
        config: RoleUpdateConfig,
    ):
        if min(batch_size, node_count, gate_count) <= 0:
            raise ValueError("batch, node and gate counts must be positive")
        config.validate()
        self.controllers = tuple(
            RoleUpdateController(node_count, gate_count, config)
            for _ in range(batch_size)
        )

    def step(
        self,
        proposed_gates: torch.Tensor,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        hidden: torch.Tensor,
        mailbox_valid: torch.Tensor,
    ) -> AppliedRoleUpdates:
        if proposed_gates.ndim != 3:
            raise ValueError("proposed gates must have shape [batch, nodes, gates]")
        batch_size = proposed_gates.shape[0]
        values = (
            proposed_gates.detach().cpu().numpy(),
            sensor.detach().cpu().numpy(),
            sensor_mask.detach().cpu().numpy(),
            hidden.detach().cpu().numpy(),
            mailbox_valid.detach().cpu().numpy(),
        )
        if any(value.shape[0] != batch_size for value in values):
            raise ValueError("role-update tensors must share the batch dimension")
        if batch_size != len(self.controllers):
            raise ValueError("role-update batch differs from controller count")

        decisions = [
            controller.step(
                values[0][index],
                values[1][index],
                values[2][index],
                hidden=values[3][index],
                mailbox_valid=values[4][index],
            )
            for index, controller in enumerate(self.controllers)
        ]
        device = proposed_gates.device
        dtype = proposed_gates.dtype

        def tensor(rows: Sequence[np.ndarray], *, value_dtype=dtype) -> torch.Tensor:
            return torch.as_tensor(
                np.stack(rows), dtype=value_dtype, device=device
            )

        return AppliedRoleUpdates(
            gates=tensor([decision.gates for decision in decisions]),
            update_mask=tensor(
                [decision.update_mask for decision in decisions],
                value_dtype=torch.bool,
            ),
            transition_cost=tensor(
                [decision.transition_cost for decision in decisions]
            ),
            switch_l1=tensor([decision.switch_l1 for decision in decisions]),
            event_score=tensor([decision.event_score for decision in decisions]),
        )


def normalize_updated_advantages(
    advantages: torch.Tensor, update_mask: torch.Tensor
) -> torch.Tensor:
    """Normalize from accepted decision points without changing held entries."""

    if advantages.shape != update_mask.shape:
        raise ValueError("advantages and role update mask must share shape")
    selected = advantages[update_mask]
    if not selected.numel():
        raise ValueError("a PPO rollout must contain at least one role update")
    normalized = (advantages - selected.mean()) / (
        selected.std(unbiased=False) + 1e-6
    )
    return normalized


def masked_ppo_actor_objective(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    entropy: torch.Tensor,
    update_mask: torch.Tensor,
    *,
    clip_ratio: float,
    entropy_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return clipped actor loss/objective over actual role decisions only."""

    shapes = {
        log_probs.shape,
        old_log_probs.shape,
        advantages.shape,
        entropy.shape,
        update_mask.shape,
    }
    if len(shapes) != 1:
        raise ValueError("masked PPO tensors must share shape")
    if update_mask.dtype != torch.bool:
        raise ValueError("role update mask must be boolean")
    if not 0 <= clip_ratio < 1 or entropy_coefficient < 0:
        raise ValueError("invalid PPO clip or entropy coefficient")
    if not torch.any(update_mask):
        raise ValueError("masked PPO objective has no accepted actions")
    ratio = torch.exp(log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
    actor_loss = -torch.minimum(unclipped, clipped)[update_mask].mean()
    objective = actor_loss - entropy_coefficient * entropy[update_mask].mean()
    return actor_loss, objective


__all__ = [
    "AppliedRoleUpdates",
    "BatchedRoleUpdateController",
    "masked_ppo_actor_objective",
    "normalize_updated_advantages",
]
