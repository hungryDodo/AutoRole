"""Credit-assignment contracts for replay IPPO and RMAPPO."""

from __future__ import annotations

import torch


def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute generalized advantage estimates without changing trailing axes."""

    expected_values = (rewards.shape[0] + 1, *rewards.shape[1:])
    if values.shape != expected_values:
        raise ValueError("values must have shape [time + 1, ...rewards.shape[1:]]")
    if dones.shape != rewards.shape:
        raise ValueError("dones must match rewards")
    advantages = torch.zeros_like(rewards)
    accumulator = torch.zeros_like(rewards[0])
    for time_index in range(rewards.shape[0] - 1, -1, -1):
        continuation = 1.0 - dones[time_index].to(rewards.dtype)
        delta = (
            rewards[time_index]
            + gamma * continuation * values[time_index + 1]
            - values[time_index]
        )
        accumulator = delta + gamma * gae_lambda * continuation * accumulator
        advantages[time_index] = accumulator
    return advantages, advantages + values[:-1]


def replay_advantages(
    critic_mode: str,
    team_rewards: torch.Tensor,
    local_rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use local returns with a local critic and team returns with a global critic."""

    value_sequence = torch.cat([values, bootstrap])
    if critic_mode == "rmappo":
        advantages, returns = _compute_gae(
            team_rewards,
            value_sequence,
            dones,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        return advantages.unsqueeze(-1).expand_as(local_rewards), returns
    if critic_mode != "ippo":
        raise ValueError("critic_mode must be ippo or rmappo")
    local_dones = dones.unsqueeze(-1).expand_as(local_rewards)
    return _compute_gae(
        local_rewards,
        value_sequence,
        local_dones,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )


__all__ = ["replay_advantages"]
