"""Credit-assignment contracts for replay IPPO and RMAPPO."""

from __future__ import annotations

import torch

from autorole.train.rmappo import compute_gae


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
        advantages, returns = compute_gae(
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
    return compute_gae(
        local_rewards,
        value_sequence,
        local_dones,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )


__all__ = ["replay_advantages"]
