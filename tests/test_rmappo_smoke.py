from __future__ import annotations

import torch

from autorole.train.rmappo import (
    RMAPPOConfig,
    _team_reward,
    compute_gae,
    train_coordination_smoke,
)
from autorole.utils.config import load_config


def _toy_config() -> dict:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 2
    cfg["model"].update(
        sensor_dim=1,
        hidden_dim=8,
        message_dim=4,
        task_dim=1,
        sensor_embed_dim=8,
        msg_embed_dim=8,
    )
    cfg["graph"]["max_neighbors"] = 1
    cfg["hardware"]["max_mailbox_neighbors"] = 1
    return cfg


def test_compute_gae_respects_terminal_boundary() -> None:
    rewards = torch.tensor([[1.0], [1.0]])
    values = torch.zeros(3, 1)
    dones = torch.tensor([[False], [True]])
    advantages, returns = compute_gae(
        rewards, values, dones, gamma=1.0, gae_lambda=1.0
    )
    assert torch.equal(advantages, torch.tensor([[2.0], [1.0]]))
    assert torch.equal(returns, advantages)


def test_compute_gae_preserves_agent_axis() -> None:
    rewards = torch.ones(2, 1, 3)
    values = torch.zeros(3, 1, 3)
    dones = torch.tensor([[[False, False, False]], [[True, True, True]]])
    advantages, returns = compute_gae(
        rewards, values, dones, gamma=1.0, gae_lambda=1.0
    )
    assert advantages.shape == (2, 1, 3)
    assert torch.equal(advantages[0], torch.full((1, 3), 2.0))
    assert torch.equal(returns, advantages)


def test_rmappo_smoke_updates_shared_actor_and_centralized_critic() -> None:
    algorithm = RMAPPOConfig(
        updates=64,
        parallel_envs=48,
        horizon=8,
        ppo_epochs=4,
        learning_rate=0.003,
        entropy_coefficient=0.0,
        observation_noise=0.2,
        beta_concentration=8.0,
    )
    result = train_coordination_smoke(_toy_config(), algorithm, seed=13, device="cpu")
    assert result["final_return"] > result["fixed_half_return"]
    assert result["final_return"] > result["initial_return"] + 0.03
    assert result["history"][-1]["value_loss"] > 0
    assert 0.0 <= result["final_normalized_action_energy"] <= 1.0


def test_coordination_reward_charges_normalized_realized_actions() -> None:
    actions = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0]]])
    targets = torch.tensor([1.0])
    weights = (2.0, 1.0, 1.0, 1.0, 1.0)
    baseline = _team_reward(actions, targets)
    penalized = _team_reward(
        actions,
        targets,
        energy_weights=weights,
        energy_penalty_coefficient=0.3,
    )
    assert torch.allclose(penalized, baseline - torch.tensor([0.1]))
