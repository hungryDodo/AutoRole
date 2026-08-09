"""Small recurrent MAPPO core and a continuous-role coordination smoke."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn
from torch.distributions import Beta, Independent

from autorole.models.ctde import CentralizedCritic, DecentralizedActor
from autorole.models.conditional_execution import ConditionalHeadExecution


@dataclass(frozen=True)
class RMAPPOConfig:
    horizon: int = 8
    parallel_envs: int = 48
    updates: int = 48
    ppo_epochs: int = 3
    learning_rate: float = 2e-3
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coefficient: float = 0.003
    value_coefficient: float = 0.5
    max_grad_norm: float = 1.0
    observation_noise: float = 0.35
    beta_concentration: float = 12.0
    energy_penalty_coefficient: float = 0.0
    energy_weights: tuple[float, ...] | None = None


@dataclass
class Rollout:
    observations: torch.Tensor
    masks: torch.Tensor
    targets: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute team-level generalized advantage estimates.

    The first dimension is time; any remaining batch/agent dimensions are
    preserved. ``values`` includes one bootstrap step.
    """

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


class ContinuousRolePolicy(nn.Module):
    """Host-only stochastic wrapper around the deployable shared actor."""

    def __init__(self, cfg: Dict, concentration: float = 12.0):
        super().__init__()
        if cfg.get("roles", {}).get("mode") != "continuous":
            raise ValueError("RMAPPO continuous-role policy requires roles.mode=continuous")
        if ConditionalHeadExecution.from_config(cfg).enabled:
            raise ValueError(
                "RMAPPO does not yet optimize the scheduled conditional-head contract"
            )
        self.actor = DecentralizedActor(cfg)
        self.concentration = float(concentration)
        if self.concentration <= 0:
            raise ValueError("beta concentration must be positive")

    def step(self, sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata):
        next_hidden, role_latent, outgoing, task = self.actor(
            sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata
        )
        gate_mean = self.actor.decode_role(role_latent).gates.clamp(0.01, 0.99)
        alpha = 1.0 + gate_mean * self.concentration
        beta = 1.0 + (1.0 - gate_mean) * self.concentration
        distribution = Independent(Beta(alpha, beta), 1)
        return next_hidden, distribution, outgoing, task


def _empty_mailbox(cfg: Dict, batch: int, nodes: int, device: torch.device):
    message = torch.zeros(
        batch,
        nodes,
        1,
        int(cfg["model"]["message_dim"]),
        device=device,
    )
    metadata = torch.zeros(
        batch,
        nodes,
        1,
        int(cfg["model"].get("meta_dim", 4)),
        device=device,
    )
    return message, metadata


def _normalized_action_energy(
    actions: torch.Tensor, energy_weights: tuple[float, ...] | None
) -> torch.Tensor:
    if energy_weights is None:
        weights = torch.ones(actions.shape[-1], device=actions.device, dtype=actions.dtype)
    else:
        if len(energy_weights) != actions.shape[-1]:
            raise ValueError("energy weights must match the continuous action dimension")
        weights = torch.as_tensor(energy_weights, device=actions.device, dtype=actions.dtype)
        if not torch.isfinite(weights).all() or torch.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("energy weights must be finite, non-negative and nonzero")
    return (actions * weights).sum(dim=-1).mean(dim=-1) / weights.sum()


def _task_reward(actions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    desired = targets[:, None, None]
    quality = (actions - desired).square().mean(dim=(1, 2))
    disagreement = actions.var(dim=1, unbiased=False).mean(dim=1)
    return 1.0 - quality - 0.25 * disagreement


def _team_reward(
    actions: torch.Tensor,
    targets: torch.Tensor,
    *,
    energy_weights: tuple[float, ...] | None = None,
    energy_penalty_coefficient: float = 0.0,
) -> torch.Tensor:
    if energy_penalty_coefficient < 0:
        raise ValueError("energy penalty coefficient must be non-negative")
    task_reward = _task_reward(actions, targets)
    if energy_penalty_coefficient == 0:
        return task_reward
    energy = _normalized_action_energy(actions, energy_weights)
    return task_reward - energy_penalty_coefficient * energy


@torch.no_grad()
def _collect_rollout(
    policy: ContinuousRolePolicy,
    critic: CentralizedCritic,
    model_cfg: Dict,
    algorithm: RMAPPOConfig,
    device: torch.device,
) -> Rollout:
    batch = algorithm.parallel_envs
    nodes = int(model_cfg["data"]["num_nodes"])
    hidden = torch.zeros(
        batch, nodes, int(model_cfg["model"]["hidden_dim"]), device=device
    )
    mailbox, metadata = _empty_mailbox(model_cfg, batch, nodes, device)
    targets = torch.randint(0, 2, (batch,), device=device).to(torch.float32)
    observations = []
    masks = []
    actions = []
    log_probs = []
    rewards = []
    values = []
    for _ in range(algorithm.horizon):
        sensor = (targets[:, None, None] * 2.0 - 1.0).expand(batch, nodes, 1)
        sensor = sensor + algorithm.observation_noise * torch.randn_like(sensor)
        sensor_mask = torch.ones_like(sensor)
        hidden, distribution, _, _ = policy.step(
            sensor, sensor_mask, hidden, mailbox, metadata
        )
        action = distribution.sample()
        observations.append(sensor)
        masks.append(sensor_mask)
        actions.append(action)
        log_probs.append(distribution.log_prob(action))
        rewards.append(
            _team_reward(
                action,
                targets,
                energy_weights=algorithm.energy_weights,
                energy_penalty_coefficient=algorithm.energy_penalty_coefficient,
            )
        )
        values.append(critic(sensor, sensor_mask, targets[:, None]).squeeze(-1))
    reward_tensor = torch.stack(rewards)
    value_tensor = torch.cat(
        [torch.stack(values), torch.zeros(1, batch, device=device)], dim=0
    )
    dones = torch.zeros_like(reward_tensor, dtype=torch.bool)
    dones[-1] = True
    advantages, returns = compute_gae(
        reward_tensor,
        value_tensor,
        dones,
        gamma=algorithm.gamma,
        gae_lambda=algorithm.gae_lambda,
    )
    return Rollout(
        observations=torch.stack(observations),
        masks=torch.stack(masks),
        targets=targets,
        actions=torch.stack(actions),
        old_log_probs=torch.stack(log_probs),
        rewards=reward_tensor,
        advantages=advantages,
        returns=returns,
    )


def _evaluate_policy_sequence(
    policy: ContinuousRolePolicy,
    rollout: Rollout,
    model_cfg: Dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, batch, nodes, _ = rollout.observations.shape
    device = rollout.observations.device
    hidden = torch.zeros(
        batch, nodes, int(model_cfg["model"]["hidden_dim"]), device=device
    )
    mailbox, metadata = _empty_mailbox(model_cfg, batch, nodes, device)
    log_probs = []
    entropies = []
    for time_index in range(rollout.observations.shape[0]):
        hidden, distribution, _, _ = policy.step(
            rollout.observations[time_index],
            rollout.masks[time_index],
            hidden,
            mailbox,
            metadata,
        )
        log_probs.append(distribution.log_prob(rollout.actions[time_index]))
        entropies.append(distribution.entropy())
    return torch.stack(log_probs), torch.stack(entropies)


@torch.no_grad()
def _evaluate_coordination_metrics(
    policy: ContinuousRolePolicy,
    model_cfg: Dict,
    algorithm: RMAPPOConfig,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    rng_devices = [] if device.type == "cpu" else [device.index or torch.cuda.current_device()]
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(seed)
        batch = max(algorithm.parallel_envs, 128)
        nodes = int(model_cfg["data"]["num_nodes"])
        hidden = torch.zeros(
            batch, nodes, int(model_cfg["model"]["hidden_dim"]), device=device
        )
        mailbox, metadata = _empty_mailbox(model_cfg, batch, nodes, device)
        targets = torch.randint(0, 2, (batch,), device=device).to(torch.float32)
        task_scores = []
        energies = []
        for _ in range(algorithm.horizon):
            sensor = (targets[:, None, None] * 2.0 - 1.0).expand(batch, nodes, 1)
            sensor = sensor + algorithm.observation_noise * torch.randn_like(sensor)
            hidden, distribution, _, _ = policy.step(
                sensor, torch.ones_like(sensor), hidden, mailbox, metadata
            )
            task_scores.append(_task_reward(distribution.mean, targets))
            energies.append(
                _normalized_action_energy(
                    distribution.mean, algorithm.energy_weights
                )
            )
        task_return = torch.stack(task_scores).mean()
        energy = torch.stack(energies).mean()
        total_return = task_return - algorithm.energy_penalty_coefficient * energy
        return {
            "return": float(total_return.cpu()),
            "task_return": float(task_return.cpu()),
            "normalized_action_energy": float(energy.cpu()),
        }


def evaluate_coordination(
    policy: ContinuousRolePolicy,
    model_cfg: Dict,
    algorithm: RMAPPOConfig,
    *,
    seed: int,
    device: torch.device,
) -> float:
    return _evaluate_coordination_metrics(
        policy, model_cfg, algorithm, seed=seed, device=device
    )["return"]


def train_coordination_smoke(
    model_cfg: Dict,
    algorithm: RMAPPOConfig,
    *,
    seed: int = 7,
    device: str = "cpu",
) -> dict:
    """Train the minimal CTDE loop; this is an algorithm smoke, not a task result."""

    if int(model_cfg["model"]["sensor_dim"]) != 1:
        raise ValueError("coordination smoke requires model.sensor_dim=1")
    if int(model_cfg["data"]["num_nodes"]) < 2:
        raise ValueError("coordination smoke requires at least two nodes")
    if algorithm.updates <= 0 or algorithm.horizon <= 0 or algorithm.parallel_envs <= 0:
        raise ValueError("updates, horizon and parallel_envs must be positive")
    if algorithm.energy_penalty_coefficient < 0:
        raise ValueError("energy penalty coefficient must be non-negative")
    torch.manual_seed(seed)
    torch_device = torch.device(device)
    policy = ContinuousRolePolicy(model_cfg, algorithm.beta_concentration).to(torch_device)
    critic = CentralizedCritic(model_cfg, global_feature_dim=1).to(torch_device)
    actor_optimizer = torch.optim.Adam(policy.parameters(), lr=algorithm.learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=algorithm.learning_rate)
    initial_metrics = _evaluate_coordination_metrics(
        policy, model_cfg, algorithm, seed=seed + 10_000, device=torch_device
    )
    history = []
    for update in range(algorithm.updates):
        rollout = _collect_rollout(policy, critic, model_cfg, algorithm, torch_device)
        advantages = (rollout.advantages - rollout.advantages.mean()) / (
            rollout.advantages.std(unbiased=False) + 1e-6
        )
        actor_loss_value = 0.0
        value_loss_value = 0.0
        for _ in range(algorithm.ppo_epochs):
            log_probs, entropy = _evaluate_policy_sequence(policy, rollout, model_cfg)
            ratio = torch.exp(log_probs - rollout.old_log_probs)
            agent_advantages = advantages.unsqueeze(-1).expand_as(ratio)
            unclipped = ratio * agent_advantages
            clipped = ratio.clamp(
                1.0 - algorithm.clip_ratio, 1.0 + algorithm.clip_ratio
            ) * agent_advantages
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            actor_objective = actor_loss - algorithm.entropy_coefficient * entropy.mean()
            actor_optimizer.zero_grad()
            actor_objective.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), algorithm.max_grad_norm)
            actor_optimizer.step()

            predicted_values = torch.stack(
                [
                    critic(
                        rollout.observations[time_index],
                        rollout.masks[time_index],
                        rollout.targets[:, None],
                    ).squeeze(-1)
                    for time_index in range(algorithm.horizon)
                ]
            )
            value_loss = (predicted_values - rollout.returns).square().mean()
            critic_optimizer.zero_grad()
            (algorithm.value_coefficient * value_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), algorithm.max_grad_norm)
            critic_optimizer.step()
            actor_loss_value = float(actor_loss.detach().cpu())
            value_loss_value = float(value_loss.detach().cpu())
        history.append(
            {
                "update": update,
                "rollout_return": float(rollout.rewards.mean().cpu()),
                "actor_loss": actor_loss_value,
                "value_loss": value_loss_value,
                "rollout_task_return": float(
                    torch.stack(
                        [
                            _task_reward(actions, rollout.targets)
                            for actions in rollout.actions
                        ]
                    )
                    .mean()
                    .cpu()
                ),
                "rollout_normalized_action_energy": float(
                    _normalized_action_energy(
                        rollout.actions, algorithm.energy_weights
                    ).mean().cpu()
                ),
            }
        )
    final_metrics = _evaluate_coordination_metrics(
        policy, model_cfg, algorithm, seed=seed + 10_000, device=torch_device
    )
    nodes = int(model_cfg["data"]["num_nodes"])
    random_return = 1.0 - 1.0 / 3.0 - 0.25 * ((nodes - 1) / nodes) / 12.0
    fixed_half_return = 0.75 - 0.5 * algorithm.energy_penalty_coefficient
    return {
        "seed": seed,
        "initial_return": initial_metrics["return"],
        "final_return": final_metrics["return"],
        "initial_task_return": initial_metrics["task_return"],
        "final_task_return": final_metrics["task_return"],
        "initial_normalized_action_energy": initial_metrics[
            "normalized_action_energy"
        ],
        "final_normalized_action_energy": final_metrics[
            "normalized_action_energy"
        ],
        "random_return": random_return - 0.5 * algorithm.energy_penalty_coefficient,
        "fixed_half_return": fixed_half_return,
        "energy_penalty_coefficient": algorithm.energy_penalty_coefficient,
        "energy_weights": algorithm.energy_weights,
        "updates": algorithm.updates,
        "history": history,
        "policy": policy,
        "critic": critic,
    }


__all__ = [
    "ContinuousRolePolicy",
    "RMAPPOConfig",
    "compute_gae",
    "evaluate_coordination",
    "train_coordination_smoke",
]
