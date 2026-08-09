"""Exploratory RMAPPO reconnect for source-safe masked reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict, Mapping

import numpy as np
import torch
from torch import nn

from autorole.data.types import SensorGraphData
from autorole.models.ctde import CentralizedCritic
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.sim.reconstruction_replay import ReconstructionReplayFactory
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors
from autorole.train.replay_policy import trainable_parameter_fingerprint
from autorole.train.resource_cost import RealizedResourceCost
from autorole.train.rmappo import compute_gae


@dataclass(frozen=True)
class ReconstructionCTDEConfig:
    horizon: int = 16
    parallel_envs: int = 4
    updates: int = 32
    ppo_epochs: int = 3
    evaluation_episodes: int = 8
    learning_rate: float = 5e-4
    gamma: float = 0.97
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coefficient: float = 0.001
    value_coefficient: float = 0.5
    max_grad_norm: float = 1.0
    beta_concentration: float = 8.0
    role_mode: str = "direct"
    role_latent_dim: int = 5
    train_mask_seed: int = 200_007
    validation_mask_seed: int = 100_023
    selection_seed: int = 7
    mask_ratio: float = 0.25
    block_length: int = 8
    mask_channel: int = 0
    resource_coefficient: float = 0.0
    resource_weights: tuple[float, ...] = (0.15, 0.08, 6.48, 0.05, 0.0)
    resource_normalization_reference_uj: float = 6.76

    def validate(self) -> None:
        integers = (
            self.horizon,
            self.parallel_envs,
            self.updates,
            self.ppo_epochs,
            self.evaluation_episodes,
            self.role_latent_dim,
        )
        if any(value <= 0 for value in integers):
            raise ValueError("CTDE integer budgets must be positive")
        if self.role_mode not in {"direct", "latent"}:
            raise ValueError("role_mode must be direct or latent")
        if not 0.0 <= self.mask_ratio < 1.0 or self.block_length <= 0:
            raise ValueError("invalid reconstruction mask contract")
        if self.resource_coefficient < 0:
            raise ValueError("resource coefficient must be non-negative")
        if len(self.resource_weights) != 5 or any(
            not np.isfinite(value) or value < 0 for value in self.resource_weights
        ):
            raise ValueError("resource_weights must be five finite non-negative values")
        if self.resource_normalization_reference_uj <= 0:
            raise ValueError("resource normalization reference must be positive")
        positive = (
            self.learning_rate,
            self.gamma,
            self.gae_lambda,
            self.clip_ratio,
            self.value_coefficient,
            self.max_grad_norm,
            self.beta_concentration,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("CTDE optimization values must be finite and positive")


@dataclass
class ReconstructionRollout:
    sensor: torch.Tensor
    sensor_mask: torch.Tensor
    mailbox_message: torch.Tensor
    mailbox_metadata: torch.Tensor
    global_features: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_gate_log_probs: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    summary: dict


def _cost_model(cfg: Dict, algorithm: ReconstructionCTDEConfig) -> RealizedResourceCost:
    return RealizedResourceCost(
        algorithm.resource_coefficient,
        int(cfg["model"]["message_dim"]),
        algorithm.resource_weights,
        normalization_reference_uj=algorithm.resource_normalization_reference_uj,
    )


def _factory(
    data: SensorGraphData,
    algorithm: ReconstructionCTDEConfig,
    *,
    split: str,
    episode_steps: int,
) -> ReconstructionReplayFactory:
    return ReconstructionReplayFactory(
        data,
        split=split,
        episode_steps=episode_steps,
        mask_seed=(
            algorithm.train_mask_seed if split == "train" else algorithm.validation_mask_seed
        ),
        selection_seed=algorithm.selection_seed,
        mask_ratio=algorithm.mask_ratio,
        block_length=algorithm.block_length,
        mask_channel=algorithm.mask_channel,
    )


def _environment(
    data: SensorGraphData,
    cfg: Dict,
    algorithm: ReconstructionCTDEConfig,
    *,
    split: str,
    episode_steps: int,
    cost_model: RealizedResourceCost,
) -> AutoRoleParallelEnv:
    factory = _factory(data, algorithm, split=split, episode_steps=episode_steps)
    return AutoRoleParallelEnv(
        cfg,
        batch_factory=factory,
        physical_topology=factory.topology,
        communication_topology=factory.topology,
        hardware_cost_model=cost_model,
    )


def _global_features(envs: list[AutoRoleParallelEnv], device: torch.device) -> torch.Tensor:
    rows = []
    for env in envs:
        if env.batch is None or env.step_index >= env.batch.event_region.shape[0]:
            raise RuntimeError("reconstruction global state is unavailable")
        target = np.asarray(env.batch.event_region[env.step_index], dtype=np.float32)
        score = np.asarray(env.batch.task_score_mask[env.step_index], dtype=np.float32)
        rows.append(np.concatenate([target, score]))
    return torch.as_tensor(np.asarray(rows), device=device)


@torch.no_grad()
def _collect_rollout(
    policy: ReconstructionRolePolicy,
    critic: CentralizedCritic,
    data: SensorGraphData,
    cfg: Dict,
    algorithm: ReconstructionCTDEConfig,
    *,
    rollout_seed: int,
    device: torch.device,
) -> ReconstructionRollout:
    torch.manual_seed(int(rollout_seed))
    cost_model = _cost_model(cfg, algorithm)
    envs = [
        _environment(
            data,
            cfg,
            algorithm,
            split="train",
            episode_steps=algorithm.horizon + 1,
            cost_model=cost_model,
        )
        for _ in range(algorithm.parallel_envs)
    ]
    observations = [
        env.reset(seed=rollout_seed * 100 + index)[0]
        for index, env in enumerate(envs)
    ]
    agents = envs[0].possible_agents
    hidden = torch.zeros(
        len(envs), len(agents), int(cfg["model"]["hidden_dim"]), device=device
    )
    rows: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "sensor",
            "sensor_mask",
            "mailbox_message",
            "mailbox_metadata",
            "global_features",
            "actions",
            "log_probs",
            "gate_log_probs",
            "rewards",
            "values",
        )
    }
    active_rows: list[np.ndarray] = []
    energy_rows: list[float] = []
    task_error_rows: list[float] = []
    for _ in range(algorithm.horizon):
        batch = observations_to_tensors(observations, agents, cfg, device)
        global_features = _global_features(envs, device)
        output = policy.step(
            batch.sensor,
            batch.sensor_mask,
            hidden,
            batch.mailbox_message,
            batch.mailbox_metadata,
        )
        hidden = output.hidden
        actions = output.distribution.sample()
        values = critic(
            batch.sensor, batch.sensor_mask, global_features=global_features
        ).squeeze(-1)
        next_observations = []
        team_rewards = []
        for env_index, env in enumerate(envs):
            action_map = environment_actions(output, agents, actions, batch_index=env_index)
            next_obs, _, _, truncations, infos = env.step(action_map)
            scored_errors = [
                float(infos[agent]["task_error"])
                for agent in agents
                if infos[agent]["task_score_active"]
            ]
            if not scored_errors:
                raise RuntimeError("reconstruction rollout step has no scored target")
            hardware = [float(infos[agent]["hardware_cost"]) for agent in agents]
            team_rewards.append(-float(np.mean(scored_errors)) - float(np.mean(hardware)))
            task_error_rows.extend(scored_errors)
            for agent in agents:
                active_rows.append(np.asarray(infos[agent]["role_active"], dtype=np.float32))
                energy_rows.append(cost_model.utilization(infos[agent]))
            if all(truncations.values()) or not next_obs:
                raise RuntimeError("reconstruction environment ended before bootstrap")
            next_observations.append(next_obs)
        for name, value in (
            ("sensor", batch.sensor),
            ("sensor_mask", batch.sensor_mask),
            ("mailbox_message", batch.mailbox_message),
            ("mailbox_metadata", batch.mailbox_metadata),
            ("global_features", global_features),
            ("actions", actions),
            ("log_probs", output.distribution.log_prob(actions)),
            ("gate_log_probs", output.distribution.base_dist.log_prob(actions)),
            ("rewards", torch.as_tensor(team_rewards, device=device)),
            ("values", values),
        ):
            rows[name].append(value)
        observations = next_observations
    rewards = torch.stack(rows["rewards"])
    values = torch.stack(rows["values"])
    final_batch = observations_to_tensors(observations, agents, cfg, device)
    bootstrap = critic(
        final_batch.sensor,
        final_batch.sensor_mask,
        global_features=_global_features(envs, device),
    ).squeeze(-1)
    advantages, returns = compute_gae(
        rewards,
        torch.cat([values, bootstrap.unsqueeze(0)], dim=0),
        torch.zeros_like(rewards, dtype=torch.bool),
        gamma=algorithm.gamma,
        gae_lambda=algorithm.gae_lambda,
    )
    return ReconstructionRollout(
        sensor=torch.stack(rows["sensor"]),
        sensor_mask=torch.stack(rows["sensor_mask"]),
        mailbox_message=torch.stack(rows["mailbox_message"]),
        mailbox_metadata=torch.stack(rows["mailbox_metadata"]),
        global_features=torch.stack(rows["global_features"]),
        actions=torch.stack(rows["actions"]),
        old_log_probs=torch.stack(rows["log_probs"]),
        old_gate_log_probs=torch.stack(rows["gate_log_probs"]),
        rewards=rewards,
        advantages=advantages,
        returns=returns,
        summary={
            "mean_team_reward": float(rewards.mean().cpu()),
            "mean_masked_absolute_error": float(np.mean(task_error_rows)),
            "normalized_realized_energy": float(np.mean(energy_rows)),
            "realized_action_rates": np.stack(active_rows).mean(axis=0).tolist(),
        },
    )


def _policy_sequence(policy: ReconstructionRolePolicy, rollout: ReconstructionRollout, cfg: Dict):
    _, batch, nodes, _ = rollout.sensor.shape
    hidden = torch.zeros(
        batch, nodes, int(cfg["model"]["hidden_dim"]), device=rollout.sensor.device
    )
    log_probs, entropies = [], []
    for step in range(rollout.sensor.shape[0]):
        output = policy.step(
            rollout.sensor[step],
            rollout.sensor_mask[step],
            hidden,
            rollout.mailbox_message[step],
            rollout.mailbox_metadata[step],
        )
        hidden = output.hidden
        log_probs.append(output.distribution.log_prob(rollout.actions[step]))
        entropies.append(output.distribution.entropy())
    return torch.stack(log_probs), torch.stack(entropies)


def _critic_sequence(critic: CentralizedCritic, rollout: ReconstructionRollout):
    time_steps, batch, nodes, channels = rollout.sensor.shape
    values = critic(
        rollout.sensor.reshape(time_steps * batch, nodes, channels),
        rollout.sensor_mask.reshape(time_steps * batch, nodes, channels),
        global_features=rollout.global_features.reshape(time_steps * batch, -1),
    ).squeeze(-1)
    return values.reshape(time_steps, batch)


def _override_gates(name: str, mean: torch.Tensor) -> torch.Tensor:
    if name == "policy":
        return mean
    if name == "all_on":
        return torch.ones_like(mean)
    if name == "fixed_half":
        return torch.full_like(mean, 0.5)
    if name == "forced_local_only":
        values = mean.new_tensor((1.0, 0.0, 1.0, 0.0, 1.0))
        return values.expand_as(mean)
    raise ValueError(f"unknown reconstruction gate intervention: {name}")


@torch.no_grad()
def evaluate_reconstruction_policy(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: Dict,
    algorithm: ReconstructionCTDEConfig,
    *,
    seed: int,
    device: torch.device,
    intervention: str = "policy",
) -> dict:
    cost_model = _cost_model(cfg, algorithm)
    predictions: list[float] = []
    targets: list[float] = []
    active_rows: list[np.ndarray] = []
    energy_rows: list[float] = []
    payload_rows: list[int] = []
    hop_rows: list[int] = []
    schedule = []
    policy.reset()
    for episode in range(algorithm.evaluation_episodes):
        env = _environment(
            data,
            cfg,
            algorithm,
            split="val",
            episode_steps=algorithm.horizon,
            cost_model=cost_model,
        )
        episode_seed = seed + episode
        observations, reset_info = env.reset(seed=episode_seed)
        first = reset_info[env.possible_agents[0]]
        schedule.append(
            {
                "seed": episode_seed,
                "source_start": first["source_start"],
                "source_stop": first["source_stop"],
                "mask_seed": first["mask_seed"],
            }
        )
        hidden = torch.zeros(
            1,
            len(env.possible_agents),
            int(cfg["model"]["hidden_dim"]),
            device=device,
        )
        while observations:
            batch = observations_to_tensors([observations], env.possible_agents, cfg, device)
            output = policy.step(
                batch.sensor,
                batch.sensor_mask,
                hidden,
                batch.mailbox_message,
                batch.mailbox_metadata,
            )
            hidden = output.hidden
            gates = _override_gates(intervention, output.gate_mean)
            actions = environment_actions(output, env.possible_agents, gates)
            observations, _, _, truncations, infos = env.step(actions)
            for agent in env.possible_agents:
                info = infos[agent]
                if info["task_score_active"]:
                    predictions.append(float(info["task_output"]))
                    targets.append(float(info["target"]))
                active_rows.append(np.asarray(info["role_active"], dtype=np.float32))
                energy_rows.append(cost_model.utilization(info))
                payload_rows.append(int(info["payload_elements"]))
                hop_rows.append(int(info["attempted_hops"]))
            if all(truncations.values()):
                break
    residual = np.asarray(predictions) - np.asarray(targets)
    if not residual.size or not np.isfinite(residual).all():
        raise RuntimeError("reconstruction evaluation produced invalid targets")
    schedule_sha = hashlib.sha256(
        json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "split": "val",
        "held_out_test_consulted": False,
        "intervention": intervention,
        "samples": int(residual.size),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "mae": float(np.mean(np.abs(residual))),
        "normalized_realized_energy": float(np.mean(energy_rows)),
        "realized_action_rates": np.stack(active_rows).mean(axis=0).tolist(),
        "mean_payload_elements": float(np.mean(payload_rows)),
        "mean_attempted_hops": float(np.mean(hop_rows)),
        "schedule_sha256": schedule_sha,
        "source_windows": schedule,
    }


def train_reconstruction_ctde(
    data: SensorGraphData,
    cfg: Dict,
    warm_start: Mapping[str, torch.Tensor],
    algorithm: ReconstructionCTDEConfig,
    *,
    seed: int,
    device: str,
) -> dict:
    """Train gate parameters only; QAT task/message content remains frozen."""

    algorithm.validate()
    torch.manual_seed(int(seed))
    torch_device = torch.device(device)
    policy = ReconstructionRolePolicy(
        cfg,
        role_mode=algorithm.role_mode,
        latent_dim=algorithm.role_latent_dim,
        concentration=algorithm.beta_concentration,
        state_dict=warm_start,
    ).to(torch_device)
    critic = CentralizedCritic(
        cfg, global_feature_dim=2 * int(cfg["data"]["num_nodes"])
    ).to(torch_device)
    actor_optimizer = torch.optim.Adam(
        policy.trainable_parameters(), lr=algorithm.learning_rate
    )
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=algorithm.learning_rate)
    initial_fingerprint = trainable_parameter_fingerprint(policy)
    evaluation_seed = seed + 500_000
    initial = evaluate_reconstruction_policy(
        policy, data, cfg, algorithm, seed=evaluation_seed, device=torch_device
    )
    history = []
    for update in range(algorithm.updates):
        rollout = _collect_rollout(
            policy,
            critic,
            data,
            cfg,
            algorithm,
            rollout_seed=seed * 10_000 + update,
            device=torch_device,
        )
        advantages = (rollout.advantages - rollout.advantages.mean()) / (
            rollout.advantages.std(unbiased=False) + 1e-6
        )
        actor_loss_value = value_loss_value = 0.0
        for _ in range(algorithm.ppo_epochs):
            log_probs, entropy = _policy_sequence(policy, rollout, cfg)
            ratio = torch.exp(log_probs - rollout.old_log_probs)
            expanded = advantages.unsqueeze(-1).expand_as(ratio)
            unclipped = ratio * expanded
            clipped = ratio.clamp(
                1.0 - algorithm.clip_ratio, 1.0 + algorithm.clip_ratio
            ) * expanded
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            actor_objective = actor_loss - algorithm.entropy_coefficient * entropy.mean()
            actor_optimizer.zero_grad()
            actor_objective.backward()
            nn.utils.clip_grad_norm_(policy.trainable_parameters(), algorithm.max_grad_norm)
            actor_optimizer.step()

            value_loss = (_critic_sequence(critic, rollout) - rollout.returns).square().mean()
            critic_optimizer.zero_grad()
            (algorithm.value_coefficient * value_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), algorithm.max_grad_norm)
            critic_optimizer.step()
            actor_loss_value = float(actor_loss.detach().cpu())
            value_loss_value = float(value_loss.detach().cpu())
        history.append(
            {
                "update": update,
                "actor_loss": actor_loss_value,
                "value_loss": value_loss_value,
                **rollout.summary,
            }
        )
    evaluations = {
        "initial_policy": initial,
        "final_policy": evaluate_reconstruction_policy(
            policy, data, cfg, algorithm, seed=evaluation_seed, device=torch_device
        ),
    }
    for intervention in ("all_on", "fixed_half", "forced_local_only"):
        evaluations[intervention] = evaluate_reconstruction_policy(
            policy,
            data,
            cfg,
            algorithm,
            seed=evaluation_seed,
            device=torch_device,
            intervention=intervention,
        )
    return {
        "claim_scope": "exploratory_reconstruction_ctde_reconnect",
        "held_out_test_consulted": False,
        "seed": int(seed),
        "actor_observation_fields": list(policy.actor_observation_fields),
        "critic_global_feature_dim": 2 * int(cfg["data"]["num_nodes"]),
        "initial_actor_fingerprint": initial_fingerprint,
        "final_actor_fingerprint": trainable_parameter_fingerprint(policy),
        "trainable_actor_parameters": sum(
            parameter.numel() for parameter in policy.trainable_parameters()
        ),
        "critic_parameters": sum(parameter.numel() for parameter in critic.parameters()),
        "resource_coefficient": algorithm.resource_coefficient,
        "evaluations": evaluations,
        "history": history,
        "policy": policy,
        "critic": critic,
    }


__all__ = [
    "ReconstructionCTDEConfig",
    "evaluate_reconstruction_policy",
    "train_reconstruction_ctde",
]
