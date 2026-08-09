"""Minimal IPPO/RMAPPO comparison on causal :class:`SensorGraphData` replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Mapping

import numpy as np
import torch
from torch import nn

from autorole.data.types import SensorGraphData
from autorole.models.ctde import CentralizedCritic
from autorole.sim.data_replay import SAMPLING_POLICIES, SAMPLING_POLICY
from autorole.sim.replay_faults import SignalHoldoutSpec
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.replay_evaluation import (
    RealizedResourceCost,
    environment_actions,
    evaluate_replay_policy,
    make_replay_env,
    observations_to_tensors,
)
from autorole.train.replay_credit import replay_advantages
from autorole.train.replay_policy import (
    LocalValueCritic,
    ReplayRolePolicy,
    trainable_parameter_fingerprint,
    trainable_parameter_count,
)
from autorole.train.replay_manifest import build_replay_schedule_manifest
from autorole.train.replay_topology import ReplayTopologySpec
from autorole.train.role_update_rollout import (
    BatchedRoleUpdateController,
    masked_ppo_actor_objective,
    normalize_updated_advantages,
)


@dataclass(frozen=True)
class ReplayPPOConfig:
    critic_mode: str = "rmappo"
    role_mode: str = "direct"
    horizon: int = 16
    parallel_envs: int = 4
    updates: int = 12
    ppo_epochs: int = 3
    learning_rate: float = 5e-4
    gamma: float = 0.97
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coefficient: float = 0.001
    value_coefficient: float = 0.5
    max_grad_norm: float = 1.0
    beta_concentration: float = 8.0
    role_latent_dim: int = 5
    resource_coefficient: float = 0.05
    resource_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 0.5)
    resource_event_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    resource_normalization_reference_uj: float | None = None
    topology_kind: str = "ring"
    topology_seed: int = 23
    selection_seed: int = 7
    evaluation_episodes: int = 8
    sampling_policy: str = SAMPLING_POLICY
    topology_regime: str = "static"
    topology_train_families: tuple[str, ...] = ("ring", "random_connected")
    topology_held_out_families: tuple[str, ...] = ("line",)
    topology_virtual_probability: float = 0.5
    topology_extra_edge_probability: float = 0.25
    signal_holdout_fraction: float = 0.0
    signal_holdout_channel: int = 0
    signal_holdout_seed: int = 0
    role_update: RoleUpdateConfig = field(default_factory=RoleUpdateConfig)

    def topology_spec(self) -> ReplayTopologySpec:
        return ReplayTopologySpec(
            mode=self.topology_regime,
            static_family=self.topology_kind,
            topology_seed=self.topology_seed,
            train_families=self.topology_train_families,
            held_out_families=self.topology_held_out_families,
            virtual_probability=self.topology_virtual_probability,
            extra_edge_probability=self.topology_extra_edge_probability,
        )

    def signal_holdout_spec(self) -> SignalHoldoutSpec | None:
        if self.signal_holdout_fraction == 0.0:
            return None
        return SignalHoldoutSpec(
            channel=self.signal_holdout_channel,
            fraction=self.signal_holdout_fraction,
            seed=self.signal_holdout_seed,
        )

    def validate(self) -> None:
        if self.critic_mode not in {"ippo", "rmappo"}:
            raise ValueError("critic_mode must be ippo or rmappo")
        if self.role_mode not in {"direct", "latent"}:
            raise ValueError("role_mode must be direct or latent")
        counts = (
            self.horizon,
            self.parallel_envs,
            self.updates,
            self.ppo_epochs,
            self.evaluation_episodes,
        )
        if min(counts) <= 0:
            raise ValueError("horizon/env/update/epoch/evaluation counts must be positive")
        if self.learning_rate <= 0 or self.beta_concentration <= 0 or self.role_latent_dim <= 0:
            raise ValueError("learning rate, concentration and role latent dimension must be positive")
        if not 0 <= self.clip_ratio < 1 or self.resource_coefficient < 0:
            raise ValueError("clip ratio or resource coefficient is invalid")
        if (
            len(self.resource_weights) != 5
            or len(self.resource_event_weights) != 5
            or min((*self.resource_weights, *self.resource_event_weights)) < 0
            or not np.isfinite((*self.resource_weights, *self.resource_event_weights)).all()
        ):
            raise ValueError("resource action/event weights must be five finite non-negative values")
        if self.resource_normalization_reference_uj is not None and (
            not np.isfinite(self.resource_normalization_reference_uj)
            or self.resource_normalization_reference_uj <= 0
        ):
            raise ValueError("resource normalization reference must be finite and positive")
        if not 0.0 <= self.signal_holdout_fraction < 1.0:
            raise ValueError("signal holdout fraction must be in [0, 1)")
        if self.signal_holdout_channel < 0 or self.signal_holdout_seed < 0:
            raise ValueError("signal holdout channel and seed must be non-negative")
        if self.sampling_policy not in SAMPLING_POLICIES:
            raise ValueError(
                f"sampling_policy must be one of {sorted(SAMPLING_POLICIES)}"
            )
        self.role_update.validate()
        self.topology_spec().validate()


@dataclass
class ReplayRollout:
    sensor: torch.Tensor
    sensor_mask: torch.Tensor
    mailbox_message: torch.Tensor
    mailbox_metadata: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    role_update_mask: torch.Tensor
    transition_cost: torch.Tensor
    local_rewards: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    summary: dict


def _critic_step(critic: nn.Module, mode: str, sensor, sensor_mask):
    if mode == "rmappo":
        return critic(sensor, sensor_mask).squeeze(-1)
    return critic(sensor, sensor_mask)


def _critic_sequence(critic: nn.Module, mode: str, rollout: ReplayRollout):
    time_steps, batch, nodes, channels = rollout.sensor.shape
    sensor = rollout.sensor.reshape(time_steps * batch, nodes, channels)
    sensor_mask = rollout.sensor_mask.reshape(time_steps * batch, nodes, channels)
    values = _critic_step(critic, mode, sensor, sensor_mask)
    trailing = () if mode == "rmappo" else (nodes,)
    return values.reshape(time_steps, batch, *trailing)


def _resource_cost(cfg: Dict, algorithm: ReplayPPOConfig) -> RealizedResourceCost:
    return RealizedResourceCost(
        algorithm.resource_coefficient,
        int(cfg["model"]["message_dim"]),
        algorithm.resource_weights,
        event_weights=algorithm.resource_event_weights,
        normalization_reference_uj=algorithm.resource_normalization_reference_uj,
    )


def _validate_replay_length(data: SensorGraphData, cfg: Dict, algorithm: ReplayPPOConfig) -> None:
    cost = _resource_cost(cfg, algorithm)
    env = make_replay_env(
        data,
        cfg,
        split="train",
        horizon=algorithm.horizon + 1,
        selection_seed=algorithm.selection_seed,
        topology_kind=algorithm.topology_kind,
        topology_seed=algorithm.topology_seed,
        cost_model=cost,
        sampling_policy=algorithm.sampling_policy,
        topology_spec=algorithm.topology_spec(),
        signal_holdout=algorithm.signal_holdout_spec(),
    )
    shortest = min(len(segment.indices) for segment in env.batch_factory.segments)
    if shortest < algorithm.horizon + 1:
        raise ValueError(
            f"PPO horizon {algorithm.horizon} needs one bootstrap step, but the shortest "
            f"reset-safe train segment has length {shortest}"
        )


@torch.no_grad()
def _collect_rollout(
    policy: ReplayRolePolicy,
    critic: nn.Module,
    data: SensorGraphData,
    cfg: Dict,
    algorithm: ReplayPPOConfig,
    *,
    rollout_seed: int,
    device: torch.device,
) -> ReplayRollout:
    torch.manual_seed(int(rollout_seed))
    cost_model = _resource_cost(cfg, algorithm)
    envs = [
        make_replay_env(
            data,
            cfg,
            split="train",
            horizon=algorithm.horizon + 1,
            selection_seed=algorithm.selection_seed,
            topology_kind=algorithm.topology_kind,
            topology_seed=algorithm.topology_seed,
            cost_model=cost_model,
            sampling_policy=algorithm.sampling_policy,
            topology_spec=algorithm.topology_spec(),
            signal_holdout=algorithm.signal_holdout_spec(),
        )
        for _ in range(algorithm.parallel_envs)
    ]
    observations = [
        env.reset(seed=rollout_seed * 100 + index)[0]
        for index, env in enumerate(envs)
    ]
    agents = envs[0].possible_agents
    batch_size, node_count = len(envs), len(agents)
    hidden = torch.zeros(
        batch_size,
        node_count,
        int(cfg["model"]["hidden_dim"]),
        device=device,
    )
    rows = {name: [] for name in (
        "sensor", "sensor_mask", "mailbox_message", "mailbox_metadata",
        "actions", "log_probs", "local_rewards", "rewards", "values",
    )}
    resource_costs: list[float] = []
    resource_utilizations: list[float] = []
    resource_energies_uj: list[float] = []
    active_rows: list[np.ndarray] = []
    payload_rows: list[int] = []
    attempted_hop_rows: list[int] = []
    attempted_hop_payload_rows: list[int] = []
    role_updates = BatchedRoleUpdateController(
        batch_size,
        node_count,
        5,
        algorithm.role_update,
    )
    for _ in range(algorithm.horizon):
        batch = observations_to_tensors(observations, agents, cfg, device)
        output = policy.step(
            batch.sensor,
            batch.sensor_mask,
            hidden,
            batch.mailbox_message,
            batch.mailbox_metadata,
        )
        hidden = output.hidden
        proposed_gates = output.distribution.sample()
        log_prob = output.distribution.log_prob(proposed_gates)
        applied = role_updates.step(
            proposed_gates,
            batch.sensor,
            batch.sensor_mask,
            hidden,
            batch.mailbox_metadata[..., 0] > 0,
        )
        value = _critic_step(critic, algorithm.critic_mode, batch.sensor, batch.sensor_mask)
        team_rewards = []
        local_rewards = []
        next_observations = []
        for env_index, env in enumerate(envs):
            actions = environment_actions(
                output,
                agents,
                applied.gates,
                batch_index=env_index,
                role_update_mask=applied.update_mask,
            )
            next_obs, rewards, _, truncations, infos = env.step(actions)
            ordered_rewards = np.asarray(
                [float(rewards[agent]) for agent in agents], dtype=np.float32
            ) - applied.transition_cost[env_index].cpu().numpy()
            local_rewards.append(ordered_rewards)
            team_rewards.append(float(np.mean(ordered_rewards)))
            for agent in agents:
                resource_costs.append(float(infos[agent]["hardware_cost"]))
                resource_utilizations.append(cost_model.utilization(infos[agent]))
                resource_energies_uj.append(cost_model.energy_uj(infos[agent]))
                active_rows.append(np.asarray(infos[agent]["role_active"], dtype=np.float32))
                payload_rows.append(int(infos[agent]["payload_elements"]))
                attempted_hop_rows.append(int(infos[agent]["attempted_hops"]))
                attempted_hop_payload_rows.append(
                    int(infos[agent]["attempted_hop_payload_elements"])
                )
            next_observations.append(next_obs)
            if all(truncations.values()) or not next_obs:
                raise RuntimeError("replay environment ended before the critic bootstrap step")
        rows["sensor"].append(batch.sensor)
        rows["sensor_mask"].append(batch.sensor_mask)
        rows["mailbox_message"].append(batch.mailbox_message)
        rows["mailbox_metadata"].append(batch.mailbox_metadata)
        rows["actions"].append(proposed_gates)
        rows["log_probs"].append(log_prob)
        rows.setdefault("role_update_mask", []).append(applied.update_mask)
        rows.setdefault("transition_cost", []).append(applied.transition_cost)
        rows["local_rewards"].append(
            torch.as_tensor(np.asarray(local_rewards), device=device)
        )
        rows["rewards"].append(torch.as_tensor(team_rewards, device=device))
        rows["values"].append(value)
        observations = next_observations

    reward_tensor = torch.stack(rows["rewards"])
    local_reward_tensor = torch.stack(rows["local_rewards"])
    values = torch.stack(rows["values"])
    final_batch = observations_to_tensors(observations, agents, cfg, device)
    bootstrap = _critic_step(
        critic, algorithm.critic_mode, final_batch.sensor, final_batch.sensor_mask
    ).unsqueeze(0)
    dones = torch.zeros_like(reward_tensor, dtype=torch.bool)
    actor_advantages, returns = replay_advantages(
        algorithm.critic_mode,
        reward_tensor,
        local_reward_tensor,
        values,
        bootstrap,
        dones,
        gamma=algorithm.gamma,
        gae_lambda=algorithm.gae_lambda,
    )
    active_array = np.stack(active_rows)
    return ReplayRollout(
        sensor=torch.stack(rows["sensor"]),
        sensor_mask=torch.stack(rows["sensor_mask"]),
        mailbox_message=torch.stack(rows["mailbox_message"]),
        mailbox_metadata=torch.stack(rows["mailbox_metadata"]),
        actions=torch.stack(rows["actions"]),
        old_log_probs=torch.stack(rows["log_probs"]),
        role_update_mask=torch.stack(rows["role_update_mask"]),
        transition_cost=torch.stack(rows["transition_cost"]),
        local_rewards=local_reward_tensor,
        rewards=reward_tensor,
        advantages=actor_advantages,
        returns=returns,
        summary={
            "mean_team_reward": float(reward_tensor.mean().cpu()),
            "mean_local_reward": float(torch.stack(rows["local_rewards"]).mean().cpu()),
            "mean_hardware_cost": float(np.mean(resource_costs)),
            "mean_resource_utilization": float(np.mean(resource_utilizations)),
            "mean_realized_energy_uj": float(np.mean(resource_energies_uj)),
            "realized_active_rate": active_array.mean(axis=0).tolist(),
            "mean_payload_elements": float(np.mean(payload_rows)),
            "mean_attempted_hops": float(np.mean(attempted_hop_rows)),
            "mean_attempted_hop_payload_elements": float(
                np.mean(attempted_hop_payload_rows)
            ),
            "role_update_mode": algorithm.role_update.mode,
            "role_update_rate": float(
                torch.stack(rows["role_update_mask"]).float().mean().cpu()
            ),
            "mean_transition_cost": float(
                torch.stack(rows["transition_cost"]).mean().cpu()
            ),
        },
    )


def _policy_sequence(policy: ReplayRolePolicy, rollout: ReplayRollout, cfg: Dict):
    _, batch, nodes, _ = rollout.sensor.shape
    hidden = torch.zeros(
        batch, nodes, int(cfg["model"]["hidden_dim"]), device=rollout.sensor.device
    )
    log_probs, entropies = [], []
    for time_index in range(rollout.sensor.shape[0]):
        output = policy.step(
            rollout.sensor[time_index],
            rollout.sensor_mask[time_index],
            hidden,
            rollout.mailbox_message[time_index],
            rollout.mailbox_metadata[time_index],
        )
        hidden = output.hidden
        log_probs.append(output.distribution.log_prob(rollout.actions[time_index]))
        entropies.append(output.distribution.entropy())
    return torch.stack(log_probs), torch.stack(entropies)


def train_replay_ppo(
    data: SensorGraphData,
    cfg: Dict,
    warm_start: Mapping[str, torch.Tensor],
    algorithm: ReplayPPOConfig,
    *,
    seed: int,
    device: str,
    evaluation_split: str = "val",
) -> dict:
    """Train one controlled real-replay comparison; outputs remain exploratory."""

    algorithm.validate()
    _validate_replay_length(data, cfg, algorithm)
    torch.manual_seed(int(seed))
    torch_device = torch.device(device)
    policy = ReplayRolePolicy(
        cfg,
        role_mode=algorithm.role_mode,
        latent_dim=algorithm.role_latent_dim,
        concentration=algorithm.beta_concentration,
        state_dict=warm_start,
    ).to(torch_device)
    initial_actor_fingerprint = trainable_parameter_fingerprint(policy)
    critic: nn.Module
    if algorithm.critic_mode == "rmappo":
        critic = CentralizedCritic(cfg).to(torch_device)
    else:
        critic = LocalValueCritic(cfg).to(torch_device)
    actor_optimizer = torch.optim.Adam(
        policy.trainable_parameters(), lr=algorithm.learning_rate
    )
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=algorithm.learning_rate)
    cost_model = _resource_cost(cfg, algorithm)
    evaluation_kwargs = dict(
        split=evaluation_split,
        episodes=algorithm.evaluation_episodes,
        horizon=algorithm.horizon,
        seed=seed + 500_000,
        selection_seed=algorithm.selection_seed,
        topology_kind=algorithm.topology_kind,
        topology_seed=algorithm.topology_seed,
        cost_model=cost_model,
        sampling_policy=algorithm.sampling_policy,
        device=torch_device,
        topology_spec=algorithm.topology_spec(),
        signal_holdout=algorithm.signal_holdout_spec(),
        role_update_config=algorithm.role_update,
    )
    initial = evaluate_replay_policy(policy, data, cfg, **evaluation_kwargs)
    train_seeds = [
        (seed * 10_000 + update) * 100 + environment
        for update in range(algorithm.updates)
        for environment in range(algorithm.parallel_envs)
    ]
    evaluation_seeds = [seed + 500_000 + episode for episode in range(algorithm.evaluation_episodes)]
    pairing = {
        "train": build_replay_schedule_manifest(
            data,
            cfg,
            split="train",
            seeds=train_seeds,
            horizon=algorithm.horizon + 1,
            selection_seed=algorithm.selection_seed,
            topology_kind=algorithm.topology_kind,
            topology_seed=algorithm.topology_seed,
            resource_coefficient=algorithm.resource_coefficient,
            resource_weights=algorithm.resource_weights,
            resource_event_weights=algorithm.resource_event_weights,
            resource_normalization_reference_uj=(
                algorithm.resource_normalization_reference_uj
            ),
            sampling_policy=algorithm.sampling_policy,
            topology_spec=algorithm.topology_spec(),
            signal_holdout=algorithm.signal_holdout_spec(),
        ),
        "evaluation": build_replay_schedule_manifest(
            data,
            cfg,
            split=evaluation_split,
            seeds=evaluation_seeds,
            horizon=algorithm.horizon,
            selection_seed=algorithm.selection_seed,
            topology_kind=algorithm.topology_kind,
            topology_seed=algorithm.topology_seed,
            resource_coefficient=algorithm.resource_coefficient,
            resource_weights=algorithm.resource_weights,
            resource_event_weights=algorithm.resource_event_weights,
            resource_normalization_reference_uj=(
                algorithm.resource_normalization_reference_uj
            ),
            sampling_policy=algorithm.sampling_policy,
            topology_spec=algorithm.topology_spec(),
            signal_holdout=algorithm.signal_holdout_spec(),
        ),
    }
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
        advantages = normalize_updated_advantages(
            rollout.advantages,
            rollout.role_update_mask,
        )
        actor_loss_value = value_loss_value = 0.0
        for _ in range(algorithm.ppo_epochs):
            log_probs, entropy = _policy_sequence(policy, rollout, cfg)
            actor_loss, actor_objective = masked_ppo_actor_objective(
                log_probs,
                rollout.old_log_probs,
                advantages,
                entropy,
                rollout.role_update_mask,
                clip_ratio=algorithm.clip_ratio,
                entropy_coefficient=algorithm.entropy_coefficient,
            )
            actor_optimizer.zero_grad()
            actor_objective.backward()
            nn.utils.clip_grad_norm_(policy.trainable_parameters(), algorithm.max_grad_norm)
            actor_optimizer.step()

            predicted_values = _critic_sequence(critic, algorithm.critic_mode, rollout)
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
                "actor_loss": actor_loss_value,
                "value_loss": value_loss_value,
                **rollout.summary,
            }
        )
    final = evaluate_replay_policy(policy, data, cfg, **evaluation_kwargs)
    interventions = {
        "all_on_gates": evaluate_replay_policy(
            policy,
            data,
            cfg,
            intervention="all_on_gates",
            **evaluation_kwargs,
        )
    }
    if algorithm.role_mode == "latent":
        for intervention in (
            "freeze_latent",
            "shuffle_latent",
            "zero_latent",
            "neutral_gates",
            "all_off_gates",
        ):
            interventions[intervention] = evaluate_replay_policy(
                policy,
                data,
                cfg,
                intervention=intervention,
                **evaluation_kwargs,
            )
    return {
        "critic_mode": algorithm.critic_mode,
        "role_mode": algorithm.role_mode,
        "role_latent_dim": algorithm.role_latent_dim,
        "role_update": asdict(algorithm.role_update),
        "seed": int(seed),
        "trainable_actor_parameters": trainable_parameter_count(policy),
        "critic_parameters": sum(parameter.numel() for parameter in critic.parameters()),
        "initial_actor_fingerprint": initial_actor_fingerprint,
        "final_actor_fingerprint": trainable_parameter_fingerprint(policy),
        "initial_evaluation": initial,
        "final_evaluation": final,
        "interventions": interventions,
        "pairing_manifest": pairing,
        "history": history,
        "policy": policy,
        "critic": critic,
    }


__all__ = ["ReplayPPOConfig", "ReplayRollout", "train_replay_ppo"]
