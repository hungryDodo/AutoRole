"""Seed-gated counterfactual action-Q training for reconstruction scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import torch
from torch import nn

from autorole.data.types import SensorGraphData
from autorole.models.ctde import CentralizedCritic
from autorole.train.reconstruction_action_q import (
    ActionConditionedQCritic,
    ActionQState,
    counterfactual_gate_advantages,
)
from autorole.train.reconstruction_ctde import (
    ReconstructionCTDEConfig,
    ReconstructionRollout,
    _collect_rollout,
    _critic_sequence,
    evaluate_reconstruction_policy,
)
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.replay_policy import trainable_parameter_fingerprint


@dataclass(frozen=True)
class CounterfactualCTDEConfig(ReconstructionCTDEConfig):
    action_q_hidden_dim: int = 64
    action_q_coefficient: float = 1.0
    quadrature_points: int = 5

    def validate(self) -> None:
        super().validate()
        if self.action_q_hidden_dim <= 0:
            raise ValueError("action-Q hidden dimension must be positive")
        if self.action_q_coefficient <= 0:
            raise ValueError("action-Q loss coefficient must be positive")
        if self.quadrature_points < 2:
            raise ValueError("counterfactual quadrature requires at least two points")


def _policy_action_q_sequence(
    policy: ReconstructionRolePolicy,
    rollout: ReconstructionRollout,
    cfg: Dict,
) -> tuple[list[ActionQState], torch.Tensor, torch.Tensor, list]:
    _, batch, nodes, _ = rollout.sensor.shape
    hidden = torch.zeros(
        batch, nodes, int(cfg["model"]["hidden_dim"]), device=rollout.sensor.device
    )
    states: list[ActionQState] = []
    gate_log_probs = []
    gate_entropies = []
    distributions = []
    for step in range(rollout.sensor.shape[0]):
        output = policy.step(
            rollout.sensor[step],
            rollout.sensor_mask[step],
            hidden,
            rollout.mailbox_message[step],
            rollout.mailbox_metadata[step],
        )
        hidden = output.hidden
        states.append(
            ActionQState(
                sensor=rollout.sensor[step],
                sensor_mask=rollout.sensor_mask[step],
                actor_hidden=hidden.detach(),
                mailbox_message=rollout.mailbox_message[step],
                mailbox_metadata=rollout.mailbox_metadata[step],
                global_features=rollout.global_features[step],
            )
        )
        base = output.distribution.base_dist
        gate_log_probs.append(base.log_prob(rollout.actions[step]))
        gate_entropies.append(base.entropy())
        distributions.append(base)
    return states, torch.stack(gate_log_probs), torch.stack(gate_entropies), distributions


def _action_q_values(
    critic: ActionConditionedQCritic,
    states: list[ActionQState],
    actions: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        [critic(state, actions[step]) for step, state in enumerate(states)]
    )


@torch.no_grad()
def _counterfactual_sequence(
    critic: ActionConditionedQCritic,
    states: list[ActionQState],
    actions: torch.Tensor,
    distributions: list,
    quadrature_points: int,
) -> torch.Tensor:
    return torch.stack(
        [
            counterfactual_gate_advantages(
                critic,
                state,
                actions[step],
                distributions[step],
                quadrature_points=quadrature_points,
            )
            for step, state in enumerate(states)
        ]
    )


def train_reconstruction_counterfactual(
    data: SensorGraphData,
    cfg: Dict,
    warm_start: Mapping[str, torch.Tensor],
    algorithm: CounterfactualCTDEConfig,
    *,
    seed: int,
    device: str,
) -> dict:
    """Train local gates with a centralized joint-action Q used only during training."""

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
    value_critic = CentralizedCritic(
        cfg, global_feature_dim=2 * int(cfg["data"]["num_nodes"])
    ).to(torch_device)
    action_q = ActionConditionedQCritic(
        cfg, hidden_dim=algorithm.action_q_hidden_dim
    ).to(torch_device)
    actor_optimizer = torch.optim.Adam(
        policy.trainable_parameters(), lr=algorithm.learning_rate
    )
    value_optimizer = torch.optim.Adam(
        value_critic.parameters(), lr=algorithm.learning_rate
    )
    action_q_optimizer = torch.optim.Adam(
        action_q.parameters(), lr=algorithm.learning_rate
    )
    initial_fingerprint = trainable_parameter_fingerprint(policy)
    evaluation_seed = seed + 500_000
    initial = evaluate_reconstruction_policy(
        policy, data, cfg, algorithm, seed=evaluation_seed, device=torch_device
    )
    history = []
    for update in range(algorithm.updates):
        rollout = _collect_rollout(
            policy,
            value_critic,
            data,
            cfg,
            algorithm,
            rollout_seed=seed * 10_000 + update,
            device=torch_device,
        )
        actor_loss_value = value_loss_value = action_q_loss_value = 0.0
        advantage_std_value = 0.0
        for _ in range(algorithm.ppo_epochs):
            states, gate_log_probs, gate_entropy, distributions = (
                _policy_action_q_sequence(policy, rollout, cfg)
            )
            action_q_loss = (
                _action_q_values(action_q, states, rollout.actions) - rollout.returns
            ).square().mean()
            action_q_optimizer.zero_grad()
            (algorithm.action_q_coefficient * action_q_loss).backward()
            nn.utils.clip_grad_norm_(action_q.parameters(), algorithm.max_grad_norm)
            action_q_optimizer.step()

            value_loss = (
                _critic_sequence(value_critic, rollout) - rollout.returns
            ).square().mean()
            value_optimizer.zero_grad()
            (algorithm.value_coefficient * value_loss).backward()
            nn.utils.clip_grad_norm_(value_critic.parameters(), algorithm.max_grad_norm)
            value_optimizer.step()

            credit = _counterfactual_sequence(
                action_q,
                states,
                rollout.actions,
                distributions,
                algorithm.quadrature_points,
            )
            advantage_std_value = float(credit.std(unbiased=False).cpu())
            credit = (credit - credit.mean()) / (credit.std(unbiased=False) + 1e-6)
            ratio = torch.exp(gate_log_probs - rollout.old_gate_log_probs)
            unclipped = ratio * credit
            clipped = ratio.clamp(
                1.0 - algorithm.clip_ratio, 1.0 + algorithm.clip_ratio
            ) * credit
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            actor_objective = actor_loss - algorithm.entropy_coefficient * gate_entropy.mean()
            actor_optimizer.zero_grad()
            actor_objective.backward()
            nn.utils.clip_grad_norm_(policy.trainable_parameters(), algorithm.max_grad_norm)
            actor_optimizer.step()
            actor_loss_value = float(actor_loss.detach().cpu())
            value_loss_value = float(value_loss.detach().cpu())
            action_q_loss_value = float(action_q_loss.detach().cpu())
        history.append(
            {
                "update": update,
                "actor_loss": actor_loss_value,
                "value_loss": value_loss_value,
                "action_q_loss": action_q_loss_value,
                "counterfactual_advantage_std": advantage_std_value,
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
        "claim_scope": "exploratory_reconstruction_counterfactual_q",
        "held_out_test_consulted": False,
        "seed": int(seed),
        "actor_observation_fields": list(policy.actor_observation_fields),
        "initial_actor_fingerprint": initial_fingerprint,
        "final_actor_fingerprint": trainable_parameter_fingerprint(policy),
        "trainable_actor_parameters": sum(
            parameter.numel() for parameter in policy.trainable_parameters()
        ),
        "value_critic_parameters": sum(parameter.numel() for parameter in value_critic.parameters()),
        "action_q_parameters": sum(parameter.numel() for parameter in action_q.parameters()),
        "resource_coefficient": algorithm.resource_coefficient,
        "quadrature_points": algorithm.quadrature_points,
        "evaluations": evaluations,
        "history": history,
        "policy": policy,
        "value_critic": value_critic,
        "action_q": action_q,
    }


__all__ = ["CounterfactualCTDEConfig", "train_reconstruction_counterfactual"]
