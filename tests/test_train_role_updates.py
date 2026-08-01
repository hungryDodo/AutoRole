from __future__ import annotations

import torch

from autorole.models.ctde import CentralizedCritic
from autorole.sim.data_replay import BINARY_BALANCED_SAMPLING_POLICY
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_ppo import (
    ReplayPPOConfig,
    _collect_rollout,
    _policy_sequence,
    train_replay_ppo,
)
from autorole.train.role_update_rollout import (
    masked_ppo_actor_objective,
    normalize_updated_advantages,
)
from replay_test_support import (
    binary_segment_data,
    replay_config,
    replay_data,
    warm_start,
)


def test_periodic_train_rollout_holds_gates_and_masks_likelihood() -> None:
    cfg = replay_config()
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=warm_start(cfg))
    critic = CentralizedCritic(cfg)
    algorithm = ReplayPPOConfig(
        critic_mode="rmappo",
        role_mode="direct",
        horizon=4,
        parallel_envs=1,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=1,
        role_update=RoleUpdateConfig(
            mode="periodic",
            interval=2,
            update_penalty=0.25,
        ),
    )

    rollout = _collect_rollout(
        policy,
        critic,
        replay_data(),
        cfg,
        algorithm,
        rollout_seed=73,
        device=torch.device("cpu"),
    )
    no_penalty = _collect_rollout(
        policy,
        critic,
        replay_data(),
        cfg,
        ReplayPPOConfig(
            critic_mode="rmappo",
            role_mode="direct",
            horizon=4,
            parallel_envs=1,
            updates=1,
            ppo_epochs=1,
            evaluation_episodes=1,
            role_update=RoleUpdateConfig(mode="periodic", interval=2),
        ),
        rollout_seed=73,
        device=torch.device("cpu"),
    )

    expected = torch.tensor([True, False, True, False]).view(4, 1, 1)
    assert torch.equal(
        rollout.role_update_mask,
        expected.expand_as(rollout.role_update_mask),
    )
    assert torch.all(rollout.transition_cost[0] == 0.25)
    assert torch.all(rollout.transition_cost[1] == 0.0)
    assert rollout.summary["role_update_rate"] == 0.5
    assert rollout.summary["mean_transition_cost"] == 0.125
    torch.testing.assert_close(
        rollout.local_rewards,
        no_penalty.local_rewards - rollout.transition_cost,
    )
    recomputed, _ = _policy_sequence(policy, rollout, cfg)
    torch.testing.assert_close(recomputed, rollout.old_log_probs)


def test_masked_ppo_ignores_held_entries() -> None:
    old = torch.zeros(4)
    current = torch.tensor([0.0, 100.0, 0.0, -100.0])
    advantages = torch.tensor([1.0, 1000.0, -1.0, -1000.0])
    entropy = torch.tensor([0.5, 500.0, 0.25, 500.0])
    mask = torch.tensor([True, False, True, False])
    normalized = normalize_updated_advantages(advantages, mask)
    loss, objective = masked_ppo_actor_objective(
        current,
        old,
        normalized,
        entropy,
        mask,
        clip_ratio=0.2,
        entropy_coefficient=0.1,
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(objective)
    changed = current.clone()
    changed[~mask] = torch.tensor([-1000.0, 1000.0])
    changed_entropy = entropy.clone()
    changed_entropy[~mask] = -10_000.0
    changed_loss, changed_objective = masked_ppo_actor_objective(
        changed,
        old,
        normalized,
        changed_entropy,
        mask,
        clip_ratio=0.2,
        entropy_coefficient=0.1,
    )
    torch.testing.assert_close(loss, changed_loss)
    torch.testing.assert_close(objective, changed_objective)


def test_periodic_role_hold_trains_one_paired_update() -> None:
    cfg = replay_config()
    result = train_replay_ppo(
        binary_segment_data(),
        cfg,
        warm_start(cfg),
        ReplayPPOConfig(
            critic_mode="rmappo",
            role_mode="direct",
            horizon=4,
            parallel_envs=2,
            updates=1,
            ppo_epochs=1,
            evaluation_episodes=2,
            sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
            role_update=RoleUpdateConfig(mode="periodic", interval=2),
        ),
        seed=29,
        device="cpu",
    )

    assert result["role_update"]["mode"] == "periodic"
    assert result["history"][0]["role_update_rate"] == 0.5
    assert result["final_evaluation"]["role_update_mode"] == "periodic"
    assert 0.0 < result["final_evaluation"]["role_update_rate"] < 1.0
    assert result["initial_actor_fingerprint"] != result["final_actor_fingerprint"]
