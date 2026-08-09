from __future__ import annotations

import math

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_counterfactual import (
    CounterfactualCTDEConfig,
    _policy_action_q_sequence,
    train_reconstruction_counterfactual,
)
from autorole.models.ctde import CentralizedCritic
from autorole.train.reconstruction_ctde import _collect_rollout
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
import torch
from test_reconstruction_policy import _cfg
from test_reconstruction_replay import _data


def test_counterfactual_one_update_keeps_actor_local_and_reports_action_q() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 4
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    parent = AutoRoleCell(cfg)
    algorithm = CounterfactualCTDEConfig(
        horizon=2,
        parallel_envs=2,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=2,
        learning_rate=1e-3,
        resource_coefficient=0.15,
        quadrature_points=3,
        action_q_hidden_dim=16,
    )

    result = train_reconstruction_counterfactual(
        _data(), cfg, parent.state_dict(), algorithm, seed=7, device="cpu"
    )

    assert result["claim_scope"] == "exploratory_reconstruction_counterfactual_q"
    assert result["held_out_test_consulted"] is False
    assert "global_state" not in result["actor_observation_fields"]
    assert result["initial_actor_fingerprint"] != result["final_actor_fingerprint"]
    assert result["action_q_parameters"] > 0
    assert math.isfinite(result["history"][0]["action_q_loss"])
    assert math.isfinite(result["history"][0]["counterfactual_advantage_std"])
    assert result["evaluations"]["initial_policy"]["schedule_sha256"] == result[
        "evaluations"
    ]["final_policy"]["schedule_sha256"]


def test_counterfactual_rollout_preserves_coordinate_log_prob_shape() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 4
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    parent = AutoRoleCell(cfg)
    algorithm = CounterfactualCTDEConfig(
        horizon=2,
        parallel_envs=2,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=1,
    )
    policy = ReconstructionRolePolicy(
        cfg,
        role_mode="direct",
        concentration=algorithm.beta_concentration,
        state_dict=parent.state_dict(),
    )
    critic = CentralizedCritic(cfg, global_feature_dim=8)
    rollout = _collect_rollout(
        policy,
        critic,
        _data(),
        cfg,
        algorithm,
        rollout_seed=70_000,
        device=torch.device("cpu"),
    )
    _, current_log_probs, _, _ = _policy_action_q_sequence(policy, rollout, cfg)

    assert rollout.old_gate_log_probs.shape == rollout.actions.shape
    assert current_log_probs.shape == rollout.actions.shape
    torch.testing.assert_close(current_log_probs, rollout.old_gate_log_probs)
