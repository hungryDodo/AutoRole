from __future__ import annotations

import math

import torch

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_action_q import ActionConditionedQCritic
from autorole.train.reconstruction_action_q_alignment import (
    ActionQAlignmentConfig,
    alignment_decision,
    run_action_q_intervention_alignment,
    spearman_rank,
)
from autorole.train.reconstruction_counterfactual import CounterfactualCTDEConfig
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from test_reconstruction_policy import _cfg
from test_reconstruction_replay import _data


def test_spearman_rank_and_alignment_decision_are_frozen() -> None:
    assert spearman_rank([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 1.0
    result = {
        "usable_pairs": 40,
        "sample_sign_agreement": 0.60,
        "spearman_rank": 0.30,
        "coordinate_median_sign_agreement": 0.60,
        "all_finite": True,
        "schedule_identity": True,
    }
    assert alignment_decision(result, ActionQAlignmentConfig())["passed"] is True


def test_action_q_alignment_smoke_runs_exact_paired_first_step() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 4
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    parent = AutoRoleCell(cfg)
    policy = ReconstructionRolePolicy(
        cfg, role_mode="direct", concentration=8.0, state_dict=parent.state_dict()
    )
    critic = ActionConditionedQCritic(cfg, hidden_dim=16)
    algorithm = CounterfactualCTDEConfig(
        horizon=2, parallel_envs=1, updates=1, ppo_epochs=1, evaluation_episodes=1
    )
    alignment = ActionQAlignmentConfig(
        horizon=4,
        episodes=1,
        minimum_usable_pairs=1,
        minimum_sample_sign_agreement=0.0,
        minimum_spearman_rank=-1.0,
        minimum_coordinate_median_sign_agreement=0.0,
    )

    result = run_action_q_intervention_alignment(
        policy,
        critic,
        _data(),
        cfg,
        algorithm,
        alignment,
        coordinates=[{"node_index": 0, "gate_name": "message"}],
        device="cpu",
    )

    assert len(result["pairs"]) == 1
    assert result["schedule_identity"] is True
    assert result["all_finite"] is True
    assert math.isfinite(result["pairs"][0]["predicted_return_delta"])
    assert math.isfinite(result["pairs"][0]["actual_return_delta"])
