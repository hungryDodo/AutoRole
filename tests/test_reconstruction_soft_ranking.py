from __future__ import annotations

import math

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_counterfactual import CounterfactualCTDEConfig
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.reconstruction_soft_ranking import (
    SoftRankingConfig,
    exact_gate_intervention_pairs,
    run_soft_gradient_ranking,
)
from test_reconstruction_policy import _cfg
from test_reconstruction_replay import _data


def test_soft_gradient_ranking_smoke_is_finite_and_keyed() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 4
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 4
    parent = AutoRoleCell(cfg)
    policy = ReconstructionRolePolicy(
        cfg, role_mode="direct", concentration=8.0, state_dict=parent.state_dict()
    )
    algorithm = CounterfactualCTDEConfig(
        horizon=2, parallel_envs=1, updates=1, ppo_epochs=1, evaluation_episodes=1,
        resource_coefficient=0.15,
    )
    exact = [
        {
            "node_index": 0,
            "gate_name": "message",
            "episode": 0,
            "actual_return_delta": -0.25,
        }
    ]
    result = run_soft_gradient_ranking(
        policy,
        _data(),
        cfg,
        algorithm,
        SoftRankingConfig(
            horizon=2,
            episodes=1,
            minimum_usable_pairs=1,
            minimum_sample_sign_agreement=0.0,
            minimum_spearman_rank=-1.0,
            minimum_coordinate_median_sign_agreement=0.0,
        ),
        exact_pairs=exact,
        device="cpu",
    )

    assert len(result["pairs"]) == 1
    assert result["pairs"][0]["node_index"] == 0
    assert result["pairs"][0]["gate_name"] == "message"
    assert math.isfinite(result["pairs"][0]["surrogate_gradient"])
    assert result["all_finite"] is True


def test_exact_intervention_pairs_bind_deployment_mailbox_slots() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 4
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 4
    parent = AutoRoleCell(cfg)
    policy = ReconstructionRolePolicy(
        cfg, role_mode="direct", concentration=8.0, state_dict=parent.state_dict()
    )
    algorithm = CounterfactualCTDEConfig(
        horizon=2,
        parallel_envs=1,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=1,
        resource_coefficient=0.15,
    )

    rows = exact_gate_intervention_pairs(
        policy,
        _data(),
        cfg,
        algorithm,
        SoftRankingConfig(horizon=2, episodes=1),
        coordinates=[(0, "message")],
        device="cpu",
    )

    assert len(rows) == 1
    assert rows[0]["mailbox_slots"] == 4
    assert len(rows[0]["schedule_sha256"]) == 64
    assert math.isfinite(rows[0]["actual_return_delta"])
