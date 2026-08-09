from __future__ import annotations

import math

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_ctde import (
    ReconstructionCTDEConfig,
    train_reconstruction_ctde,
)
from test_reconstruction_policy import _cfg
from test_reconstruction_replay import _data


def test_reconstruction_ctde_one_update_uses_global_critic_and_local_actor() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 4
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    parent = AutoRoleCell(cfg)
    algorithm = ReconstructionCTDEConfig(
        horizon=2,
        parallel_envs=2,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=2,
        learning_rate=1e-3,
        train_mask_seed=200_007,
        validation_mask_seed=100_023,
        selection_seed=7,
        resource_coefficient=0.05,
        resource_weights=(0.15, 0.08, 6.48, 0.05, 0.0),
        resource_normalization_reference_uj=6.76,
    )

    result = train_reconstruction_ctde(
        _data(),
        cfg,
        parent.state_dict(),
        algorithm,
        seed=7,
        device="cpu",
    )

    assert result["claim_scope"] == "exploratory_reconstruction_ctde_reconnect"
    assert result["held_out_test_consulted"] is False
    assert result["critic_global_feature_dim"] == 8
    assert "global_state" not in result["actor_observation_fields"]
    assert result["initial_actor_fingerprint"] != result["final_actor_fingerprint"]
    assert len(result["history"]) == 1
    for name in ("initial_policy", "final_policy", "all_on", "fixed_half", "forced_local_only"):
        report = result["evaluations"][name]
        assert report["split"] == "val"
        assert report["held_out_test_consulted"] is False
        assert math.isfinite(report["rmse"])
        assert math.isfinite(report["normalized_realized_energy"])
    schedule_hashes = {
        report["schedule_sha256"] for report in result["evaluations"].values()
    }
    assert len(schedule_hashes) == 1
    assert result["evaluations"]["forced_local_only"]["realized_action_rates"][1] == 0.0
    assert result["evaluations"]["forced_local_only"]["realized_action_rates"][3] == 0.0
