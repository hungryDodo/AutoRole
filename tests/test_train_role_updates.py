from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import pytest
import runpy
import torch

from autorole.models.ctde import CentralizedCritic
from autorole.sim.data_replay import BINARY_BALANCED_SAMPLING_POLICY
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_evaluation import RealizedResourceCost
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
from autorole.train.replay_topology import ReplayTopologySpec
from autorole.train.role_update_sweep import evaluate_role_update_sweep
from replay_test_support import (
    binary_segment_data,
    replay_config,
    replay_data,
    warm_start,
)


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROLE_UPDATES = runpy.run_path(
    ROOT / "scripts/evaluate/eval_role_updates.py", run_name="eval_role_updates_test"
)


def test_locked_policy_selection_evidence_requires_validation(tmp_path: Path) -> None:
    report = tmp_path / "selection.json"
    payload = {
        "replay_evaluation_protocol": "system_and_selective_task_metrics_v2",
        "processed_fingerprint": "d" * 64,
        "checkpoint_sha256": "c" * 64,
        "training_budget": {"evaluation_split": "val"},
        "runs": [
            {
                "method": "rmappo_direct",
                "seed": 13,
                "resource_coefficient": 0.0,
                "final_evaluation": {"auprc": 0.6},
            }
        ],
    }
    saved = {
        "source_checkpoint_sha256": "c" * 64,
        "method": "rmappo_direct",
        "seed": 13,
        "resource_coefficient": 0.0,
    }
    report.write_text(json.dumps(payload), encoding="utf-8")

    evidence = EVAL_ROLE_UPDATES["_selection_evidence"](
        report, saved, "d" * 64
    )
    assert evidence["matched_validation_auprc"] == 0.6

    payload["training_budget"]["evaluation_split"] = "test"
    report.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="validation selection"):
        EVAL_ROLE_UPDATES["_selection_evidence"](report, saved, "d" * 64)

    payload["training_budget"]["evaluation_split"] = "val"
    payload["replay_evaluation_protocol"] = "selective_only_v1"
    report.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        EVAL_ROLE_UPDATES["_selection_evidence"](report, saved, "d" * 64)


def test_locked_calibration_evidence_binds_policy_and_selection(tmp_path: Path) -> None:
    report = tmp_path / "calibration.json"
    report.write_text(
        json.dumps(
            {
                "locked_policy": True,
                "split": "val",
                "processed_fingerprint": "d" * 64,
                "policy_checkpoint_sha256": "p" * 64,
                "selection_report": {"sha256": "s" * 64},
                "evaluation": {
                    "validation_selected_threshold": 0.25,
                    "prediction_target_sha256": "e" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    evidence, threshold = EVAL_ROLE_UPDATES["_calibration_evidence"](
        report,
        data_id="d" * 64,
        policy_sha256="p" * 64,
        selection_sha256="s" * 64,
    )
    assert threshold == 0.25
    assert evidence["prediction_target_sha256"] == "e" * 64

    with pytest.raises(ValueError, match="does not match"):
        EVAL_ROLE_UPDATES["_calibration_evidence"](
            report,
            data_id="d" * 64,
            policy_sha256="x" * 64,
            selection_sha256="s" * 64,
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


def test_role_update_sweep_preserves_episode_hybrid_topology_contract() -> None:
    cfg = replay_config()
    data = binary_segment_data()
    data.edge_index = np.asarray(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=np.int64
    )
    data.edge_weight = np.ones(data.edge_index.shape[1], dtype=np.float32)
    data.metadata["graph_provenance"] = "fixture/registered_coordinates.csv"
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=warm_start(cfg))
    topology = ReplayTopologySpec(
        mode="episode_hybrid",
        train_families=("ring", "random_connected"),
        held_out_families=("line",),
    )

    report = evaluate_role_update_sweep(
        policy,
        data,
        cfg,
        {"every_step": RoleUpdateConfig()},
        split="val",
        episodes=2,
        horizon=3,
        seed=73,
        selection_seed=7,
        topology_kind="ring",
        topology_seed=23,
        cost_model=RealizedResourceCost(0.1, message_dim=4),
        device=torch.device("cpu"),
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
        topology_spec=topology,
    )

    manifest = report["schedule_manifest"]
    assert manifest["topology_spec"]["mode"] == "episode_hybrid"
    assert manifest["sampling_policy"] == BINARY_BALANCED_SAMPLING_POLICY
    assert all("policy_topology_hash" in row for row in manifest["episodes"])
