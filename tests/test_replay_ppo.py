from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import pytest
import subprocess
import sys
import torch

from autorole.data.types import save_sensor_graph
from autorole.models.ctde import CentralizedCritic
from autorole.sim.data_replay import BINARY_BALANCED_SAMPLING_POLICY
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.checkpoints import processed_fingerprint, split_fingerprint
from autorole.train.replay_evaluation import (
    RealizedResourceCost,
    _task_quality_metrics,
    evaluate_replay_policy,
    observations_to_tensors,
)
from autorole.train.replay_experiment import load_replay_experiment_argv
from autorole.train.replay_policy import LocalValueCritic, ReplayRolePolicy
from autorole.train.replay_ppo import (
    ReplayPPOConfig,
    _collect_rollout,
    _policy_sequence,
    train_replay_ppo,
)
from replay_test_support import (
    binary_segment_data as _binary_segment_data,
    policy_inputs as _inputs,
    replay_config as _config,
    replay_data as _data,
    warm_start as _warm_start,
)


ROOT = Path(__file__).resolve().parents[1]


def test_replay_experiment_config_rejects_mutation_controls(tmp_path: Path) -> None:
    config = tmp_path / "experiment.yaml"
    config.write_text(
        json.dumps(
            {
                "schema": "autorole.replay-ppo-experiment",
                "schema_version": 1,
                "arguments": {"out": "unapproved.json"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported.*out"):
        load_replay_experiment_argv(config, valid_arguments={"out"})


def test_replay_observation_metadata_matches_firmware_q7_slots() -> None:
    cfg = _config()
    cfg["hardware"]["max_mailbox_neighbors"] = 6
    observation = {
        "node-0": {
            "sensor": np.zeros(2, dtype=np.float32),
            "sensor_mask": np.ones(2, dtype=np.float32),
            "mailbox_message": np.zeros((6, 4), dtype=np.float32),
            "mailbox_valid": np.asarray([1, 1, 0, 0, 0, 0], dtype=np.float32),
            "mailbox_age": np.asarray([1, 2, 0, 0, 0, 0], dtype=np.float32),
        }
    }

    batch = observations_to_tensors([observation], ["node-0"], cfg, torch.device("cpu"))

    torch.testing.assert_close(
        batch.mailbox_metadata[0, 0, :, 0],
        torch.tensor([127, 127, 0, 0, 0, 0], dtype=torch.float32) / 128,
    )
    torch.testing.assert_close(
        batch.mailbox_metadata[0, 0, :, 3],
        torch.tensor([21, 42, 63, 84, 105, 127], dtype=torch.float32) / 128,
    )


def test_five_dimensional_latent_has_exact_direct_warm_start() -> None:
    cfg = _config()
    state = _warm_start(cfg)
    direct = ReplayRolePolicy(cfg, role_mode="direct", state_dict=state)
    latent = ReplayRolePolicy(cfg, role_mode="latent", latent_dim=5, state_dict=state)

    direct_output = direct.step(*_inputs(cfg))
    latent_output = latent.step(*_inputs(cfg))

    torch.testing.assert_close(direct_output.gate_mean, latent_output.gate_mean)
    torch.testing.assert_close(direct_output.outgoing, latent_output.outgoing)
    torch.testing.assert_close(direct_output.task_probability, latent_output.task_probability)


def test_gate_training_cannot_silently_change_message_content() -> None:
    cfg = _config()
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=_warm_start(cfg))
    inputs = _inputs(cfg)
    before = policy.step(*inputs)
    assert policy.gate_head is not None
    with torch.no_grad():
        policy.gate_head.weight.add_(0.5)
        policy.gate_head.bias.add_(0.25)
    after = policy.step(*inputs)

    assert not torch.equal(before.gate_mean, after.gate_mean)
    torch.testing.assert_close(before.outgoing, after.outgoing)
    torch.testing.assert_close(before.task_probability, after.task_probability)


def test_latent_intervention_names_have_distinct_semantics() -> None:
    cfg = _config()
    policy = ReplayRolePolicy(cfg, role_mode="latent", latent_dim=3, state_dict=_warm_start(cfg))
    assert policy.role_decoder is not None
    with torch.no_grad():
        policy.role_decoder.bias.fill_(0.4)
    inputs = _inputs(cfg)

    zero = policy.step(*inputs, intervention="zero_latent")
    neutral = policy.step(*inputs, intervention="neutral_gates")
    off = policy.step(*inputs, intervention="all_off_gates")

    torch.testing.assert_close(zero.gate_mean, torch.full_like(zero.gate_mean, 0.7))
    torch.testing.assert_close(neutral.gate_mean, torch.full_like(neutral.gate_mean, 0.5))
    torch.testing.assert_close(off.gate_mean, torch.zeros_like(off.gate_mean))


def test_realized_message_cost_is_zero_when_scheduler_does_not_send() -> None:
    cost = RealizedResourceCost(1.0, message_dim=8)
    inactive_action = {"role_active": [1, 1, 1, 0, 1], "payload_elements": 8}
    active_action = {"role_active": [1, 1, 1, 1, 1], "payload_elements": 4}
    inactive = cost.vector(inactive_action)
    active = cost.vector(active_action)

    assert inactive[3] == 0.0
    assert active[3] == 0.5
    assert cost.utilization(inactive_action) < cost.utilization(active_action)


def test_replay_task_metrics_do_not_drop_inactive_outputs() -> None:
    metrics = _task_quality_metrics(
        np.asarray([0.9, 0.8, 123.0, 456.0]),
        np.asarray([1, 0, 1, 0]),
        np.asarray([True, True, False, False]),
    )

    assert metrics["selective_auprc"] == 1.0
    assert metrics["coverage_adjusted_auprc"] == 0.5
    assert metrics["system_auprc"] == metrics["auprc"] == 0.75


def test_periodic_role_hold_evaluation_reports_update_and_switch_costs() -> None:
    cfg = _config()
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=_warm_start(cfg))
    report = evaluate_replay_policy(
        policy,
        _data(),
        cfg,
        split="val",
        episodes=1,
        horizon=6,
        seed=7,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        cost_model=RealizedResourceCost(0.05, message_dim=4),
        device=torch.device("cpu"),
        role_update_config=RoleUpdateConfig(
            mode="periodic",
            interval=2,
            max_hold=8,
            update_penalty=0.1,
            switch_penalty=0.1,
        ),
    )

    assert report["role_update_rate"] == 0.5
    assert report["mean_transition_cost"] > 0
    assert report["mean_reward_with_transition_cost"] < report["mean_reward"]


def test_replay_threshold_is_selected_on_validation_and_can_be_frozen() -> None:
    cfg = _config()
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=_warm_start(cfg))
    kwargs = dict(
        policy=policy,
        data=_binary_segment_data(),
        cfg=cfg,
        split="val",
        episodes=2,
        horizon=3,
        seed=73,
        selection_seed=7,
        topology_kind="ring",
        topology_seed=23,
        cost_model=RealizedResourceCost(0.0, message_dim=4),
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
        device=torch.device("cpu"),
    )
    calibrated = evaluate_replay_policy(
        **kwargs, select_calibration_threshold=True
    )
    frozen = evaluate_replay_policy(
        **kwargs,
        calibration_threshold=calibrated["validation_selected_threshold"],
    )

    assert calibrated["calibrated_f1"] >= calibrated["f1"]
    assert frozen["calibrated_f1"] == calibrated["calibrated_f1"]
    assert frozen["prediction_target_sha256"] == calibrated["prediction_target_sha256"]
    with pytest.raises(ValueError, match="validation-only"):
        evaluate_replay_policy(
            **{**kwargs, "split": "test"},
            select_calibration_threshold=True,
        )


def test_balanced_replay_evaluation_reports_both_target_classes() -> None:
    cfg = _config()
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=_warm_start(cfg))
    report = evaluate_replay_policy(
        policy,
        _binary_segment_data(),
        cfg,
        split="val",
        episodes=2,
        horizon=3,
        seed=13,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        cost_model=RealizedResourceCost(0.05, message_dim=4),
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
        device=torch.device("cpu"),
    )

    assert report["positive_targets"] == 9
    assert report["negative_targets"] == 9
    assert report["positive_target_rate"] == 0.5
    assert report["nonfinite_event_score_rate"] == 0.0
    assert report["auprc"] == report["system_auprc"]
    assert report["active_prediction_targets"] == report["finite_prediction_targets"]


def test_replay_evaluation_rejects_one_class_episode_sample() -> None:
    cfg = _config()
    data = _binary_segment_data()
    data.labels["event"][12:18] = 1
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=_warm_start(cfg))

    with pytest.raises(ValueError, match="positive and negative"):
        evaluate_replay_policy(
            policy,
            data,
            cfg,
            split="val",
            episodes=1,
            horizon=3,
            seed=13,
            selection_seed=17,
            topology_kind="ring",
            topology_seed=23,
            cost_model=RealizedResourceCost(0.05, message_dim=4),
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize("critic_mode", ["ippo", "rmappo"])
def test_real_replay_rollout_recomputes_same_log_probability(critic_mode: str) -> None:
    cfg = _config()
    policy = ReplayRolePolicy(cfg, role_mode="direct", state_dict=_warm_start(cfg))
    critic = (
        LocalValueCritic(cfg)
        if critic_mode == "ippo"
        else CentralizedCritic(cfg)
    )
    algorithm = ReplayPPOConfig(
        critic_mode=critic_mode,
        role_mode="direct",
        horizon=3,
        parallel_envs=2,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=1,
    )

    rollout = _collect_rollout(
        policy,
        critic,
        _data(),
        cfg,
        algorithm,
        rollout_seed=71,
        device=torch.device("cpu"),
    )
    recomputed, _ = _policy_sequence(policy, rollout, cfg)

    torch.testing.assert_close(recomputed, rollout.old_log_probs)
    assert torch.all(rollout.role_update_mask)
    assert not torch.any(rollout.transition_cost)
    torch.testing.assert_close(rollout.rewards, rollout.local_rewards.mean(dim=-1))
    expected_return_shape = (3, 2) if critic_mode == "rmappo" else (3, 2, 3)
    assert rollout.returns.shape == expected_return_shape
    assert rollout.advantages.shape == (3, 2, 3)
    assert torch.isfinite(rollout.returns).all()


def test_ippo_and_rmappo_one_update_use_paired_real_windows() -> None:
    cfg = _config()
    state = _warm_start(cfg)
    common = dict(
        role_mode="direct",
        horizon=3,
        parallel_envs=2,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=2,
        selection_seed=17,
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
    )
    data = _binary_segment_data()
    ippo = train_replay_ppo(
        data,
        cfg,
        state,
        ReplayPPOConfig(critic_mode="ippo", **common),
        seed=7,
        device="cpu",
    )
    rmappo = train_replay_ppo(
        data,
        cfg,
        state,
        ReplayPPOConfig(critic_mode="rmappo", **common),
        seed=7,
        device="cpu",
    )

    assert ippo["initial_actor_fingerprint"] == rmappo["initial_actor_fingerprint"]
    assert ippo["initial_actor_fingerprint"] != ippo["final_actor_fingerprint"]
    assert rmappo["initial_actor_fingerprint"] != rmappo["final_actor_fingerprint"]
    assert ippo["pairing_manifest"]["train"]["sha256"] == rmappo["pairing_manifest"]["train"]["sha256"]
    assert ippo["pairing_manifest"]["evaluation"]["sha256"] == rmappo["pairing_manifest"]["evaluation"]["sha256"]
    assert np.isfinite(ippo["history"][-1]["actor_loss"])
    assert np.isfinite(rmappo["history"][-1]["value_loss"])


def test_pairing_hash_depends_on_windows_not_resource_penalty() -> None:
    from autorole.train.replay_manifest import build_replay_schedule_manifest

    common = dict(
        data=_binary_segment_data(),
        cfg=_config(),
        split="train",
        seeds=[7, 13],
        horizon=3,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
    )
    baseline = build_replay_schedule_manifest(
        **common, resource_coefficient=0.0, resource_weights=(1, 1, 1, 1, 1)
    )
    measured = build_replay_schedule_manifest(
        **common, resource_coefficient=0.15, resource_weights=(0.15, 0.08, 6.46, 0.05, 0)
    )

    assert baseline["sha256"] == measured["sha256"]
    assert baseline["resource_cost"] != measured["resource_cost"]


def test_replay_ppo_cli_dry_run_validates_checkpoint_contract(tmp_path: Path) -> None:
    cfg = _config()
    data = _binary_segment_data()
    data.edge_index = np.asarray(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=np.int64
    )
    data.edge_weight = np.ones(data.edge_index.shape[1], dtype=np.float32)
    data.metadata["graph_provenance"] = "fixture/edges.csv"
    processed = tmp_path / "processed"
    checkpoint = tmp_path / "student.pt"
    save_sensor_graph(data, processed)
    torch.save(
        {
            "stage": "student",
            "cfg": cfg,
            "model": _warm_start(cfg),
            "data_fingerprint": processed_fingerprint(processed),
            "split_id": split_fingerprint(data.split.train),
        },
        checkpoint,
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_replay_ppo.py"),
            "--processed",
            str(processed),
            "--checkpoint",
            str(checkpoint),
            "--methods",
            "ippo_direct",
            "rmappo_latent",
            "--topology-regime",
            "episode_hybrid",
            "--role-update-mode",
            "periodic",
            "--role-update-interval",
            "3",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["dry_run"] is True
    assert payload["optimized_action"] == "five_stochastic_resource_gates_only"
    assert payload["replay_sampling_policy"] == BINARY_BALANCED_SAMPLING_POLICY
    assert payload["variants"] == ["ippo_direct", "rmappo_latent_d5"]
    assert payload["replay_topology_spec"]["mode"] == "episode_hybrid"
    assert payload["policy_topology_regime"] == "episode_hybrid"
    assert payload["role_update"]["mode"] == "periodic"
    assert payload["role_update"]["interval"] == 3
    assert "only when" in payload["role_update_likelihood_semantics"]
    assert len(payload["physical_topology_hash"]) == 64
    assert payload["training_budget"]["updates"] == 12
    assert payload["training_budget"]["evaluation_split"] == "val"


def test_replay_ppo_experiment_config_is_validated_and_cli_can_override(
    tmp_path: Path,
) -> None:
    cfg = _config()
    data = _binary_segment_data()
    data.edge_index = np.asarray(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=np.int64
    )
    data.edge_weight = np.ones(data.edge_index.shape[1], dtype=np.float32)
    data.metadata["graph_provenance"] = "fixture/edges.csv"
    processed = tmp_path / "processed"
    checkpoint = tmp_path / "student.pt"
    experiment = tmp_path / "experiment.yaml"
    save_sensor_graph(data, processed)
    torch.save(
        {
            "stage": "student",
            "cfg": cfg,
            "model": _warm_start(cfg),
            "data_fingerprint": processed_fingerprint(processed),
            "split_id": split_fingerprint(data.split.train),
        },
        checkpoint,
    )
    experiment.write_text(
        json.dumps(
            {
                "schema": "autorole.replay-ppo-experiment",
                "schema_version": 1,
                "arguments": {
                    "processed": str(processed),
                    "checkpoint": str(checkpoint),
                    "methods": ["ippo_direct"],
                    "seeds": [7, 13],
                    "topology_regime": "seeded_virtual",
                    "role_update_mode": "every_step",
                    "device": "cpu",
                },
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_replay_ppo.py"),
            "--experiment-config",
            str(experiment),
            "--topology-regime",
            "episode_hybrid",
            "--role-update-mode",
            "periodic",
            "--role-update-interval",
            "3",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["experiment_config"]["path"] == str(experiment)
    assert len(payload["experiment_config"]["sha256"]) == 64
    assert payload["variants"] == ["ippo_direct"]
    assert payload["seeds"] == [7, 13]
    assert payload["replay_topology_spec"]["mode"] == "episode_hybrid"
    assert payload["role_update"]["mode"] == "periodic"
    assert payload["role_update"]["interval"] == 3


def test_replay_ppo_cli_accepts_compatible_multitask_virtual_view_warm_start(
    tmp_path: Path,
) -> None:
    cfg = _config()
    data = _binary_segment_data()
    data.edge_index = np.asarray(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=np.int64
    )
    data.edge_weight = np.ones(data.edge_index.shape[1], dtype=np.float32)
    data.metadata.update(
        coordinate_provenance="seeded_virtual_uniform:seed=23",
        graph_provenance="seeded_virtual:random_connected:seed=23",
        topology_claim="communication_domain_randomization_not_physical_geometry",
    )
    processed = tmp_path / "processed"
    checkpoint = tmp_path / "multitask_pretrain.pt"
    save_sensor_graph(data, processed)
    torch.save(
        {
            "stage": "multitask_pretrain",
            "cfg": cfg,
            "model": _warm_start(cfg),
            "data_fingerprint": processed_fingerprint(processed),
            "split_id": split_fingerprint(data.split.train),
        },
        checkpoint,
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_replay_ppo.py"),
            "--processed",
            str(processed),
            "--checkpoint",
            str(checkpoint),
            "--methods",
            "rmappo_latent",
            "--topology-regime",
            "seeded_virtual",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["checkpoint_stage"] == "multitask_pretrain"
    assert payload["policy_topology_regime"] == "seeded_virtual"
    assert payload["processed_topology_provenance"]["edge_count"] > 0
    assert payload["processed_topology_provenance"]["real_topology_eligible"] is False
    assert payload["run_kind"] == "exploratory"
    assert payload["paper_eligible"] is False
