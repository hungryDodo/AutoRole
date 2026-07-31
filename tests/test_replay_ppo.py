from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import pytest
import subprocess
import sys
import torch

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.models.cell import AutoRoleCell
from autorole.models.ctde import CentralizedCritic
from autorole.sim.data_replay import BINARY_BALANCED_SAMPLING_POLICY
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.checkpoints import processed_fingerprint, split_fingerprint
from autorole.train.replay_evaluation import (
    RealizedResourceCost,
    evaluate_replay_policy,
)
from autorole.train.replay_policy import LocalValueCritic, ReplayRolePolicy
from autorole.train.replay_ppo import (
    ReplayPPOConfig,
    _collect_rollout,
    _policy_sequence,
    train_replay_ppo,
)
from autorole.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"].update(num_nodes=3, num_steps=24)
    cfg["model"].update(
        sensor_dim=2,
        hidden_dim=8,
        message_dim=4,
        task_dim=2,
        sensor_embed_dim=8,
        msg_embed_dim=8,
        role_count=5,
        role_latent_dim=5,
        state_depth=2,
    )
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 2
    return cfg


def _data() -> SensorGraphData:
    rng = np.random.default_rng(19)
    values = rng.normal(size=(24, 3, 2)).astype(np.float32)
    labels = (np.arange(24)[:, None] % 3 == 0).astype(np.float32)
    labels = np.repeat(labels, 3, axis=1)
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(24, dtype=np.float64),
        node_ids=["node-0", "node-1", "node-2"],
        channel_names=["temperature", "particulate"],
        labels={"event": labels},
        metadata={
            "dataset": "replay_ppo_fixture",
            "groups_by_time": ["train-run"] * 12
            + ["val-run"] * 6
            + ["test-run"] * 6,
            "sequence_reset_indices": [0, 12, 18],
        },
        split=SplitInfo(
            train=np.arange(0, 12, dtype=np.int64),
            val=np.arange(12, 18, dtype=np.int64),
            test=np.arange(18, 24, dtype=np.int64),
        ),
    )


def _warm_start(cfg: dict) -> dict[str, torch.Tensor]:
    torch.manual_seed(29)
    return AutoRoleCell(cfg).state_dict()


def _binary_segment_data() -> SensorGraphData:
    data = _data()
    data.labels["event"][:6] = 0
    data.labels["event"][6:12] = 1
    data.labels["event"][12:15] = 0
    data.labels["event"][15:18] = 1
    data.metadata["groups_by_time"] = (
        ["train-normal"] * 6
        + ["train-fault"] * 6
        + ["val-normal"] * 3
        + ["val-fault"] * 3
        + ["test-run"] * 6
    )
    data.metadata["sequence_reset_indices"] = [0, 6, 12, 15, 18]
    return data


def _inputs(cfg: dict):
    torch.manual_seed(31)
    sensor = torch.randn(2, 3, 2)
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(2, 3, 8)
    messages = torch.randn(2, 3, 2, 4)
    metadata = torch.ones(2, 3, 2, 4)
    return sensor, mask, hidden, messages, metadata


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


def test_replay_ppo_cli_dry_run_validates_checkpoint_contract(tmp_path: Path) -> None:
    cfg = _config()
    data = _binary_segment_data()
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
