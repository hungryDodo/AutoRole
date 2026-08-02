from __future__ import annotations

import numpy as np
import torch

from autorole.sim.data_replay import (
    BINARY_BALANCED_SAMPLING_POLICY,
    SensorGraphReplayFactory,
)
from autorole.sim.replay_faults import SignalHoldoutSpec, apply_signal_holdout
from autorole.train.replay_evaluation import (
    RealizedResourceCost,
    evaluate_replay_policy,
)
from autorole.train.replay_manifest import build_replay_schedule_manifest
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_reporting import aggregate_replay_runs
from autorole.train.role_update_sweep import evaluate_role_update_sweep
from autorole.sim.role_transition import RoleUpdateConfig
from replay_test_support import (
    binary_segment_data,
    replay_config,
    replay_data,
    warm_start,
)


def test_signal_holdout_is_deterministic_split_separated_and_nonmutating() -> None:
    values = np.arange(4 * 8 * 3, dtype=np.float32).reshape(4, 8, 3)
    mask = np.ones_like(values)
    spec = SignalHoldoutSpec(channel=1, fraction=0.25, seed=41)

    first_x, first_mask, first = apply_signal_holdout(
        values, mask, split="train", episode_seed=7, spec=spec
    )
    repeated_x, repeated_mask, repeated = apply_signal_holdout(
        values, mask, split="train", episode_seed=7, spec=spec
    )
    _, _, validation = apply_signal_holdout(
        values, mask, split="val", episode_seed=7, spec=spec
    )

    held = np.asarray(first["held_node_indices"], dtype=np.int64)
    np.testing.assert_array_equal(first_x, repeated_x)
    np.testing.assert_array_equal(first_mask, repeated_mask)
    assert first == repeated
    assert first["seed_material"] != validation["seed_material"]
    assert len(held) == 2
    assert np.all(first_x[:, held, 1] == 0)
    assert np.all(first_mask[:, held, 1] == 0)
    np.testing.assert_array_equal(first_x[..., [0, 2]], values[..., [0, 2]])
    np.testing.assert_array_equal(values, np.arange(values.size).reshape(values.shape))
    np.testing.assert_array_equal(mask, np.ones_like(mask))


def test_signal_holdout_never_hides_every_node_and_preserves_targets() -> None:
    data = replay_data()
    spec = SignalHoldoutSpec(channel=0, fraction=0.99, seed=17)
    factory = SensorGraphReplayFactory(
        data,
        split="val",
        episode_steps=3,
        signal_holdout=spec,
    )

    batch = factory(replay_config(), seed=29)
    held = batch.replay_info["signal_holdout"]["held_node_indices"]

    assert len(held) == data.x.shape[1] - 1
    np.testing.assert_array_equal(
        batch.event_region, data.labels["event"][batch.source_indices]
    )
    assert np.all(batch.x[:, held, 0] == 0)
    assert np.all(batch.mask[:, held, 0] == 0)
    assert factory.describe()["signal_holdout"] == spec.as_dict()


def test_holdout_schedule_manifest_binds_exact_nodes_and_hash() -> None:
    common = dict(
        data=binary_segment_data(),
        cfg=replay_config(),
        split="val",
        seeds=[500_007, 500_008],
        horizon=3,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        resource_coefficient=0.0,
        resource_weights=(1, 1, 1, 1, 1),
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
    )
    spec = SignalHoldoutSpec(channel=0, fraction=1 / 3, seed=41)

    baseline = build_replay_schedule_manifest(**common)
    first = build_replay_schedule_manifest(**common, signal_holdout=spec)
    repeated = build_replay_schedule_manifest(**common, signal_holdout=spec)

    assert first["sha256"] == repeated["sha256"]
    assert first["sha256"] != baseline["sha256"]
    assert first["fault_model"] == {
        "signal_holdout": spec.as_dict()
    }
    assert all(
        episode["signal_holdout"]["held_nodes"] == 1
        for episode in first["episodes"]
    )


def test_replay_evaluation_reports_held_node_system_quality() -> None:
    cfg = replay_config()
    data = binary_segment_data()
    policy = ReplayRolePolicy(
        cfg, role_mode="direct", state_dict=warm_start(cfg)
    )
    spec = SignalHoldoutSpec(channel=0, fraction=1 / 3, seed=41)

    report = evaluate_replay_policy(
        policy,
        data,
        cfg,
        split="val",
        episodes=2,
        horizon=3,
        seed=500_007,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        cost_model=RealizedResourceCost(0.0, message_dim=4),
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
        device=torch.device("cpu"),
        signal_holdout=spec,
    )

    assert report["signal_holdout"] == spec.as_dict()
    assert report["held_node_predictions"] == 6
    assert report["held_positive_targets"] == 3
    assert report["held_negative_targets"] == 3
    assert report["held_auprc"] == report["system_held_auprc"]
    assert 0.0 <= report["held_task_active_rate"] <= 1.0
    assert all(window["signal_holdout"] for window in report["source_windows"])


def test_role_update_sweep_retains_held_node_selection_contract() -> None:
    cfg = replay_config()
    data = binary_segment_data()
    policy = ReplayRolePolicy(
        cfg, role_mode="direct", state_dict=warm_start(cfg)
    )
    spec = SignalHoldoutSpec(channel=0, fraction=1 / 3, seed=41)

    report = evaluate_role_update_sweep(
        policy,
        data,
        cfg,
        {"every_step": RoleUpdateConfig()},
        split="val",
        episodes=2,
        horizon=3,
        seed=500_007,
        selection_seed=17,
        topology_kind="ring",
        topology_seed=23,
        cost_model=RealizedResourceCost(0.0, message_dim=4),
        device=torch.device("cpu"),
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
        signal_holdout=spec,
    )

    assert report["selection_quality_metric"] == "held_auprc"
    assert report["schedule_manifest"]["fault_model"] == {
        "signal_holdout": spec.as_dict()
    }
    assert report["exploratory_ap_cost_pareto"] == ["every_step"]


def test_replay_aggregation_uses_held_quality_for_fault_task() -> None:
    def run(method: str, held_auprc: float, resource: float) -> dict:
        evaluation = {
            "mean_reward": 0.0,
            "auprc": 0.9 if method == "local_winner" else 0.8,
            "selective_auprc": 0.9,
            "coverage_adjusted_auprc": 0.5,
            "task_active_rate": 0.5,
            "mean_resource_utilization": resource,
            "mean_realized_energy_uj": resource,
            "mean_payload_elements": 1.0,
            "mean_attempted_hops": 1.0,
            "mean_attempted_hop_payload_elements": 1.0,
            "held_auprc": held_auprc,
            "held_task_active_rate": 0.5,
        }
        return {
            "method": method,
            "resource_coefficient": 0.0,
            "seed": 7,
            "initial_evaluation": evaluation,
            "final_evaluation": evaluation,
            "interventions": {},
        }

    report = aggregate_replay_runs(
        [run("local_winner", 0.2, 2.0), run("held_winner", 0.7, 1.0)],
        quality_metric="held_auprc",
    )

    assert report["selection_quality_metric"] == "held_auprc"
    assert [row["method"] for row in report["exploratory_pareto"]] == [
        "held_winner"
    ]
