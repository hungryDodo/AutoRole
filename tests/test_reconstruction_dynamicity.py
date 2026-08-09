from __future__ import annotations

import numpy as np
import pytest
import torch

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_ctde import ReconstructionCTDEConfig
from autorole.train.reconstruction_dynamicity import (
    apply_dynamicity_control,
    decide_dynamicity,
    evaluate_dynamicity_control,
)
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from test_reconstruction_replay import _cfg, _data


def test_dynamicity_controls_preserve_the_declared_structure() -> None:
    gates = torch.tensor(
        [[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]], dtype=torch.float32
    )
    constants = np.asarray([0.25, 0.75], dtype=np.float32)

    dynamic = apply_dynamicity_control("full_dynamic", gates, constants=None)
    fixed = apply_dynamicity_control("train_rate_constant", gates, constants=constants)
    permuted = apply_dynamicity_control("node_permuted", gates, constants=None)

    torch.testing.assert_close(dynamic, gates)
    torch.testing.assert_close(fixed, torch.tensor([[[0.25, 0.75]]]).expand_as(gates))
    torch.testing.assert_close(permuted, torch.roll(gates, shifts=1, dims=1))
    torch.testing.assert_close(
        torch.sort(permuted, dim=1).values, torch.sort(gates, dim=1).values
    )


def _report(rmse: float, energy: float, episode_rmse: list[float]) -> dict:
    return {
        "rmse": rmse,
        "normalized_realized_energy": energy,
        "episode_metrics": [
            {"episode": index, "rmse": value} for index, value in enumerate(episode_rmse)
        ],
        "schedule_sha256": "a" * 64,
        "held_out_test_consulted": False,
        "split": "val",
    }


def test_dynamicity_decision_requires_rate_match_and_paired_wins() -> None:
    reports = {
        "warm_initial": _report(1.10, 0.50, [1.10] * 8),
        "full_dynamic": _report(0.90, 0.50, [0.90] * 8),
        "train_rate_constant": _report(1.00, 0.505, [1.00] * 8),
        "node_permuted": _report(1.02, 0.495, [1.02] * 8),
    }

    decision = decide_dynamicity(
        reports,
        energy_relative_tolerance=0.02,
        rmse_relative_improvement_min=0.01,
        paired_wins_min=6,
        required_paired_episodes=8,
        strict_tolerance=1e-6,
    )

    assert decision["passed"] is True
    assert decision["disposition"] == "admit_dynamic_role_mechanism_for_seed_expansion"
    assert decision["paired_wins"] == {
        "train_rate_constant": 8,
        "node_permuted": 8,
    }

    reports["train_rate_constant"] = _report(1.00, 0.52, [1.00] * 8)
    rejected = decide_dynamicity(
        reports,
        energy_relative_tolerance=0.02,
        rmse_relative_improvement_min=0.01,
        paired_wins_min=6,
        required_paired_episodes=8,
        strict_tolerance=1e-6,
    )
    assert rejected["passed"] is False
    assert rejected["disposition"] == "invalid_resource_match"


def test_dynamicity_decision_fails_closed_on_schedule_or_test_mismatch() -> None:
    reports = {
        "warm_initial": _report(1.10, 0.50, [1.10] * 8),
        "full_dynamic": _report(0.90, 0.50, [0.90] * 8),
        "train_rate_constant": _report(1.00, 0.50, [1.00] * 8),
        "node_permuted": _report(1.02, 0.50, [1.02] * 8),
    }
    reports["node_permuted"]["schedule_sha256"] = "b" * 64

    with pytest.raises(ValueError, match="schedule"):
        decide_dynamicity(
            reports,
            energy_relative_tolerance=0.02,
            rmse_relative_improvement_min=0.01,
            paired_wins_min=6,
            required_paired_episodes=8,
            strict_tolerance=1e-6,
        )


def test_dynamicity_calibration_is_train_only_and_uses_hardware_mailbox_slots() -> None:
    cfg = _cfg()
    cfg["graph"]["max_neighbors"] = 4
    cfg["hardware"]["max_mailbox_neighbors"] = 6
    cfg["model"]["quantization"] = {
        "enabled": True,
        "mode": "qat_q7",
        "int_bits": 8,
        "task_output_scale_log2": 1,
    }
    parent = AutoRoleCell(cfg)
    policy = ReconstructionRolePolicy(
        cfg,
        role_mode="direct",
        concentration=8.0,
        state_dict=parent.state_dict(),
    )
    algorithm = ReconstructionCTDEConfig(
        horizon=2,
        evaluation_episodes=2,
        train_mask_seed=200_007,
        validation_mask_seed=100_023,
        selection_seed=7,
    )

    report = evaluate_dynamicity_control(
        policy,
        _data(),
        cfg,
        algorithm,
        split="train",
        seed=700_007,
        episodes=2,
        control="full_dynamic",
        device=torch.device("cpu"),
        expected_mailbox_slots=6,
    )

    assert report["split"] == "train"
    assert report["held_out_test_consulted"] is False
    assert len(report["episode_metrics"]) == 2
    assert report["graph_max_neighbors"] == 4
    assert report["hardware_mailbox_slots"] == 6
    assert {row["mailbox_slots"] for row in report["source_windows"]} == {6}
    assert all(row["source_start"] < 16 for row in report["source_windows"])


def test_each_dynamicity_episode_resets_conditional_head_schedule() -> None:
    cfg = _cfg()
    cfg["graph"]["max_neighbors"] = 4
    cfg["hardware"]["max_mailbox_neighbors"] = 6
    cfg["model"]["quantization"] = {
        "enabled": True,
        "mode": "qat_q7",
        "int_bits": 8,
        "task_output_scale_log2": 1,
    }
    parent = AutoRoleCell(cfg)
    policy = ReconstructionRolePolicy(
        cfg,
        role_mode="direct",
        concentration=8.0,
        state_dict=parent.state_dict(),
    )
    algorithm = ReconstructionCTDEConfig(horizon=3, evaluation_episodes=2)
    common = dict(
        policy=policy,
        data=_data(),
        cfg=cfg,
        algorithm=algorithm,
        split="train",
        control="full_dynamic",
        device=torch.device("cpu"),
        expected_mailbox_slots=6,
    )

    paired = evaluate_dynamicity_control(seed=700_007, episodes=2, **common)
    isolated = evaluate_dynamicity_control(seed=700_008, episodes=1, **common)
    paired_second = {k: v for k, v in paired["episode_metrics"][1].items() if k != "episode"}
    isolated_first = {k: v for k, v in isolated["episode_metrics"][0].items() if k != "episode"}

    assert paired_second == isolated_first
