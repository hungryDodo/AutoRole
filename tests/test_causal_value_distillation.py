from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from autorole.sim.causal_value_distillation import (
    ValueDistillationConfig,
    listwise_soft_value_loss,
    run_value_distillation,
    soft_value_targets,
)


ROOT = Path(__file__).resolve().parents[1]


def test_soft_value_targets_preserve_full_teacher_ranking() -> None:
    losses = torch.tensor([[0.3, 0.1, 0.2], [0.5, 0.5, 0.8]])
    targets = soft_value_targets(losses, temperature=0.1)

    torch.testing.assert_close(targets.sum(dim=1), torch.ones(2))
    assert targets[0, 1] > targets[0, 2] > targets[0, 0]
    torch.testing.assert_close(targets[1, 0], targets[1, 1])
    good_logits = torch.log(targets)
    bad_logits = -good_logits
    assert listwise_soft_value_loss(good_logits, losses, 0.1) < listwise_soft_value_loss(
        bad_logits, losses, 0.1
    )


def test_config_rejects_train_validation_seed_overlap() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        ValueDistillationConfig(train_seeds=(1, 2), validation_seeds=(2, 3))


def test_smoke_reports_task_regret_for_contextual_and_recurrent_students() -> None:
    config = ValueDistillationConfig(
        node_count=10,
        horizon=2,
        steps=12,
        train_seeds=(1,),
        validation_seeds=(2,),
        epochs=1,
        student_kinds=("contextual_small", "recurrent_current"),
    )
    result = run_value_distillation(config)

    assert result["train_validation_seed_overlap"] == []
    assert result["action_count"] == 10
    assert result["train_fitted_static"]["mean_task_regret"] >= -1e-12
    for row in result["results"].values():
        assert row["parameters"] > 0
        assert row["mean_task_regret"] >= -1e-12
        assert row["mean_task_loss"] == pytest.approx(
            row["mean_teacher_task_loss"] + row["mean_task_regret"]
        )
        assert len(row["validation_by_seed"]) == 1
        assert isinstance(row["regret_reduction_vs_train_static"], float)


def test_random_connected_uses_a_fixed_graph_across_disjoint_task_seeds() -> None:
    config = ValueDistillationConfig(
        node_count=10,
        horizon=2,
        topology="random_connected",
        topology_seed=71,
        steps=8,
        train_seeds=(1,),
        validation_seeds=(2,),
        epochs=1,
        student_kinds=("contextual_small",),
    )
    result = run_value_distillation(config)

    assert result["config"]["topology"] == "random_connected"
    assert result["feature_count"] > 0
    assert result["action_count"] >= 3


def test_runner_dry_run_validates_contract_without_writing(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/run_causal_value_distillation.py"),
        "--contract",
        str(ROOT / "configs/experiments/causal_value_distillation_exploration_v1.json"),
        "--output-json",
        str(output),
        "--dry-run",
    ]
    completed = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    payload = json.loads(completed.stdout)

    assert payload["ready"] is True
    assert payload["train_validation_seed_overlap"] == []
    assert not output.exists()
