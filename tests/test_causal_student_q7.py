from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from autorole.sim.causal_student import ContextualStudent, ImitationConfig, RecurrentStudent
from autorole.sim.causal_student_q7 import (
    Q7ProxyConfig,
    contextual_logits_q7,
    quantize_q7,
    recurrent_logits_q7,
    run_q7_proxy_sweep,
    run_value_q7_proxy_sweep,
)
from autorole.sim.causal_value_distillation import ValueDistillationConfig


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / (
    "configs/experiments/causal_student_q7_random_connected_proxy_exploration_v1.json"
)
VALUE_CONTRACT = ROOT / (
    "configs/experiments/causal_value_student_q7_random_connected_n20_h3_exploration_v1.json"
)


def test_q7_rounding_and_saturation_are_deterministic() -> None:
    values = torch.tensor([-2.0, -0.5 / 128, 0.5 / 128, 2.0])
    expected = torch.tensor([-1.0, -1.0 / 128, 1.0 / 128, 127.0 / 128])
    torch.testing.assert_close(quantize_q7(values), expected, rtol=0, atol=0)


def test_contextual_and_recurrent_outputs_stay_on_q7_grid() -> None:
    torch.manual_seed(4)
    features = torch.linspace(-0.8, 0.8, 18).reshape(3, 6)
    contextual = ContextualStudent(6, 4, (8,))
    recurrent = RecurrentStudent(6, 4, hidden_size=8)

    contextual_logits = contextual_logits_q7(contextual, features)
    recurrent_logits = recurrent_logits_q7(recurrent, features)

    assert contextual_logits.shape == (3, 4)
    assert recurrent_logits.shape == (3, 4)
    torch.testing.assert_close(contextual_logits * 128, torch.round(contextual_logits * 128))
    torch.testing.assert_close(recurrent_logits * 128, torch.round(recurrent_logits * 128))


def test_small_proxy_sweep_is_deterministic_and_reports_task_regret() -> None:
    config = Q7ProxyConfig(
        imitation=ImitationConfig(
            node_count=10,
            horizon=2,
            topology="ring",
            steps=8,
            train_seeds=(1,),
            validation_seeds=(2,),
            epochs=1,
            student_kinds=("contextual_small", "recurrent_current"),
        ),
        model_seed=9,
    )
    first = run_q7_proxy_sweep(config)
    second = run_q7_proxy_sweep(config)

    assert first == second
    assert "not MCU/C++ parity" in first["evidence_boundary"]
    for row in first["results"].values():
        assert 0.0 <= row["action_agreement"] <= 1.0
        assert 0.0 <= row["float_logits_outside_q7_range_fraction"] <= 1.0
        assert 0.0 <= row["q7_logits_at_storage_endpoint_fraction"] <= 1.0
        assert row["float_unique_actions"] >= 1
        assert row["q7_unique_actions"] >= 1
        assert row["mean_absolute_logit_delta"] >= 0.0
        assert row["q7_teacher_gap"] >= -1e-12
        assert np.isfinite(row["q7_minus_float_task_regret"])


def test_runner_dry_run_does_not_materialize_output(tmp_path: Path) -> None:
    output = tmp_path / "must_not_exist.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_causal_student_q7.py"),
            "--contract-path",
            str(CONTRACT),
            "--student-kinds",
            "contextual_small",
            "recurrent_current",
            "--steps",
            "8",
            "--epochs",
            "1",
            "--topology",
            "random_connected",
            "--output-json",
            str(output),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    plan = json.loads(completed.stdout)
    assert plan["dry_run"] is True
    assert not output.exists()


def test_value_ranking_proxy_reports_float_and_q7_regret_capture() -> None:
    config = ValueDistillationConfig(
        node_count=10,
        horizon=2,
        steps=8,
        train_seeds=(1,),
        validation_seeds=(2,),
        epochs=1,
        student_kinds=("contextual_small",),
    )
    result = run_value_q7_proxy_sweep(config)
    row = result["results"]["contextual_small"]

    assert result["schema"].startswith("autorole.causal-value-student-q7")
    assert np.isfinite(row["float_regret_reduction_vs_train_static"])
    assert np.isfinite(row["q7_regret_reduction_vs_train_static"])
    assert row["q7_minus_float_regret_capture"] == (
        row["q7_regret_reduction_vs_train_static"]
        - row["float_regret_reduction_vs_train_static"]
    )


def test_value_q7_runner_dry_run_does_not_materialize_output(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_causal_value_student_q7.py"),
            "--contract",
            str(VALUE_CONTRACT),
            "--output-json",
            str(output),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    plan = json.loads(completed.stdout)
    assert plan["ready"] is True
    assert plan["topology"] == "random_connected"
    assert not output.exists()
