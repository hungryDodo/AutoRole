from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.train.reconstruction_scale_reporting import (
    summarize_reconstruction_task_scale,
)


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_SCRIPT = ROOT / "scripts/summarize_reconstruction_task_scale.py"


def _report(seed: int, stage: str, mode: str, rmse: float) -> dict:
    parent_hash = format(seed + 100, "064x")
    checkpoint_hash = format(
        seed + (1_000 if stage == "multitask_qat" else 200), "064x"
    )
    return {
        "split": "val",
        "held_out_test_consulted": False,
        "processed_fingerprint": "a" * 64,
        "checkpoint": f"{stage}-{seed}.pt",
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_seed": seed,
        "checkpoint_stage": stage,
        "checkpoint_quantization_mode": mode,
        "checkpoint_quantization_contract": "continuous_q7_v2",
        "checkpoint_deployment_config_sha256": "c" * 64,
        "task_scale_comparison_deployment_sha256": "e" * 64,
        "deployable_reconstruction_head": True,
        "ptq_q7_parent": stage == "multitask_ptq",
        "quantization_transform": (
            {
                "weights_updated": False,
                "source_checkpoint_immutable": True,
                "source_stage": "neighbor_recovery_finetune",
                "source_quantization_mode": "float",
                "evaluation_quantization_mode": "qat_q7",
            }
            if stage == "multitask_ptq"
            else None
        ),
        "initialization_parent": {"checkpoint_sha256": parent_hash},
        "task_weights": {
            "reconstruction": 1.0,
            "forecast": 0.0,
            "aggregation": 0.0,
            "event": 0.0,
        },
        "optimization_contract": {
            "schema": "autorole.reconstruction-optimization-contract.v1",
            "epochs": 4,
            "steps_per_epoch": 64,
            "learning_rate": 0.0002,
            "task_output_scale_log2": 0,
        },
        "evaluation": {
            "schema": "autorole.masked-reconstruction-evaluation.v1",
            "split": "val",
            "held_out_test_consulted": False,
            "steps": 64,
            "seed": 100_023,
            "mask_ratio": 0.25,
            "mask_mode": "node_block",
            "block_length": 8,
            "mask_channels": [0],
            "topology_provenance": "fixture",
            "topology_sha256": "f" * 64,
            "quantization_contract": "continuous_q7_v2",
            "task_output_scale_log2": 0,
            "task_output_storage_scale": 1.0 / 128.0,
            "reconstruction_decoder": "model.task_head",
            "full_messages": {"metrics": {"rmse": rmse}},
            "local_only": {"metrics": {"rmse": rmse + 0.5}},
            "message_vs_local_rmse_reduction": 0.5 / (rmse + 0.5),
        },
    }


def _groups() -> dict:
    grouped = {name: [] for name in ("float", "ptq", "qat", "task_scale")}
    for seed in (7, 13, 23):
        float_report = _report(seed, "neighbor_recovery_finetune", "float", 0.4)
        ptq_report = _report(seed, "multitask_ptq", "qat_q7", 0.8)
        ptq_report["checkpoint_sha256"] = float_report["checkpoint_sha256"]
        qat_report = _report(seed, "multitask_qat", "qat_q7", 0.5)
        scaled = deepcopy(qat_report)
        scaled["checkpoint"] = f"multitask_qat_task_scale-{seed}.pt"
        scaled["checkpoint_sha256"] = format(seed + 2_000, "064x")
        scaled["evaluation"]["full_messages"]["metrics"]["rmse"] = 0.45
        local_rmse = scaled["evaluation"]["local_only"]["metrics"]["rmse"]
        scaled["evaluation"]["message_vs_local_rmse_reduction"] = (
            local_rmse - 0.45
        ) / local_rmse
        scaled["optimization_contract"]["task_output_scale_log2"] = 1
        scaled["checkpoint_quantization_contract"] = (
            "continuous_q7_task_scale_v3"
        )
        scaled["checkpoint_deployment_config_sha256"] = "d" * 64
        scaled["evaluation"]["quantization_contract"] = (
            "continuous_q7_task_scale_v3"
        )
        scaled["evaluation"]["task_output_scale_log2"] = 1
        scaled["evaluation"]["task_output_storage_scale"] = 1.0 / 64.0
        scaled["task_output_scale_initialization"] = {
            "schema": "autorole.task-output-scale-initialization.v1",
            "source_scale_log2": 0,
            "target_scale_log2": 1,
            "task_head_divisor": 2.0,
            "preserves_prequantization_semantic_output": True,
        }
        for name, report in (
            ("float", float_report),
            ("ptq", ptq_report),
            ("qat", qat_report),
            ("task_scale", scaled),
        ):
            grouped[name].append((f"{name}-{seed}.json", "b" * 64, report))
    return grouped


def test_task_scale_summary_validates_replicated_improvement() -> None:
    summary = summarize_reconstruction_task_scale(_groups())

    assert summary["task_scale"]["improved_runs"] == 3
    assert summary["decision"]["replicated_improvement"] is True
    assert summary["decision"]["action"] == (
        "retain_task_scale_v3_for_export_validation"
    )


def test_task_scale_summary_rejects_unmatched_parent() -> None:
    grouped = _groups()
    grouped["task_scale"][0][2]["initialization_parent"][
        "checkpoint_sha256"
    ] = "f" * 64

    with pytest.raises(ValueError, match="same float parent"):
        summarize_reconstruction_task_scale(grouped)


def test_task_scale_summary_rejects_evaluation_scale_mismatch() -> None:
    grouped = _groups()
    grouped["task_scale"][0][2]["evaluation"]["task_output_scale_log2"] = 0

    with pytest.raises(ValueError, match="evaluation/storage contract"):
        summarize_reconstruction_task_scale(grouped)


def test_task_scale_summary_rejects_non_scale_deployment_change() -> None:
    grouped = _groups()
    grouped["task_scale"][0][2][
        "task_scale_comparison_deployment_sha256"
    ] = "9" * 64

    with pytest.raises(ValueError, match="beyond scale"):
        summarize_reconstruction_task_scale(grouped)


def test_task_scale_cli_binds_inputs_and_requires_replace(tmp_path: Path) -> None:
    arguments = []
    for group, reports in _groups().items():
        option = "--task-scale-report" if group == "task_scale" else f"--{group}-report"
        for index, (_, _, report) in enumerate(reports):
            path = tmp_path / f"{group}-{index}.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            arguments.extend((option, str(path)))
    output = tmp_path / "summary.json"
    command = [sys.executable, str(SUMMARY_SCRIPT), *arguments, "--out", str(output)]

    subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert "out" not in payload
    assert "dry_run" not in payload
    assert len(payload["input_reports"]["float"][0]["sha256"]) == 64
    rejected = subprocess.run(command, check=False, capture_output=True, text=True)
    assert rejected.returncode == 2
    assert "without --replace" in rejected.stderr
    subprocess.run([*command, "--replace"], check=True, capture_output=True, text=True)
