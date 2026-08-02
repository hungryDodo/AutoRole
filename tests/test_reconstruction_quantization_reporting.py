from __future__ import annotations

import pytest

from autorole.train.reconstruction_reporting import (
    summarize_reconstruction_quantization,
)


def _report(seed: int, stage: str, mode: str, rmse: float) -> dict:
    parent_hash = format(seed + 100, "064x")
    checkpoint_hash = format(seed + (1_000 if stage == "multitask_qat" else 200), "064x")
    return {
        "split": "val",
        "held_out_test_consulted": False,
        "processed_fingerprint": "a" * 64,
        "checkpoint": f"{stage}-{seed}.pt",
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_seed": seed,
        "checkpoint_stage": stage,
        "checkpoint_quantization_mode": mode,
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
            "reconstruction_decoder": "model.task_head",
            "full_messages": {"metrics": {"rmse": rmse}},
            "local_only": {"metrics": {"rmse": rmse + 0.5}},
            "message_vs_local_rmse_reduction": 0.5 / (rmse + 0.5),
        },
    }


def test_quantization_summary_validates_pairing_and_recovery() -> None:
    grouped = {"float": [], "ptq": [], "qat": []}
    for seed in (7, 13, 23):
        float_report = _report(seed, "neighbor_recovery_finetune", "float", 0.4)
        ptq_report = _report(seed, "multitask_ptq", "qat_q7", 0.8)
        ptq_report["checkpoint_sha256"] = float_report["checkpoint_sha256"]
        qat_report = _report(seed, "multitask_qat", "qat_q7", 0.5)
        for index, (name, report) in enumerate(
            (("float", float_report), ("ptq", ptq_report), ("qat", qat_report))
        ):
            grouped[name].append((f"{name}-{seed}.json", chr(98 + index) * 64, report))

    summary = summarize_reconstruction_quantization(grouped)

    assert summary["quantization"]["mean_ptq_loss_recovered_by_qat"] == pytest.approx(0.75)
    assert summary["quantization"]["qat_improves_over_ptq_runs"] == 3
    assert summary["decision"]["qat_recovery_replicated"] is True
    assert summary["decision"]["qat_is_lossless_at_mean"] is False


def test_quantization_summary_rejects_different_optimization_budget() -> None:
    grouped = {"float": [], "ptq": [], "qat": []}
    for name, stage, mode, rmse in (
        ("float", "neighbor_recovery_finetune", "float", 0.4),
        ("ptq", "multitask_ptq", "qat_q7", 0.8),
        ("qat", "multitask_qat", "qat_q7", 0.5),
    ):
        report = _report(7, stage, mode, rmse)
        if name == "ptq":
            report["checkpoint_sha256"] = _report(
                7, "neighbor_recovery_finetune", "float", 0.4
            )["checkpoint_sha256"]
        if name == "qat":
            report["optimization_contract"]["epochs"] = 2
        grouped[name].append((f"{name}.json", "b" * 64, report))

    with pytest.raises(ValueError, match="optimization budgets"):
        summarize_reconstruction_quantization(grouped)
