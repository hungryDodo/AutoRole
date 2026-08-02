from __future__ import annotations

import pytest

from autorole.train.reconstruction_reporting import summarize_reconstruction_ablation


def _report(seed: int, full: float, local: float) -> dict:
    return {
        "split": "val",
        "held_out_test_consulted": False,
        "processed_fingerprint": "a" * 64,
        "checkpoint": f"seed-{seed}.pt",
        "checkpoint_sha256": format(seed, "064x"),
        "checkpoint_seed": seed,
        "deployable_reconstruction_head": True,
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
            "full_messages": {"metrics": {"rmse": full}},
            "local_only": {"metrics": {"rmse": local}},
            "message_vs_local_rmse_reduction": (local - full) / local,
        },
    }


def test_reconstruction_summary_requires_replicated_deployable_gain() -> None:
    reports = [
        (f"seed-{seed}.json", chr(98 + index) * 64, _report(seed, full, 1.0))
        for index, (seed, full) in enumerate(((7, 0.7), (13, 0.8), (23, 1.1)))
    ]

    summary = summarize_reconstruction_ablation(reports)

    assert summary["aggregate"]["improved_runs"] == 2
    assert summary["decision"]["replicated_message_value"] is True
    assert summary["decision"]["action"] == "allow_quantization_and_ctde_reconnect"


def test_reconstruction_summary_rejects_test_consultation() -> None:
    report = _report(7, 0.7, 1.0)
    report["held_out_test_consulted"] = True

    with pytest.raises(ValueError, match="validation-only"):
        summarize_reconstruction_ablation([("report.json", "b" * 64, report)])


def test_reconstruction_summary_rejects_inconsistent_reduction() -> None:
    report = _report(7, 0.7, 1.0)
    report["evaluation"]["message_vs_local_rmse_reduction"] = 0.9

    with pytest.raises(ValueError, match="disagrees"):
        summarize_reconstruction_ablation([("report.json", "b" * 64, report)])
