from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from autorole.export.int8_export import export_model_header
from autorole.train.checkpoints import sha256_file
from autorole.train.continuous_role_trajectory import (
    validate_integer_role_trajectory,
    write_integer_role_trajectory,
)
from autorole.train.integer_reconstruction import (
    evaluate_integer_masked_reconstruction,
)
from test_integer_reconstruction import _fixture


def _report(tmp_path: Path) -> dict:
    data, checkpoint = _fixture(continuous=True)
    data.metadata["sequence_reset_indices"] = [0, 18, 20]
    checkpoint_path = tmp_path / "continuous.pt"
    torch.save(checkpoint, checkpoint_path)
    header = tmp_path / "weights_autorole.h"
    export_model_header(checkpoint["cfg"], checkpoint_path, header)
    report = evaluate_integer_masked_reconstruction(
        data,
        checkpoint,
        str(header),
        checkpoint_sha256=sha256_file(checkpoint_path),
        processed_fingerprint=checkpoint["data_fingerprint"],
        max_steps=4,
        mask_ratio=0.5,
        block_length=2,
        mask_channels=(0,),
        trajectory_node=0,
    )
    report["_header_sha256"] = sha256_file(header)
    return report


def _identity(report: dict) -> dict:
    return {
        "node_index": report["trajectory"]["node_index"],
        "split": report["split"],
        "held_out_test_consulted": report["held_out_test_consulted"],
        "quantization_contract": report["quantization_contract"],
        "task_output_scale_log2": report["task_output_scale_log2"],
        "mask": {
            "mode": "node_block",
            "ratio": report["mask_ratio"],
            "block_length": report["block_length"],
            "channels": report["mask_channels"],
            "seed": report["seed"],
        },
        "topology": {
            "provenance": report["topology_provenance"],
            "sha256": report["topology_sha256"],
            "mailbox_slot_order": "destination_incoming_source_order",
        },
        "provenance": {
            "processed_fingerprint": report["export_data_fingerprint"],
            "checkpoint_sha256": report["export_checkpoint_sha256"],
            "checkpoint_stage": report["export_checkpoint_stage"],
            "header_sha256": report["_header_sha256"],
            "node_id": report["trajectory"]["node_id"],
        },
    }


def test_continuous_trajectory_is_exact_deterministic_and_reset_safe(
    tmp_path: Path,
) -> None:
    report = _report(tmp_path)
    records = report["trajectory"]["records"]
    assert len(records) == 4
    assert records[0]["state_reset_event"] is True
    assert records[2]["state_reset_event"] is True
    assert records[0]["role_switch_l1_q8"] == 0
    assert records[2]["role_switch_l1_q8"] == 0
    for record in records:
        assert len(record["role_latent_q7"]) == 5
        assert len(record["action_q8"]) == 5
        assert record["action_q8"] == [
            value + 128 for value in record["role_latent_q7"]
        ]

    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first = write_integer_role_trajectory(first_path, records, _identity(report))
    second = write_integer_role_trajectory(second_path, records, _identity(report))
    assert first["binary_sha256"] == second["binary_sha256"]
    assert first["input_stream_sha256"] == second["input_stream_sha256"]
    assert first["expected_output_crc32_ieee"] == second[
        "expected_output_crc32_ieee"
    ]
    assert first_path.with_suffix(".bin").read_bytes() == second_path.with_suffix(
        ".bin"
    ).read_bytes()
    assert validate_integer_role_trajectory(first_path) == first


def test_continuous_trajectory_rejects_a_changed_binary(tmp_path: Path) -> None:
    report = _report(tmp_path)
    path = tmp_path / "trajectory.json"
    write_integer_role_trajectory(
        path, report["trajectory"]["records"], _identity(report)
    )
    binary_path = path.with_suffix(".bin")
    damaged = bytearray(binary_path.read_bytes())
    damaged[len(damaged) // 2] ^= 0x01
    binary_path.write_bytes(damaged)
    with pytest.raises(ValueError, match="binary SHA-256 mismatch"):
        validate_integer_role_trajectory(path)


def test_continuous_trajectory_rejects_a_changed_source_digest(tmp_path: Path) -> None:
    report = _report(tmp_path)
    path = tmp_path / "trajectory.json"
    manifest = write_integer_role_trajectory(
        path, report["trajectory"]["records"], _identity(report)
    )
    manifest["source_index_reset_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="stream digest mismatch"):
        validate_integer_role_trajectory(path)
