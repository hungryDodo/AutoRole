from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from autorole.data.types import NormalizationStats, SensorGraphData, SplitInfo, save_sensor_graph
from autorole.export.int8_export import export_model_header
from autorole.train.multitask_pretrain import train_multitask_pretrain
from autorole.train.pretraining_contract import provenance_sha256
from autorole.train.replay_topology import ReplayTopologySpec
from autorole.utils.config import load_config


def _fixture(path: Path) -> SensorGraphData:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 2, 2)).astype(np.float32)
    data = SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(8),
        node_ids=["a", "b"],
        channel_names=["x", "y"],
        labels={"event": (x[..., 0] > 0).astype(np.int64)},
        metadata={"sequence_reset_indices": [0, 4], "run_ids": ["a"] * 4 + ["b"] * 4},
        split=SplitInfo(
            train=np.arange(6), val=np.asarray([6]), test=np.asarray([7])
        ),
        normalization=NormalizationStats(
            mean=np.zeros(2, dtype=np.float32),
            std=np.ones(2, dtype=np.float32),
            channel_names=["x", "y"],
        ),
    )
    save_sensor_graph(data, path)
    return data


def _config() -> dict:
    cfg = load_config("configs/default.yaml")
    cfg["graph"]["policy_topology"] = "line"
    cfg["graph"]["max_neighbors"] = 1
    cfg["hardware"]["max_mailbox_neighbors"] = 1
    cfg["model"]["hidden_dim"] = 4
    cfg["model"]["sensor_embed_dim"] = 4
    cfg["model"]["msg_embed_dim"] = 4
    cfg["model"]["message_dim"] = 2
    return cfg


def test_multitask_pretrain_dry_run_does_not_write(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    output = tmp_path / "out"

    report = train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=output,
        max_steps=4,
        dry_run=True,
    )

    assert report["dry_run"] is True
    assert report["task_elements"]["forecast"] > 0
    assert not output.exists()


def test_multitask_pretrain_one_epoch_writes_auditable_checkpoint(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    output = tmp_path / "out"

    report = train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=output,
        epochs=1,
        max_steps=6,
        sequence_chunk=3,
        device="cpu",
    )

    assert report["dry_run"] is False
    assert report["history"][0]["loss"] > 0
    assert (output / "multitask_pretrain.pt").is_file()
    assert (output / "report.json").is_file()


@pytest.mark.parametrize(
    "task_weights",
    [
        {"unknown": 1.0},
        {"reconstruction": float("nan")},
        {
            "reconstruction": 0.0,
            "forecast": 0.0,
            "aggregation": 0.0,
            "event": 0.0,
        },
    ],
)
def test_multitask_pretrain_rejects_unusable_task_weights_before_writing(
    tmp_path: Path, task_weights: dict[str, float]
) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    output = tmp_path / "invalid"

    with pytest.raises(ValueError, match="task weights"):
        train_multitask_pretrain(
            data,
            _config(),
            processed=processed,
            out_dir=output,
            epochs=1,
            max_steps=4,
            task_weights=task_weights,
            device="cpu",
        )

    assert not output.exists()


def test_neighbor_recovery_finetune_binds_parent_and_balanced_event_loss(
    tmp_path: Path,
) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    base = tmp_path / "base"
    train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=base,
        epochs=1,
        max_steps=6,
        device="cpu",
    )
    parent = torch.load(
        base / "multitask_pretrain.pt", map_location="cpu", weights_only=False
    )
    parent["stage"] = "student"
    parent_path = tmp_path / "student.pt"
    torch.save(parent, parent_path)

    report = train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=tmp_path / "fine",
        epochs=1,
        max_steps=6,
        mask_mode="node_block",
        mask_channels=(0,),
        event_class_balance=True,
        initial_checkpoint=parent_path,
        device="cpu",
    )
    payload = torch.load(
        tmp_path / "fine" / "neighbor_recovery_finetune.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert report["stage"] == payload["stage"] == "neighbor_recovery_finetune"
    assert payload["checkpoint_schema"] == "autorole.neighbor-recovery-finetune.v1"
    assert payload["initialization_parent"]["stage"] == "student"
    assert len(payload["event_class_weights"]) == 2


def test_multitask_pretrain_records_per_epoch_virtual_topology_schedule(
    tmp_path: Path,
) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    report = train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=tmp_path / "randomized",
        epochs=2,
        max_steps=6,
        sequence_chunk=3,
        training_topology_spec=ReplayTopologySpec(
            mode="seeded_virtual",
            train_families=("line",),
            held_out_families=(),
            topology_seed=23,
        ),
        device="cpu",
    )

    schedule = report["training_topology_schedule"]
    assert schedule["unit"] == "whole_epoch_single_graph"
    assert len(schedule["epochs"]) == 2
    assert {row["origin"] for row in schedule["epochs"]} == {"seeded_virtual"}
    assert all(len(row["graph_hash"]) == 64 for row in schedule["epochs"])
    assert report["training_topology_schedule_sha256"] == provenance_sha256(schedule)


def test_deployable_reconstruction_uses_model_task_head(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    report = train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=tmp_path / "deployable",
        epochs=1,
        max_steps=6,
        mask_channels=(0, 1),
        deployable_reconstruction_head=True,
        task_weights={
            "reconstruction": 1.0,
            "forecast": 0.0,
            "aggregation": 0.0,
            "event": 0.0,
        },
        device="cpu",
    )
    payload = torch.load(
        tmp_path / "deployable" / "multitask_pretrain.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert report["deployable_reconstruction_head"] is True
    assert payload["deployable_reconstruction_head"] is True
    assert payload["cfg"]["model"]["task_dim"] == 2


@pytest.mark.parametrize("task_output_scale_log2", [0, 1])
def test_multitask_qat_requires_and_exports_deployable_parent(
    tmp_path: Path, task_output_scale_log2: int
) -> None:
    processed = tmp_path / "processed"
    data = _fixture(processed)
    float_dir = tmp_path / "float"
    weights = {
        "reconstruction": 1.0,
        "forecast": 0.0,
        "aggregation": 0.0,
        "event": 0.0,
    }
    train_multitask_pretrain(
        data,
        _config(),
        processed=processed,
        out_dir=float_dir,
        epochs=1,
        max_steps=6,
        deployable_reconstruction_head=True,
        task_weights=weights,
        device="cpu",
    )

    qat_dir = tmp_path / "qat"
    qat_cfg = _config()
    qat_cfg["model"].setdefault("quantization", {})[
        "task_output_scale_log2"
    ] = task_output_scale_log2
    report = train_multitask_pretrain(
        data,
        qat_cfg,
        processed=processed,
        out_dir=qat_dir,
        epochs=1,
        max_steps=6,
        deployable_reconstruction_head=True,
        quantization_mode="qat_q7",
        initial_checkpoint=float_dir / "multitask_pretrain.pt",
        task_weights=weights,
        device="cpu",
    )
    checkpoint = qat_dir / "multitask_qat.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    header = tmp_path / "weights.h"
    export_model_header(_config(), checkpoint, header)

    assert report["stage"] == payload["stage"] == "multitask_qat"
    assert payload["checkpoint_schema"] == "autorole.multitask-qat.v1"
    assert payload["cfg"]["model"]["quantization"]["mode"] == "qat_q7"
    assert payload["cfg"]["model"]["quantization"]["sensor_input"]["fraction_bits"] == 7
    initialization = payload["task_output_scale_initialization"]
    assert (initialization is not None) == (task_output_scale_log2 == 1)
    if initialization is not None:
        assert initialization["task_head_divisor"] == 2.0
    text = header.read_text(encoding="utf-8")
    assert "AUTOROLE_EXPORT_QAT_Q7 1" in text
    assert (
        "AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3 1" in text
    ) == (task_output_scale_log2 == 1)
