from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.train.multitask_pretrain import train_multitask_pretrain
from autorole.train.reconstruction_evaluation import evaluate_masked_reconstruction
from autorole.utils.config import load_config


def _fixture(path: Path) -> tuple[SensorGraphData, dict]:
    rng = np.random.default_rng(23)
    source = rng.normal(size=36).astype(np.float32)
    x = np.stack([source, np.roll(source, 1)], axis=1)[..., None]
    data = SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(36),
        node_ids=["source", "neighbor"],
        channel_names=["signal"],
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        edge_weight=np.ones(2, dtype=np.float32),
        metadata={"sequence_reset_indices": [0, 24, 30]},
        split=SplitInfo(
            train=np.arange(0, 24),
            val=np.arange(24, 30),
            test=np.arange(30, 36),
        ),
    )
    data.fit_normalization()
    save_sensor_graph(data, path)
    cfg = load_config("configs/default.yaml")
    cfg["model"].update(
        hidden_dim=4,
        sensor_embed_dim=4,
        msg_embed_dim=4,
        message_dim=2,
    )
    cfg["graph"].update(policy_topology="line", max_neighbors=1)
    cfg["hardware"]["max_mailbox_neighbors"] = 1
    return data, cfg


def test_reconstruction_evaluation_pairs_message_paths_on_validation(
    tmp_path: Path,
) -> None:
    processed = tmp_path / "processed"
    data, cfg = _fixture(processed)
    output = tmp_path / "train"
    train_multitask_pretrain(
        data,
        cfg,
        processed=processed,
        out_dir=output,
        epochs=1,
        max_steps=24,
        sequence_chunk=6,
        mask_ratio=0.5,
        mask_mode="node_block",
        mask_channels=(0,),
        task_weights={
            "reconstruction": 1.0,
            "forecast": 0.0,
            "aggregation": 0.0,
            "event": 0.0,
        },
        device="cpu",
    )
    checkpoint = torch.load(
        output / "multitask_pretrain.pt", map_location="cpu", weights_only=False
    )

    report = evaluate_masked_reconstruction(
        data,
        checkpoint,
        max_steps=6,
        mask_ratio=0.5,
        block_length=2,
        mask_channels=(0,),
        device="cpu",
    )

    assert report["split"] == "val"
    assert report["held_out_test_consulted"] is False
    assert report["full_messages"]["samples"] == report["local_only"]["samples"]
    assert report["full_messages"]["samples"] > 0
    assert np.isfinite(report["message_vs_local_rmse_reduction"])
    assert report["task_output_scale_log2"] == 0
    assert report["task_output_storage_scale"] == 1.0 / 128.0
    profile = report["full_messages"]["numeric_range_profile"]
    assert profile["q7_representable_range"] == [-1.0, 127.0 / 128.0]
    assert profile["tensors"]["hidden"]["elements"] > 0
