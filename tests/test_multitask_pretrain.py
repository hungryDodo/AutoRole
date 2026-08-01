from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autorole.data.types import NormalizationStats, SensorGraphData, SplitInfo, save_sensor_graph
from autorole.train.multitask_pretrain import train_multitask_pretrain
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
