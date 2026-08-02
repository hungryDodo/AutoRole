from __future__ import annotations

import numpy as np
import pytest
import torch

from autorole.data.types import NormalizationStats, SensorGraphData
from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_quantization import ptq_q7_reconstruction_payload
from autorole.utils.config import load_config


def _fixture() -> tuple[SensorGraphData, dict]:
    cfg = load_config("configs/default.yaml")
    cfg["model"].update(sensor_dim=1, task_dim=1)
    model = AutoRoleCell(cfg)
    data = SensorGraphData(
        x=np.zeros((4, 2, 1), dtype=np.float32),
        mask=np.ones((4, 2, 1), dtype=np.float32),
        timestamps=np.arange(4),
        node_ids=["a", "b"],
        channel_names=["signal"],
        normalization=NormalizationStats(
            mean=np.asarray([3.0], dtype=np.float32),
            std=np.asarray([2.0], dtype=np.float32),
            channel_names=["signal"],
            contract={"method": "standard_zscore", "fit_split": "train_only"},
        ),
    )
    checkpoint = {
        "stage": "multitask_pretrain",
        "cfg": cfg,
        "model": model.state_dict(),
        "deployable_reconstruction_head": True,
    }
    return data, checkpoint


def test_ptq_payload_is_q7_and_does_not_mutate_float_parent() -> None:
    data, parent = _fixture()

    transformed = ptq_q7_reconstruction_payload(data, parent)

    assert parent["cfg"]["model"]["quantization"]["mode"] == "float"
    assert transformed["stage"] == "multitask_ptq"
    assert transformed["cfg"]["model"]["quantization"]["mode"] == "qat_q7"
    assert transformed["quantization_transform"]["weights_updated"] is False
    assert transformed["model"]["task_head.weight"] is not parent["model"]["task_head.weight"]
    torch.testing.assert_close(
        transformed["model"]["task_head.weight"], parent["model"]["task_head.weight"]
    )


def test_ptq_payload_rejects_non_deployable_parent() -> None:
    data, parent = _fixture()
    parent["deployable_reconstruction_head"] = False

    with pytest.raises(ValueError, match="deployable"):
        ptq_q7_reconstruction_payload(data, parent)


def test_ptq_payload_accepts_float_reconstruction_finetune() -> None:
    data, parent = _fixture()
    parent["stage"] = "neighbor_recovery_finetune"

    transformed = ptq_q7_reconstruction_payload(data, parent)

    assert transformed["quantization_transform"]["source_stage"] == (
        "neighbor_recovery_finetune"
    )
