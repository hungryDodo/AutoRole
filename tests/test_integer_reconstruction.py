from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.export.int8_export import export_model_header
from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.graph.topology import Topology
from autorole.models.cell import AutoRoleCell
from autorole.train.integer_reconstruction import (
    _integer_slots,
    evaluate_integer_masked_reconstruction,
)
from autorole.train.checkpoints import sha256_file
from autorole.train import integer_reconstruction, reconstruction_evaluation
from autorole.train.reconstruction_quantization import (
    ptq_q7_reconstruction_payload,
)
from autorole.utils.config import load_config


def _fixture(*, continuous: bool = False) -> tuple[SensorGraphData, dict]:
    source = np.linspace(-0.75, 0.75, 24, dtype=np.float32)
    values = np.stack([source, np.roll(source, 1)], axis=1)[..., None]
    data = SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(len(values)),
        node_ids=["source", "neighbor"],
        channel_names=["signal"],
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        edge_weight=np.ones(2, dtype=np.float32),
        metadata={"sequence_reset_indices": [0, 16, 20]},
        split=SplitInfo(
            train=np.arange(0, 16),
            val=np.arange(16, 20),
            test=np.arange(20, 24),
        ),
    )
    data.fit_normalization(method="q7_robust_symmetric")
    cfg = load_config("configs/default.yaml")
    if continuous:
        cfg["roles"]["mode"] = "continuous"
    cfg["model"].update(
        sensor_dim=1,
        task_dim=1,
        hidden_dim=4,
        sensor_embed_dim=4,
        msg_embed_dim=4,
        message_dim=2,
    )
    cfg["graph"].update(policy_topology="line", max_neighbors=1)
    cfg["hardware"]["max_mailbox_neighbors"] = 1
    model = AutoRoleCell(cfg)
    parent = {
        "stage": "multitask_pretrain",
        "cfg": cfg,
        "model": model.state_dict(),
        "deployable_reconstruction_head": True,
        "data_fingerprint": "a" * 64,
    }
    return data, ptq_q7_reconstruction_payload(data, parent)


def test_integer_topology_uses_shared_dataset_and_fallback_paths() -> None:
    assert integer_reconstruction._topology is reconstruction_evaluation._topology
    data, checkpoint = _fixture()
    cfg = checkpoint["cfg"]
    data.metadata["graph_provenance"] = "fixture_edges"
    topology, provenance = integer_reconstruction._topology(data, cfg)
    assert topology is not None and provenance == "fixture_edges"
    for empty in (None, np.empty((2, 0), dtype=np.int64)):
        data.edge_index = empty
        topology, provenance = integer_reconstruction._topology(data, cfg)
        assert topology is not None and provenance == "config_policy_topology"


def test_integer_reconstruction_replays_q7_checkpoint_exactly(
    tmp_path: Path,
) -> None:
    data, checkpoint = _fixture()
    checkpoint_path = tmp_path / "ptq.pt"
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
    )

    assert report["split"] == "val"
    assert report["held_out_test_consulted"] is False
    assert report["qat_integer_exact"] is True
    assert report["full_messages"]["samples"] > 0
    assert report["quantization_contract"] == "legacy_q7_v1"
    assert report["task_output_scale_log2"] == 0
    assert report["task_output_storage_scale"] == 1.0 / 128.0
    assert report["full_messages"]["qat_integer_max_lsb"] == 0
    assert report["local_only"]["qat_integer_max_lsb"] == 0
    profile = report["full_messages"]["numeric_profile"]
    assert profile["layers"]["task_head"]["calls"] > 0
    assert profile["layers"]["task_head"]["output_elements"] > 0
    assert profile["parameters"]["autorole_task_head_weight"]["elements"] > 0


def test_integer_reconstruction_rejects_header_checkpoint_mismatch(
    tmp_path: Path,
) -> None:
    data, checkpoint = _fixture()
    checkpoint_path = tmp_path / "ptq.pt"
    torch.save(checkpoint, checkpoint_path)
    header = tmp_path / "weights_autorole.h"
    export_model_header(checkpoint["cfg"], checkpoint_path, header)

    with pytest.raises(ValueError, match="header provenance"):
        evaluate_integer_masked_reconstruction(
            data,
            checkpoint,
            str(header),
            checkpoint_sha256="b" * 64,
            processed_fingerprint=checkpoint["data_fingerprint"],
            max_steps=4,
        )


def test_integer_mailbox_compacts_dropped_topology_slots(tmp_path: Path) -> None:
    _, checkpoint = _fixture()
    checkpoint["cfg"]["hardware"]["max_mailbox_neighbors"] = 2
    checkpoint_path = tmp_path / "ptq.pt"
    torch.save(checkpoint, checkpoint_path)
    header = tmp_path / "weights_autorole.h"
    export_model_header(checkpoint["cfg"], checkpoint_path, header)
    reference = IntegerAutoRoleReference.from_header(header, max_neighbors=2)
    states = [reference.initial_state(), reference.initial_state()]
    states[0].outgoing[:] = np.asarray([11, 22], dtype=np.int8)
    topology = Topology(
        neighbors=np.asarray([[-1, -1], [-1, 0]], dtype=np.int32),
        distances=np.asarray([[np.inf, np.inf], [np.inf, 1.0]], dtype=np.float32),
    )

    slots = _integer_slots(reference, states, topology)

    assert slots[1][0].valid is True
    assert slots[1][1].valid is False
    np.testing.assert_array_equal(slots[1][0].payload, [11, 22])
