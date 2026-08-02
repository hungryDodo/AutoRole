from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from autorole.data.types import (
    NormalizationStats,
    SensorGraphData,
    SplitInfo,
    load_sensor_graph,
    save_sensor_graph,
)
from autorole.data.virtual_views import CausalVirtualViewConfig
from autorole.models.cell import AutoRoleCell
from autorole.sim.online_virtual_views import (
    OnlineCausalVirtualReplayFactory,
    sensor_graph_from_online_window,
)
from autorole.train.checkpoints import (
    processed_fingerprint,
    sha256_file,
    split_fingerprint,
)
from autorole.train.multitask_pretrain import (
    TemporalPretrainHeads,
    train_multitask_pretrain,
)
from autorole.train.official import stage_config_for_data, train_official_stage
from autorole.train.pretrain_parent import (
    PRETRAIN_CHECKPOINT_SCHEMA,
    SHARED_TRUNK_PREFIXES,
    build_pretrain_source_contract,
    initialize_student_from_pretrain_parent,
    pretrain_checkpoint_contract_fields,
    provenance_sha256,
)


ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return {
        "seed": 11,
        "data": {"num_nodes": 2},
        "graph": {"max_neighbors": 2, "policy_topology": "dataset"},
        "roles": {
            "mode": "legacy_discrete",
            "names": ["SLEEP", "SENTINEL", "SCOUT", "RELAY", "REPORTER"],
            "behavior": {
                name: {
                    "sample_period": 1,
                    "infer_period": 1,
                    "rx_window_ms": 8,
                    "tx_prob": 0.5,
                    "payload_bytes": 2,
                }
                for name in ["SLEEP", "SENTINEL", "SCOUT", "RELAY", "REPORTER"]
            },
        },
        "model": {
            "sensor_dim": 2,
            "hidden_dim": 4,
            "message_dim": 2,
            "task_dim": 2,
            "meta_dim": 4,
            "sensor_embed_dim": 4,
            "msg_embed_dim": 4,
            "state_depth": 2,
            "role_count": 5,
            "role_latent_dim": 5,
            "quantization": {"enabled": False, "mode": "float", "int_bits": 8},
        },
        "training": {
            "precision": "fp32",
            "batch_size": 3,
            "sequence_chunk": 3,
            "learning_rate": 0.002,
            "loss_weights": {"distill": 0.5, "role_budget": 0.05},
        },
        "hardware": {"max_mailbox_neighbors": 2},
        "evaluation": {"max_steps_per_split": 8},
    }


def _processed(root: Path) -> Path:
    rng = np.random.default_rng(11)
    values = rng.normal(size=(10, 2, 2)).astype(np.float32)
    labels = np.repeat((np.arange(10) % 2)[:, None], 2, axis=1).astype(np.int64)
    data = SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(10),
        node_ids=["physical-a", "physical-b"],
        channel_names=["x", "y"],
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        edge_weight=np.ones(2, dtype=np.float32),
        labels={"event": labels},
        metadata={"dataset": "pretrain_parent_fixture", "sequence_reset_indices": [0]},
        split=SplitInfo(
            train=np.arange(6, dtype=np.int64),
            val=np.asarray([6, 7], dtype=np.int64),
            test=np.asarray([8, 9], dtype=np.int64),
        ),
        normalization=NormalizationStats(
            mean=np.zeros(2, dtype=np.float32),
            std=np.ones(2, dtype=np.float32),
            channel_names=["x", "y"],
        ),
    )
    destination = root / "processed"
    save_sensor_graph(data, destination)
    return destination


@pytest.fixture(scope="module")
def eligible_parent(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("pretrain_parent")
    processed = _processed(root)
    source = load_sensor_graph(processed)
    virtual = CausalVirtualViewConfig(
        num_nodes=3,
        max_lag=2,
        noise_std=0.01,
        gain_min=0.9,
        gain_max=1.1,
        topology_kind="random_connected",
        max_neighbors=2,
        seed=31,
    )
    factory = OnlineCausalVirtualReplayFactory(
        source,
        virtual,
        split="train",
        episode_steps=4,
        selection_seed=7,
    )
    replay_cfg = _config()
    replay_cfg["data"]["num_nodes"] = 3
    replay_cfg["data"]["num_steps"] = 4
    batch = factory(replay_cfg, seed=19)
    training_view = sensor_graph_from_online_window(factory, batch)
    contract = build_pretrain_source_contract(
        source,
        processed,
        split="train",
        source_indices=batch.source_indices,
        view_kind="online_causal_virtual_views",
        view_provenance=batch.replay_info,
        training_view=training_view,
        training_view_indices=training_view.split.train,
    )
    output = root / "pretrain"
    report = train_multitask_pretrain(
        training_view,
        _config(),
        processed=processed,
        out_dir=output,
        seed=11,
        epochs=1,
        max_steps=4,
        sequence_chunk=2,
        source_contract=contract,
        device="cpu",
    )
    return {
        "root": root,
        "processed": processed,
        "checkpoint": Path(report["checkpoint"]),
        "source_indices": batch.source_indices,
    }


def _student_cfg(processed: Path) -> tuple[SensorGraphData, dict]:
    data = load_sensor_graph(processed)
    cfg = stage_config_for_data(
        _config(), data, "labelled_event_detection", "student"
    )
    cfg["seed"] = 11
    return data, cfg


def _initialize(checkpoint: Path, processed: Path, expected_sha: str | None = None):
    data, cfg = _student_cfg(processed)
    model = AutoRoleCell(cfg)
    report = initialize_student_from_pretrain_parent(
        model,
        cfg,
        checkpoint,
        expected_sha256=expected_sha or sha256_file(checkpoint),
        data_fingerprint=processed_fingerprint(processed),
        split_id=split_fingerprint(data.split.train),
        train_indices=data.split.train,
        seed=11,
        device="cpu",
    )
    return model, report


def test_online_checkpoint_transfers_only_shared_trunk(eligible_parent: dict) -> None:
    checkpoint = eligible_parent["checkpoint"]
    processed = eligible_parent["processed"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["checkpoint_schema"] == PRETRAIN_CHECKPOINT_SCHEMA
    assert payload["source_contract"]["view_kind"] == "online_causal_virtual_views"
    assert payload["source_contract"]["training_view"]["data_sha256"]
    assert payload["source_indices"] == eligible_parent["source_indices"].tolist()

    data, cfg = _student_cfg(processed)
    del data
    torch.manual_seed(97)
    model = AutoRoleCell(cfg)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    report = initialize_student_from_pretrain_parent(
        model,
        cfg,
        checkpoint,
        expected_sha256=sha256_file(checkpoint),
        data_fingerprint=processed_fingerprint(processed),
        split_id=payload["split_id"],
        train_indices=np.arange(6),
        seed=11,
        device="cpu",
    )

    after = model.state_dict()
    transferred = set(report["transferred_tensors"])
    assert transferred
    for name in after:
        if name in transferred:
            torch.testing.assert_close(after[name], payload["model"][name])
        else:
            torch.testing.assert_close(after[name], before[name])
    assert report["transferred_prefixes"] == list(SHARED_TRUNK_PREFIXES)
    assert "auxiliary_heads" in report["excluded_payload_keys"]
    assert all(not name.startswith("task_head.") for name in transferred)


def test_correct_parent_starts_official_student_and_records_both_edges(
    eligible_parent: dict,
) -> None:
    processed = eligible_parent["processed"]
    teacher_dir = eligible_parent["root"] / "teacher"
    train_official_stage(
        "teacher",
        _config(),
        str(processed),
        str(teacher_dir),
        task="labelled_event_detection",
        method="teacher",
        seed=11,
        epochs=1,
        max_steps=6,
        device="cpu",
    )
    teacher = teacher_dir / "teacher.pt"
    student_dir = eligible_parent["root"] / "student_with_pretrain"
    rows = train_official_stage(
        "student",
        _config(),
        str(processed),
        str(student_dir),
        task="labelled_event_detection",
        method="student",
        seed=11,
        epochs=1,
        max_steps=6,
        device="cpu",
        teacher_checkpoint=str(teacher),
        pretrain_checkpoint=str(eligible_parent["checkpoint"]),
        pretrain_checkpoint_sha256=sha256_file(eligible_parent["checkpoint"]),
    )

    assert rows[0]["distill_loss"] > 0
    student = torch.load(student_dir / "student.pt", map_location="cpu", weights_only=False)
    assert student["parent_sha256"] == sha256_file(teacher)
    initialization = student["initialization_parent"]
    assert initialization["checkpoint_sha256"] == sha256_file(
        eligible_parent["checkpoint"]
    )
    assert initialization["target_stage"] == "student"
    manifest = json.loads((student_dir / "run_manifest.json").read_text())
    assert manifest["initialization_parent"] == initialization


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.update(stage="teacher"), "multitask_pretrain"),
        (lambda payload: payload.update(data_fingerprint="0" * 64), "data fingerprint"),
        (lambda payload: payload.update(split_id="0" * 64), "split fingerprint"),
        (lambda payload: payload.update(pretraining_task="masked_only"), "task boundary"),
        (
            lambda payload: payload["task_provenance"].update(split="val"),
            "task provenance",
        ),
    ],
)
def test_parent_rejects_wrong_stage_data_split_or_task(
    eligible_parent: dict, mutation, message: str, tmp_path: Path
) -> None:
    payload = torch.load(
        eligible_parent["checkpoint"], map_location="cpu", weights_only=False
    )
    mutation(payload)
    altered = tmp_path / "altered.pt"
    torch.save(payload, altered)
    with pytest.raises(ValueError, match=message):
        _initialize(altered, eligible_parent["processed"])


def test_parent_rejects_wrong_hash_and_shared_shape(
    eligible_parent: dict, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        _initialize(
            eligible_parent["checkpoint"],
            eligible_parent["processed"],
            expected_sha="0" * 64,
        )

    original = torch.load(
        eligible_parent["checkpoint"], map_location="cpu", weights_only=False
    )
    bad_cfg = deepcopy(original["cfg"])
    bad_cfg["model"]["hidden_dim"] = 5
    bad_model = AutoRoleCell(bad_cfg)
    bad_heads = TemporalPretrainHeads(5, int(bad_cfg["model"]["sensor_dim"]))
    original["cfg"] = bad_cfg
    original["model"] = bad_model.state_dict()
    original["auxiliary_heads"] = bad_heads.state_dict()
    original.update(
        pretrain_checkpoint_contract_fields(
            model_state=original["model"],
            cfg=bad_cfg,
            source_contract=original["source_contract"],
            task_provenance=original["task_provenance"],
        )
    )
    altered = tmp_path / "wrong_shape.pt"
    torch.save(original, altered)
    with pytest.raises(ValueError, match="architecture is incompatible"):
        _initialize(altered, eligible_parent["processed"])


def test_parent_rejects_task_provenance_seed_different_from_stage_seed(
    eligible_parent: dict, tmp_path: Path
) -> None:
    payload = torch.load(
        eligible_parent["checkpoint"], map_location="cpu", weights_only=False
    )
    payload["task_provenance"]["seed"] = 999
    payload["task_provenance_sha256"] = provenance_sha256(
        payload["task_provenance"]
    )
    altered = tmp_path / "wrong_task_seed.pt"
    torch.save(payload, altered)

    with pytest.raises(ValueError, match="task provenance seed"):
        _initialize(altered, eligible_parent["processed"])


def test_parent_binds_exact_training_topology_schedule(
    eligible_parent: dict, tmp_path: Path
) -> None:
    payload = torch.load(
        eligible_parent["checkpoint"], map_location="cpu", weights_only=False
    )
    schedule = {
        "schema": "autorole.pretrain-topology-schedule.v1",
        "split": "train",
        "unit": "whole_epoch_single_graph",
        "spec": {
            "mode": "seeded_virtual",
            "topology_seed": 23,
            "held_out_families": ["line"],
        },
        "epochs": [
            {
                "split": "train",
                "family": "ring",
                "graph_hash": "1" * 64,
            }
        ],
    }
    payload["training_topology_schedule"] = schedule
    payload["training_topology_schedule_sha256"] = provenance_sha256(schedule)
    payload["task_provenance"]["topology"] = (
        "training_topology_schedule:seeded_virtual:seed=23"
    )
    payload["task_provenance_sha256"] = provenance_sha256(
        payload["task_provenance"]
    )
    valid = tmp_path / "valid_schedule.pt"
    torch.save(payload, valid)
    _initialize(valid, eligible_parent["processed"])

    payload["training_topology_schedule"]["epochs"][0]["graph_hash"] = "2" * 64
    invalid = tmp_path / "invalid_schedule.pt"
    torch.save(payload, invalid)
    with pytest.raises(ValueError, match="topology schedule"):
        _initialize(invalid, eligible_parent["processed"])


def test_pretrain_parent_is_student_only_and_cli_dry_run_writes_nothing(
    eligible_parent: dict, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="only for the student stage"):
        train_official_stage(
            "teacher",
            _config(),
            "unused",
            "unused",
            task="labelled_event_detection",
            method="teacher",
            seed=11,
            epochs=1,
            max_steps=2,
            device="cpu",
            pretrain_checkpoint=str(eligible_parent["checkpoint"]),
            pretrain_checkpoint_sha256=sha256_file(eligible_parent["checkpoint"]),
        )

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    before = set(tmp_path.iterdir())
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/validate_pretrain_parent.py"),
            "--processed",
            str(eligible_parent["processed"]),
            "--config",
            str(config),
            "--checkpoint",
            str(eligible_parent["checkpoint"]),
            "--checkpoint-sha256",
            sha256_file(eligible_parent["checkpoint"]),
            "--task",
            "labelled_event_detection",
            "--seed",
            "11",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["dry_run"] is True
    assert payload["initialization_parent"]["target_stage"] == "student"
    assert set(tmp_path.iterdir()) == before


def test_official_pipeline_dry_run_adds_optional_student_parent(
    eligible_parent: dict,
) -> None:
    checkpoint = eligible_parent["checkpoint"]
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_official_pipeline.py"),
            "--skip-preprocess",
            "--dry-run",
            "--tasks",
            "lwsndr_event_detection",
            "--methods",
            "student",
            "--seeds",
            "11",
            "--device",
            "cpu",
            "--pretrain-checkpoint",
            str(checkpoint),
            "--pretrain-checkpoint-sha256",
            sha256_file(checkpoint),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--pretrain-checkpoint" in completed.stdout
    assert str(checkpoint) in completed.stdout
    assert sha256_file(checkpoint) in completed.stdout


def test_pretraining_rejects_in_memory_view_that_differs_from_claimed_source(
    tmp_path: Path,
) -> None:
    processed = _processed(tmp_path)
    source = load_sensor_graph(processed)
    contract = build_pretrain_source_contract(
        source,
        processed,
        split="train",
        source_indices=np.arange(4, dtype=np.int64),
        view_kind="dataset_native",
    )
    altered = load_sensor_graph(processed)
    altered.x[:4] = 123.0

    with pytest.raises(ValueError, match="training view data fingerprint"):
        train_multitask_pretrain(
            altered,
            _config(),
            processed=processed,
            out_dir=tmp_path / "rejected",
            seed=11,
            epochs=1,
            max_steps=4,
            source_contract=contract,
            device="cpu",
        )


def test_pipeline_rejects_one_parent_for_multiple_seeds(eligible_parent: dict) -> None:
    checkpoint = eligible_parent["checkpoint"]
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_official_pipeline.py"),
            "--skip-preprocess",
            "--dry-run",
            "--tasks",
            "lwsndr_event_detection",
            "--methods",
            "student",
            "--seeds",
            "11",
            "12",
            "--device",
            "cpu",
            "--pretrain-checkpoint",
            str(checkpoint),
            "--pretrain-checkpoint-sha256",
            sha256_file(checkpoint),
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "exactly one task and one seed" in completed.stderr
