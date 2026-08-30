from __future__ import annotations

import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.experiment.manifest import write_run_manifest
from autorole.train.checkpoint_evaluation import (
    evaluation_protocol_current,
    reevaluate_stage_checkpoint,
)
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.train.official import (
    _route_neighbor_messages,
    stage_config_for_data,
    train_official_stage,
)
from autorole.train.routing import policy_topology_from_config
from autorole.train.sampling import training_indices


PIPELINE = runpy.run_path(
    "scripts/run_official_pipeline.py", run_name="official_pipeline_test"
)


def _config() -> dict:
    return {
        "seed": 11,
        "data": {"num_nodes": 3},
        "graph": {"max_neighbors": 2},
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
            "role_count": 5,
            "role_latent_dim": 5,
            "quantization": {"enabled": False, "mode": "float", "int_bits": 8},
        },
        "training": {
            "precision": "fp32",
            "batch_size": 3,
            "sequence_chunk": 3,
            "learning_rate": 0.002,
            "stage_learning_rates": {"qat": 0.0002},
            "loss_weights": {"distill": 0.5, "role_budget": 0.05},
        },
        "hardware": {"max_mailbox_neighbors": 2},
    }


def _processed_fixture(tmp_path: Path) -> Path:
    rng = np.random.default_rng(11)
    values = rng.normal(size=(12, 3, 2)).astype(np.float32)
    labels = (values[..., 0] + 0.25 * values[..., 1] > 0).astype(np.int64)
    data = SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(12),
        node_ids=["a", "b", "c"],
        channel_names=["x", "y"],
        edge_index=np.asarray([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]]),
        edge_weight=np.ones(6, dtype=np.float32),
        labels={"event": labels},
        metadata={"dataset": "synthetic_staged_fixture"},
        split=SplitInfo(
            train=np.asarray([0, 1, 2, 5, 6, 7], dtype=np.int64),
            val=np.asarray([3, 4], dtype=np.int64),
            test=np.asarray([8, 9, 10, 11], dtype=np.int64),
        ),
    )
    data.fit_normalization()
    processed = tmp_path / "processed"
    save_sensor_graph(data, processed)
    return processed


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_non_qat_stages_override_a_deployment_qat_entry_config() -> None:
    cfg = _config()
    cfg["model"]["quantization"] = {
        "enabled": True,
        "mode": "qat_q7",
        "int_bits": 8,
        "sensor_input": {"stale": True},
    }
    data = SimpleNamespace(node_ids=["node"], x=np.zeros((2, 1, 2)))

    for stage in ("teacher", "student", "autorole"):
        resolved = stage_config_for_data(
            cfg, data, "labelled_event_detection", stage
        )
        quantization = resolved["model"]["quantization"]
        assert quantization["enabled"] is False
        assert quantization["mode"] == "float"
        assert "sensor_input" not in quantization


def test_staged_checkpoint_dag_closes_through_qat(tmp_path: Path) -> None:
    processed = _processed_fixture(tmp_path)
    cfg = _config()
    outputs = {stage: tmp_path / stage for stage in ("teacher", "student", "autorole", "qat")}

    teacher_rows = train_official_stage(
        "teacher",
        cfg,
        str(processed),
        str(outputs["teacher"]),
        task="labelled_event_detection",
        method="teacher",
        seed=11,
        epochs=1,
        max_steps=5,
        device="cpu",
    )
    teacher_path = outputs["teacher"] / "teacher.pt"
    teacher_hash = _sha256(teacher_path)
    assert teacher_rows[0]["steps"] == 5

    student_rows = train_official_stage(
        "student",
        cfg,
        str(processed),
        str(outputs["student"]),
        task="labelled_event_detection",
        method="student",
        seed=11,
        epochs=1,
        max_steps=5,
        device="cpu",
        teacher_checkpoint=str(teacher_path),
    )
    assert _sha256(teacher_path) == teacher_hash
    assert student_rows[0]["distill_loss"] > 0

    student_path = outputs["student"] / "student.pt"
    train_official_stage(
        "autorole",
        cfg,
        str(processed),
        str(outputs["autorole"]),
        task="labelled_event_detection",
        method="autorole",
        seed=11,
        epochs=1,
        max_steps=5,
        device="cpu",
        init_checkpoint=str(student_path),
    )
    autorole_path = outputs["autorole"] / "autorole.pt"
    qat_rows = train_official_stage(
        "qat",
        cfg,
        str(processed),
        str(outputs["qat"]),
        task="labelled_event_detection",
        method="qat",
        seed=11,
        epochs=2,
        max_steps=5,
        device="cpu",
        init_checkpoint=str(autorole_path),
        checkpoint_selection="best_val",
    )

    payload = torch.load(outputs["qat"] / "qat.pt", map_location="cpu", weights_only=False)
    assert payload["stage"] == "qat"
    assert payload["parent_sha256"] == _sha256(autorole_path)
    assert payload["cfg"]["model"]["quantization"]["mode"] == "qat_q7"
    assert payload["checkpoint_selection"]["protocol"] == "best_val"
    assert payload["checkpoint_selection"]["selected_epoch"] in {0, 1}
    assert all("selection_val_auprc" in row for row in qat_rows)
    sensor_input = payload["cfg"]["model"]["quantization"]["sensor_input"]
    assert sensor_input["encoding"] == "affine_normalize_then_q0.7"
    assert sensor_input["normalization_contract"]["fit_split"] == "train_only"
    manifest = json.loads((outputs["qat"] / "run_manifest.json").read_text())
    assert manifest["train_steps"] == 5
    assert manifest["paper_eligible"] is False
    assert manifest["learning_rate"] == 0.0002
    assert manifest["checkpoint_selection"] == payload["checkpoint_selection"]
    evaluation_path = outputs["qat"] / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text())
    assert set(evaluation) == {"train", "val", "test"}
    assert "validation_selected_threshold" in evaluation["test"]
    assert evaluation["test"]["evaluation_protocol"] == EVALUATION_PROTOCOL
    assert manifest["evaluation_protocol"] == EVALUATION_PROTOCOL
    assert manifest["evaluation_sha256"] == _sha256(evaluation_path)
    assert evaluation_protocol_current(evaluation_path)

    checkpoint_hash = _sha256(outputs["qat"] / "qat.pt")
    evaluation_path.write_text("{}\n", encoding="utf-8")
    assert not evaluation_protocol_current(evaluation_path)
    result = reevaluate_stage_checkpoint(outputs["qat"] / "qat.pt", device="cpu")
    assert result["checkpoint_sha256"] == checkpoint_hash
    assert _sha256(outputs["qat"] / "qat.pt") == checkpoint_hash
    assert evaluation_protocol_current(evaluation_path)
    rewritten_manifest = json.loads(
        (outputs["qat"] / "run_manifest.json").read_text()
    )
    assert rewritten_manifest["evaluation_recomputed_from_checkpoint"] is True
    assert rewritten_manifest["evaluation_sha256"] == _sha256(evaluation_path)


def test_staged_training_applies_configured_gradient_clip(
    tmp_path: Path, monkeypatch
) -> None:
    processed = _processed_fixture(tmp_path)
    cfg = _config()
    cfg["training"]["max_grad_norm"] = 1.25
    observed: list[float] = []

    def record_clip(parameters, max_norm):
        list(parameters)
        observed.append(float(max_norm))
        return torch.tensor(0.0)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", record_clip)
    output = tmp_path / "teacher_clipped"
    train_official_stage(
        "teacher",
        cfg,
        str(processed),
        str(output),
        task="labelled_event_detection",
        method="teacher_clipped",
        seed=11,
        epochs=1,
        max_steps=5,
        device="cpu",
    )

    assert observed and set(observed) == {1.25}
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["max_grad_norm"] == 1.25


def test_staged_training_rejects_wrong_parent_stage(tmp_path: Path) -> None:
    processed = _processed_fixture(tmp_path)
    cfg = _config()
    teacher_dir = tmp_path / "teacher"
    train_official_stage(
        "teacher",
        cfg,
        str(processed),
        str(teacher_dir),
        task="labelled_event_detection",
        method="teacher",
        seed=11,
        epochs=1,
        max_steps=2,
        device="cpu",
    )
    with pytest.raises(ValueError, match="expected student checkpoint"):
        train_official_stage(
            "autorole",
            cfg,
            str(processed),
            str(tmp_path / "bad"),
            task="labelled_event_detection",
            method="autorole",
            seed=11,
            epochs=1,
            max_steps=2,
            device="cpu",
            init_checkpoint=str(teacher_dir / "teacher.pt"),
        )

    with pytest.raises(ValueError, match="chain fingerprint"):
        train_official_stage(
            "student",
            cfg,
            str(processed),
            str(tmp_path / "wrong_seed"),
            task="labelled_event_detection",
            method="student",
            seed=12,
            epochs=1,
            max_steps=2,
            device="cpu",
            teacher_checkpoint=str(teacher_dir / "teacher.pt"),
        )


def test_neighbor_routing_uses_sources_and_preserves_gradients() -> None:
    outgoing = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], requires_grad=True
    )
    data = SimpleNamespace(
        edge_index=np.asarray([[0, 2], [1, 1]], dtype=np.int64),
        edge_weight=np.asarray([0.25, 0.75], dtype=np.float32),
    )
    messages, metadata = _route_neighbor_messages(
        outgoing,
        data,
        slots=2,
        meta_dim=4,
        link_quality_mode="edge_weight",
        simulation_only=True,
    )
    assert torch.equal(messages[0, 1], outgoing.detach()[0, [0, 2]])
    assert torch.allclose(metadata[0, 1, :, 2], torch.tensor([0.25, 0.75]))
    messages.sum().backward()
    assert torch.equal(outgoing.grad[0, 1], torch.zeros(2))
    assert torch.equal(outgoing.grad[0, 0], torch.ones(2))
    assert torch.equal(outgoing.grad[0, 2], torch.ones(2))


def test_edge_weight_link_quality_requires_explicit_simulation_scope() -> None:
    outgoing = torch.zeros(1, 2, 1)
    data = SimpleNamespace(
        edge_index=np.asarray([[0], [1]], dtype=np.int64),
        edge_weight=np.asarray([0.25], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="simulation-only"):
        _route_neighbor_messages(
            outgoing, data, slots=1, meta_dim=4, link_quality_mode="edge_weight"
        )


def test_neighbor_routing_marks_inactive_sender_payload_invalid() -> None:
    outgoing = torch.tensor([[[1.0], [2.0]]])
    data = SimpleNamespace(
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        edge_weight=None,
    )
    active = torch.tensor([[False, True]])

    messages, metadata = _route_neighbor_messages(
        outgoing, data, slots=1, meta_dim=4, sender_active=active
    )

    assert messages[0, 1, 0, 0] == 0
    assert metadata[0, 1, 0, 0] == 0
    assert messages[0, 0, 0, 0] == 2
    assert metadata[0, 0, 0, 0] == 127 / 128


def test_max_steps_sampling_preserves_causal_chunks_and_both_classes() -> None:
    labels = np.zeros((100, 2), dtype=np.int64)
    labels[20:40] = 1
    labels[70:90] = 1
    data = SimpleNamespace(
        split=SplitInfo(
            train=np.arange(100, dtype=np.int64),
            val=np.asarray([], dtype=np.int64),
            test=np.asarray([], dtype=np.int64),
        ),
        metadata={
            "sequence_reset_indices": [0, 50],
            "groups_by_time": ["first"] * 50 + ["second"] * 50,
        },
    )

    selected = training_indices(data, 32, labels, sequence_chunk=8).numpy()

    assert len(selected) == 32
    assert labels[selected].any() and not labels[selected].all()
    assert int((np.diff(selected) == 1).sum()) >= 28


def test_seeded_policy_topology_is_separate_from_empty_dataset_graph() -> None:
    outgoing = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    data = SimpleNamespace(
        node_ids=["a", "b", "c"],
        edge_index=np.zeros((2, 0), dtype=np.int64),
        edge_weight=np.zeros((0,), dtype=np.float32),
    )
    cfg = {"seed": 1, "graph": {"policy_topology": "ring", "max_neighbors": 2}}
    topology = policy_topology_from_config(data, cfg)

    messages, metadata = _route_neighbor_messages(
        outgoing, data, slots=2, meta_dim=4, topology=topology
    )

    assert torch.equal(messages[0, 0], outgoing[0, [1, 2]])
    assert metadata[..., 0].sum() == 6 * 127 / 128
    torch.testing.assert_close(
        metadata[0, 0, :, 3], torch.tensor([63, 127], dtype=torch.float32) / 128
    )


def test_deployable_routing_uses_firmware_constant_link_quality() -> None:
    outgoing = torch.zeros(1, 2, 1)
    data = SimpleNamespace(
        edge_index=np.asarray([[0], [1]], dtype=np.int64),
        edge_weight=np.asarray([0.25], dtype=np.float32),
    )
    _, metadata = _route_neighbor_messages(outgoing, data, slots=6, meta_dim=4)

    torch.testing.assert_close(metadata[0, 1, 0, 2], torch.tensor(127 / 128))
    torch.testing.assert_close(
        metadata[0, 1, :, 3],
        torch.tensor([21, 42, 63, 84, 105, 127], dtype=torch.float32) / 128,
    )


def test_pipeline_builds_dependency_chain_and_scheduler_blocks_descendants(
    tmp_path: Path,
) -> None:
    matrix = PIPELINE["_load_yaml"]("configs/official_runs.yaml")
    args = SimpleNamespace(
        seeds=[7],
        profile="preliminary",
        tasks=["lwsndr_event_detection"],
        methods=None,
        task_from_config_name=False,
        epochs=1,
        device="cpu",
        max_steps=4,
        paper_eligible=False,
    )
    jobs = PIPELINE["build_jobs"](args, matrix, tmp_path / "logs")
    assert [job.name.split(".")[1] for job in jobs] == [
        "teacher",
        "student",
        "autorole",
        "qat",
    ]
    assert jobs[1].dependencies == (jobs[0].name,)
    assert "--teacher-checkpoint" in jobs[1].cmd
    assert jobs[3].dependencies == (jobs[2].name,)
    assert jobs[3].cmd[jobs[3].cmd.index("--checkpoint-selection") + 1] == "best_val"
    assert all(
        job.cmd[job.cmd.index("--checkpoint-selection") + 1] == "final"
        for job in jobs[:-1]
    )

    marker = tmp_path / "must_not_exist"
    job_type = PIPELINE["Job"]
    failing = job_type(
        "parent",
        [sys.executable, "-c", "raise SystemExit(3)"],
        tmp_path,
        tmp_path / "parent.log",
    )
    descendant = job_type(
        "child",
        [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"],
        tmp_path,
        tmp_path / "child.log",
        ("parent",),
    )
    with pytest.raises(SystemExit, match="blocked"):
        PIPELINE["run_jobs"]([failing, descendant], [], 2, True)
    assert not marker.exists()


def test_pipeline_accepts_explicit_per_stage_epoch_budgets(tmp_path: Path) -> None:
    matrix = PIPELINE["_load_yaml"]("configs/official_runs.yaml")
    args = SimpleNamespace(
        seeds=[7],
        profile="preliminary",
        tasks=["lwsndr_event_detection"],
        methods=None,
        task_from_config_name=False,
        epochs=2,
        stage_epochs=["teacher=1", "student=3", "autorole=4", "qat=8"],
        device="cpu",
        qat_checkpoint_selection="final",
        upstream_checkpoint_selection="best_val",
        max_steps=4,
        paper_eligible=False,
    )

    jobs = PIPELINE["build_jobs"](args, matrix, tmp_path / "logs")
    observed = {
        job.name.split(".")[1]: int(job.cmd[job.cmd.index("--epochs") + 1])
        for job in jobs
    }
    assert observed == {"teacher": 1, "student": 3, "autorole": 4, "qat": 8}
    qat_job = next(job for job in jobs if ".qat." in job.name)
    assert qat_job.cmd[qat_job.cmd.index("--checkpoint-selection") + 1] == "final"
    upstream_jobs = [job for job in jobs if ".qat." not in job.name]
    assert all(
        job.cmd[job.cmd.index("--checkpoint-selection") + 1] == "best_val"
        for job in upstream_jobs
    )

    budget = PIPELINE["_stage_epoch_budget"]
    with pytest.raises(ValueError, match="unique"):
        budget(["qat=4", "qat=8"], 2)
    with pytest.raises(ValueError, match="positive"):
        budget(["student=0"], 2)


def test_legacy_paper_eligibility_self_declaration_fails_closed(tmp_path: Path) -> None:
    matrix = PIPELINE["_load_yaml"]("configs/official_runs.yaml")
    args = SimpleNamespace(paper_eligible=True)
    with pytest.raises(ValueError, match="cannot self-declare"):
        PIPELINE["build_jobs"](args, matrix, tmp_path / "logs")

    processed = _processed_fixture(tmp_path)
    output = tmp_path / "must_not_publish"
    with pytest.raises(ValueError, match="cannot self-declare"):
        train_official_stage(
            "teacher",
            _config(),
            str(processed),
            str(output),
            task="labelled_event_detection",
            method="teacher",
            seed=11,
            epochs=1,
            max_steps=1,
            device="cpu",
            run_kind="official",
            paper_eligible=True,
        )
    assert not output.exists()

    manifest_output = tmp_path / "must_not_register"
    with pytest.raises(ValueError, match="cannot self-declare"):
        write_run_manifest(
            manifest_output,
            {"run_kind": "official", "paper_eligible": True},
        )
    assert not manifest_output.exists()


def test_pipeline_skips_only_absent_unrequested_manual_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = {
        "tasks": {"manual_task": {"dataset": "manual_data"}},
        "datasets": {
            "manual_data": {
                "processed": str(tmp_path / "processed"),
                "preprocess_config": "unused.yaml",
                "availability": "manual_optional",
                "raw_root": "manual_data",
                "required_glob": "*.csv",
            }
        },
    }
    function = PIPELINE["preprocess_datasets"]
    monkeypatch.setitem(function.__globals__, "resolve_data_root", lambda _path: tmp_path)
    assert function(matrix, str(tmp_path), False, allow_optional_skip=True) == set()
    with pytest.raises(FileNotFoundError, match="Download All"):
        function(matrix, str(tmp_path), False, allow_optional_skip=False)


def test_pipeline_passes_dataset_specific_preprocess_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "manual_data"
    raw.mkdir()
    (raw / "source.csv").write_text("value\n1\n", encoding="utf-8")
    matrix = {
        "tasks": {"fold_task": {"dataset": "fold_data"}},
        "datasets": {
            "fold_data": {
                "processed": str(tmp_path / "processed"),
                "preprocess_config": "configs/datasets/indoor_fire.yaml",
                "preprocess_args": ["--split-fold", "2"],
                "availability": "manual_optional",
                "raw_root": "manual_data",
                "required_glob": "*.csv",
            }
        },
    }
    function = PIPELINE["preprocess_datasets"]
    commands: list[list[str]] = []
    monkeypatch.setitem(function.__globals__, "resolve_data_root", lambda _path: tmp_path)
    monkeypatch.setattr(
        function.__globals__["subprocess"],
        "run",
        lambda cmd, **_kwargs: commands.append(cmd),
    )

    assert function(matrix, str(tmp_path), False, allow_optional_skip=False) == {"fold_data"}
    assert commands[0][-2:] == ["--split-fold", "2"]
