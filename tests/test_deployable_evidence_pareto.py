from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from autorole.train.deployable_profile import (
    DeployableCandidate,
    load_resource_report,
    pareto_names,
    summarize_candidate,
)
from autorole.train.deployable_quality import validate_quality_axis
from autorole.train.deployable_runtime import load_deployable_runtime_report
from autorole.utils.provenance import file_evidence
from deployable_profile_fixtures import (
    paper_energy_fixture,
    quality_run,
    resource_fixture,
)


def _make_distinct_checkpoint(run: dict, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["audit_marker"] = "distinct-checkpoint"
    torch.save(payload, checkpoint)
    checkpoint_evidence = file_evidence(
        checkpoint, purpose="qat_checkpoint", reproducible=False
    )
    manifest_path = checkpoint.with_name("run_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["checkpoint_sha256"] = checkpoint_evidence["sha256"]
    manifest["evaluation_checkpoint_sha256"] = checkpoint_evidence["sha256"]
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = run["training_provenance"]
    provenance["checkpoint"] = checkpoint_evidence
    provenance["run_manifest"] = file_evidence(
        manifest_path, purpose="training_lineage_manifest", reproducible=False
    )


def test_quality_resource_join_rejects_same_shape_different_checkpoint(
    tmp_path: Path,
) -> None:
    candidate = DeployableCandidate("same_shape", 8, 8, 8)
    quality_a = quality_run(candidate, tmp_path / "quality-a")
    quality_b = quality_run(candidate, tmp_path / "quality-b")
    checkpoint_b = tmp_path / "quality-b" / "qat.pt"
    _make_distinct_checkpoint(quality_b, checkpoint_b)
    _, resource_b, resource_path = resource_fixture(tmp_path, candidate, checkpoint_b)
    _, resource_provenance = load_resource_report(resource_path)

    with pytest.raises(ValueError, match="checkpoint SHA"):
        summarize_candidate(
            candidate, [quality_a], resource_b, resource_provenance
        )

    bound_summary = summarize_candidate(
        candidate, [quality_b], resource_b, resource_provenance
    )
    quality_a_summary = summarize_candidate(candidate, [quality_a])
    bound_summary["quality_axis_evidence"] = deepcopy(
        quality_a_summary["quality_axis_evidence"]
    )
    bound_summary["quality_source_config_sha256s"] = deepcopy(
        quality_a_summary["quality_source_config_sha256s"]
    )
    with pytest.raises(ValueError, match="checkpoint SHA"):
        pareto_names([bound_summary])


def test_quality_resource_join_accepts_matching_checkpoint(
    tmp_path: Path,
) -> None:
    candidate = DeployableCandidate("same_shape", 8, 8, 8)
    quality = quality_run(candidate, tmp_path / "quality")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, resource_provenance = load_resource_report(resource_path)
    summary = summarize_candidate(candidate, [quality], resource, resource_provenance)

    assert pareto_names([summary]) == ["same_shape"]


def test_resource_loader_rejects_a_artifact_b_weight_source_replacement(
    tmp_path: Path,
) -> None:
    candidate = DeployableCandidate("same_shape", 8, 8, 8)
    quality_a = quality_run(candidate, tmp_path / "quality-a")
    quality_b = quality_run(candidate, tmp_path / "quality-b")
    _make_distinct_checkpoint(quality_b, tmp_path / "quality-b" / "qat.pt")
    _, _, resource_a_path = resource_fixture(
        tmp_path / "resource-a",
        candidate,
        tmp_path / "quality-a" / "qat.pt",
    )
    _, resource_b, _ = resource_fixture(
        tmp_path / "resource-b",
        candidate,
        tmp_path / "quality-b" / "qat.pt",
    )
    resource_a, resource_a_provenance = load_resource_report(resource_a_path)
    summary_a = summarize_candidate(
        candidate,
        [quality_a],
        resource_a[tuple(candidate.shape.values())],
        resource_a_provenance,
    )
    report_a = json.loads(resource_a_path.read_text(encoding="utf-8"))
    report_a["candidates"][0]["weight_source"] = deepcopy(
        resource_b["weight_source"]
    )
    resource_a_path.write_text(
        json.dumps(report_a, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="canonical weight source identity"):
        load_resource_report(resource_a_path)
    with pytest.raises(ValueError, match="canonical weight source identity"):
        pareto_names([summary_a])


def test_runtime_join_keeps_sram_components_separate_and_adds_latency_axis(
    tmp_path: Path,
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    quality = quality_run(candidate, tmp_path / "quality")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, resource_provenance = load_resource_report(resource_path)
    estimates = resource["estimates"]
    deployment = resource["deployment_contract"]
    model_io = deployment["model_io_contract"]
    role_mode = model_io["role_mode"]
    role_action_contract = deployment["role_contract"]["action_decoder_contract"]
    quantization_contract = deployment["quantization_contract"]
    task_scale_log2 = deployment["quantization_runtime_contract"][
        "task_output_scale_log2"
    ]
    raw = tmp_path / "runtime.jsonl"
    raw.write_text(
        "\n".join(
            json.dumps({"line": line})
            for line in (
                f"AR1 BOOT node=3 quant={quantization_contract} "
                f"task_scale_log2={task_scale_log2} role_mode={role_mode} "
                f"role_action_contract={role_action_contract} mailbox_schema={model_io['mailbox_schema_version']} "
                f"mailbox_slot_order={model_io['mailbox_slot_order']} "
                f"mailbox_link_mode={model_io['mailbox_link_mode']} "
                f"message_dim={model_io['message_dim']} max_neighbors={model_io['max_mailbox_neighbors']} meta_dim={model_io['meta_dim']} cycle_hz=32768 "
                "profile_hz=64000000 "
                f"base_ms={resource['schedule']['base_period_ms']} "
                f"inference_stride={resource['schedule']['inference_stride']} "
                f"kernel={resource['deployment_contract']['kernel']} "
                f"kernel_scratch={estimates['cmsis_accumulator_scratch_bytes']} "
                f"activation_workspace={estimates['activation_workspace_bytes_estimate']} "
                "cmsis_message_batch=1",
                "AR1 STEP node=3 seq=1 neighbors=0 cycles=6400",
                "AR1 MEM node=3 stack_free=800,500,400,300,1900 "
                "stack_size=1024,1536,1024,1024,4096",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    runtime = {
        "resource_artifact_identity_sha256": resource["artifact_identity_sha256"],
        "firmware_image_sha256": resource["artifact_files"]["firmware_image"][
            "sha256"
        ],
        "deploy_graph_hash": estimates["deploy_graph_hash"],
        "kernel": resource["deployment_contract"]["kernel"],
        "cmsis_output_tile": resource["deployment_contract"]["cmsis_output_tile"],
        "cmsis_message_batch": resource["deployment_contract"]["cmsis_message_batch"],
        "board": {
            "target": "nrf52840dk/nrf52840",
            "node_id": 3,
            "hardware_uid": "001050299869",
        },
        "raw_trace": file_evidence(
            raw, purpose="board_runtime_jsonl", reproducible=False
        ),
        "workload": {
            "topology": "isolated_no_neighbor",
            "inference_stride": resource["schedule"]["inference_stride"],
            "communication_rounds": resource["schedule"]["communication_rounds"],
            "step_count": 1,
            "base_period_ms": resource["schedule"]["base_period_ms"],
            "neighbor_histogram": {"0": 1},
        },
        "boot_contract": {
            "role_mode": role_mode,
            "quantization_contract": quantization_contract,
            "task_output_scale_log2": task_scale_log2,
            "role_action_contract": role_action_contract,
            "mailbox_schema_version": model_io["mailbox_schema_version"],
            "mailbox_slot_order": model_io["mailbox_slot_order"],
            "mailbox_link_mode": model_io["mailbox_link_mode"],
            "message_dim": model_io["message_dim"],
            "max_mailbox_neighbors": model_io["max_mailbox_neighbors"],
            "meta_dim": model_io["meta_dim"],
            "cycle_hz": 32_768,
            "profile_hz": 64_000_000,
            "activation_workspace_bytes": estimates[
                "activation_workspace_bytes_estimate"
            ],
            "kernel_scratch_bytes": estimates["cmsis_accumulator_scratch_bytes"],
        },
        "metrics": {
            "latency_us_p50": 100.0,
            "latency_us_p95": 100.0,
            "latency_us_max": 100.0,
            "minimum_stack_free_by_thread_bytes": {
                "sensor": 800,
                "inference": 500,
                "radio": 400,
                "scheduler": 300,
                "main": 1900,
            },
            "stack_size_by_thread_bytes": {
                "sensor": 1024,
                "inference": 1536,
                "radio": 1024,
                "scheduler": 1024,
                "main": 4096,
            },
        },
    }
    runtime_path = tmp_path / "runtime-report.json"
    runtime_path.write_text(
        json.dumps(
            {
                "schema": "autorole.deployable-runtime-series",
                "schema_version": 1,
                "paper_eligible": True,
                "measurements": [runtime],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    runtimes, runtime_provenance = load_deployable_runtime_report(runtime_path)
    runtime = runtimes[resource["artifact_identity_sha256"]]
    summary = summarize_candidate(
        candidate,
        [quality],
        resource,
        resource_provenance,
        runtime_measurement=runtime,
        runtime_report=runtime_provenance,
    )

    assert summary["measured_latency_us_p95"] == 100.0
    assert summary["peak_sram_bytes"] is None
    assert summary["linked_static_sram_reserved_bytes"] == summary["static_ram_bytes"]
    assert summary["estimated_activation_arena_bytes"] == estimates[
        "activation_workspace_bytes_estimate"
    ]
    assert pareto_names([summary], include_measured_latency=True) == ["small"]

    scalar_tamper = deepcopy(summary)
    scalar_tamper["measured_latency_us_p95"] = 0.001
    with pytest.raises(ValueError, match="latency scalar disagrees"):
        pareto_names([scalar_tamper], include_measured_latency=True)

    changed = deepcopy(summary)
    changed["candidate"] = "different_workload"
    changed["measured_runtime"] = deepcopy(summary["measured_runtime"])
    changed["measured_runtime"]["workload"]["topology"] = "ring"
    with pytest.raises(ValueError, match="differs from its loaded report"):
        pareto_names([summary, changed], include_measured_latency=True)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("mean_qat_val_auprc", 0.999, "quality scalar disagrees"),
        (
            "shape",
            {
                "hidden_dim": 9,
                "sensor_embed_dim": 8,
                "msg_embed_dim": 8,
                "message_dim": 8,
                "state_depth": 2,
            },
            "shape disagrees",
        ),
    ],
)
def test_deployable_pareto_revalidates_quality_and_shape(
    tmp_path: Path, field: str, replacement: object, message: str
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    quality = quality_run(candidate, tmp_path / "quality")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(
        candidate,
        [quality],
        resource,
        provenance,
    )
    changed = deepcopy(summary)
    changed[field] = replacement
    with pytest.raises(ValueError, match=message):
        pareto_names([changed])


def test_deployable_pareto_rejects_changed_quality_evaluation(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    quality = quality_run(candidate, tmp_path / "quality")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(
        candidate,
        [quality],
        resource,
        provenance,
    )
    evaluation = summary["quality_axis_evidence"][0]["training_provenance"][
        "evaluation"
    ]
    Path(evaluation["path"]).write_text('{"val":{"auprc":0.999}}\n')
    with pytest.raises(ValueError, match="size changed|SHA-256 changed"):
        pareto_names([summary])


def test_deployable_pareto_rejects_changed_quality_contract(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    quality = quality_run(candidate, tmp_path / "quality")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(
        candidate,
        [quality],
        resource,
        provenance,
    )
    changed = deepcopy(summary)
    changed["quality_deployment_contract"] = deepcopy(
        summary["quality_deployment_contract"]
    )
    changed["quality_deployment_contract"]["model_io_contract"][
        "hidden_state_dim"
    ] = 9
    with pytest.raises(ValueError, match="model_io_contract mismatch"):
        pareto_names([changed])


def test_two_calibrated_candidates_enter_measured_energy_pareto(
    tmp_path: Path,
) -> None:
    conversion = tmp_path / "known-load.json"
    conversion.write_text('{"status":"passed"}\n', encoding="utf-8")
    conversion_evidence = file_evidence(
        conversion,
        purpose="ppk2_known_load_conversion_validation",
        reproducible=False,
    )
    summaries = []
    for name, hidden_dim, energy_uj in (("lower", 8, 4.0), ("higher", 9, 8.0)):
        candidate = DeployableCandidate(name, hidden_dim, 8, 8)
        root = tmp_path / name
        quality = quality_run(candidate, root / "quality")
        _, resource, resource_path = resource_fixture(
            root, candidate, root / "quality" / "qat.pt"
        )
        _, resource_provenance = load_resource_report(resource_path)
        measurement, energy_provenance = paper_energy_fixture(
            root / "energy.json", resource, conversion_evidence, energy_uj
        )
        summaries.append(
            summarize_candidate(
                candidate,
                [quality],
                resource,
                resource_provenance,
                measurement,
                energy_provenance,
            )
        )

    assert pareto_names(summaries, include_measured_energy=True) == ["lower"]


def test_deployable_pareto_rejects_cross_shape_quality_bundle(tmp_path: Path) -> None:
    summaries = []
    for name, hidden_dim in (("a", 8), ("b", 9)):
        root = tmp_path / name
        candidate = DeployableCandidate(name, hidden_dim, 8, 8)
        quality = quality_run(candidate, root / "quality")
        _, resource, resource_path = resource_fixture(
            root, candidate, root / "quality" / "qat.pt"
        )
        _, provenance = load_resource_report(resource_path)
        summaries.append(summarize_candidate(candidate, [quality], resource, provenance))
    relabeled = deepcopy(summaries[1])
    relabeled["quality_axis_evidence"] = deepcopy(
        summaries[0]["quality_axis_evidence"]
    )
    relabeled["quality_source_config_sha256s"] = deepcopy(
        summaries[0]["quality_source_config_sha256s"]
    )

    with pytest.raises(
        ValueError,
        match=(
            "incompatible deployment contracts|checkpoint shape disagrees|"
            "checkpoint SHA"
        ),
    ):
        pareto_names([relabeled])


def test_deployable_pareto_rejects_cross_split_quality_bundle(tmp_path: Path) -> None:
    summaries = []
    for name, split in (("a", "1" * 64), ("b", "2" * 64)):
        root = tmp_path / name
        candidate = DeployableCandidate(name, 8, 8, 8)
        quality = quality_run(candidate, root / "quality")
        checkpoint = root / "quality" / "qat.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload["split_id"] = split
        torch.save(payload, checkpoint)
        manifest_path = root / "quality" / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_evidence = file_evidence(
            checkpoint, purpose="qat_checkpoint", reproducible=False
        )
        manifest["split_id"] = split
        manifest["checkpoint_sha256"] = checkpoint_evidence["sha256"]
        manifest["evaluation_checkpoint_sha256"] = checkpoint_evidence["sha256"]
        manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        quality["training_provenance"]["split_id"] = split
        quality["training_provenance"]["checkpoint"] = checkpoint_evidence
        quality["training_provenance"]["run_manifest"] = file_evidence(
            manifest_path, purpose="training_lineage_manifest", reproducible=False
        )
        _, resource, resource_path = resource_fixture(root, candidate, checkpoint)
        _, provenance = load_resource_report(resource_path)
        summaries.append(summarize_candidate(candidate, [quality], resource, provenance))

    with pytest.raises(ValueError, match="identical validation comparison contracts"):
        pareto_names(summaries)


def test_deployable_pareto_rejects_duplicate_seed_evidence(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    first = quality_run(candidate, tmp_path / "quality-a")
    second = quality_run(candidate, tmp_path / "quality-b")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality-a" / "qat.pt"
    )
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(candidate, [first, second], resource, provenance)

    with pytest.raises(ValueError, match="duplicate seeds"):
        pareto_names([summary])


@pytest.mark.parametrize(
    "removed",
    [
        ("resource_report",),
        ("resource_report", "quality_axis_evidence"),
    ],
)
def test_evidence_row_cannot_downgrade_to_bare_pareto(
    tmp_path: Path, removed: tuple[str, ...]
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    quality = quality_run(candidate, tmp_path / "quality")
    _, resource, resource_path = resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(candidate, [quality], resource, provenance)
    for field in removed:
        summary.pop(field)

    with pytest.raises(ValueError, match="complete resource report provenance"):
        pareto_names([summary])


def _refresh_quality_files(summary: dict, *, protocol: str | None = None) -> None:
    evidence = summary["quality_axis_evidence"][0]["training_provenance"]
    evaluation_path = Path(evidence["evaluation"]["path"])
    manifest_path = Path(evidence["run_manifest"]["path"])
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if protocol is not None:
        evaluation["val"]["evaluation_protocol"] = protocol
        manifest["evaluation_protocol"] = protocol
    evaluation_path.write_text(json.dumps(evaluation) + "\n", encoding="utf-8")
    evidence["evaluation"] = file_evidence(
        evaluation_path, purpose="quality_evaluation", reproducible=False
    )
    manifest["evaluation_sha256"] = evidence["evaluation"]["sha256"]
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    evidence["run_manifest"] = file_evidence(
        manifest_path, purpose="training_lineage_manifest", reproducible=False
    )


def test_quality_consumer_rejects_self_consistent_old_protocol(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    summary = summarize_candidate(
        candidate, [quality_run(candidate, tmp_path / "quality")]
    )
    _refresh_quality_files(summary, protocol="legacy_evaluation_v1")

    with pytest.raises(ValueError, match="comparison contract is incomplete"):
        validate_quality_axis(summary, require_file_evidence=True)


def test_quality_consumer_rejects_non_qat_stage(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    summary = summarize_candidate(
        candidate, [quality_run(candidate, tmp_path / "quality")]
    )
    evidence = summary["quality_axis_evidence"][0]["training_provenance"]
    checkpoint_path = Path(evidence["checkpoint"]["path"])
    manifest_path = Path(evidence["run_manifest"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint["stage"] = "autorole"
    torch.save(checkpoint, checkpoint_path)
    evidence["checkpoint"] = file_evidence(
        checkpoint_path, purpose="qat_checkpoint", reproducible=False
    )
    manifest["stage"] = "autorole"
    manifest["checkpoint_sha256"] = evidence["checkpoint"]["sha256"]
    manifest["evaluation_checkpoint_sha256"] = evidence["checkpoint"]["sha256"]
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    evidence["stage"] = "autorole"
    evidence["run_manifest"] = file_evidence(
        manifest_path, purpose="training_lineage_manifest", reproducible=False
    )

    with pytest.raises(ValueError, match="must describe a QAT task"):
        validate_quality_axis(summary, require_file_evidence=True)


def test_quality_consumer_rejects_nonfinite_auprc(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    summary = summarize_candidate(
        candidate, [quality_run(candidate, tmp_path / "quality")]
    )
    evidence = summary["quality_axis_evidence"][0]["training_provenance"]
    evaluation_path = Path(evidence["evaluation"]["path"])
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["val"]["auprc"] = float("inf")
    evaluation_path.write_text(json.dumps(evaluation) + "\n", encoding="utf-8")
    summary["quality_axis_evidence"][0]["qat_val_auprc"] = float("inf")
    summary["mean_qat_val_auprc"] = float("inf")
    _refresh_quality_files(summary)

    with pytest.raises(ValueError, match="finite and within"):
        validate_quality_axis(summary, require_file_evidence=True)
