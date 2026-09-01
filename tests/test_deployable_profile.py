from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import torch

from autorole.train.deployable_profile import (
    DeployableCandidate,
    load_resource_report,
    pareto_names,
    resource_rows,
    summarize_candidate,
)
from autorole.train.deployable_resources import validate_resource_join
from autorole.train.checkpoints import config_fingerprint, sha256_file
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.utils.config import load_config
from deployable_profile_fixtures import quality_run, resource_fixture


ROOT = Path(__file__).resolve().parents[1]
PROFILE = runpy.run_path(
    "scripts/export/profile_deployable_models.py", run_name="deployable_profile_test"
)


_resource_fixture = resource_fixture
_quality_run = quality_run


def test_resource_index_and_pareto_use_exact_shapes(tmp_path: Path) -> None:
    small = DeployableCandidate("small", 8, 8, 8)
    report, _, _ = _resource_fixture(tmp_path, small)
    indexed = resource_rows(report)
    assert len(indexed) == 1
    rows = [
        {
            "candidate": "small",
            "mean_qat_val_auprc": 0.8,
            "flash_bytes": 10,
            "static_ram_bytes": 10,
            "estimated_macs_per_decision": 10,
            "estimated_inference_scratch_bytes": 10,
        },
        {
            "candidate": "dominated",
            "mean_qat_val_auprc": 0.7,
            "flash_bytes": 11,
            "static_ram_bytes": 11,
            "estimated_macs_per_decision": 11,
            "estimated_inference_scratch_bytes": 11,
        },
        {
            "candidate": "quality",
            "mean_qat_val_auprc": 0.9,
            "flash_bytes": 20,
            "static_ram_bytes": 20,
            "estimated_macs_per_decision": 20,
            "estimated_inference_scratch_bytes": 20,
        },
    ]
    assert pareto_names(rows) == ["small", "quality"]


def test_resource_join_records_validated_report_path_and_hash(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, row, path = _resource_fixture(tmp_path, candidate)

    indexed, provenance = load_resource_report(path)
    summary = summarize_candidate(
        candidate,
        [_quality_run(candidate)],
        indexed[tuple(candidate.shape.values())],
        provenance,
    )

    assert summary["flash_bytes"] == 10
    assert summary["resource_artifact_identity_sha256"] == row[
        "artifact_identity_sha256"
    ]
    assert summary["resource_report"]["path"] == str(path.resolve())
    assert len(summary["resource_report"]["sha256"]) == 64
    assert summary["resource_claim_scope"] == "unbound_structural_only"
    assert summary["resource_artifacts"]["firmware_image"]["format"] == "intel_hex"
    assert summary["resource_artifacts"]["diagnostic_elf"]["reproducible"] is False


def test_provisional_energy_never_enters_measured_pareto(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, resource, resource_path = _resource_fixture(tmp_path, candidate)
    _, resource_provenance = load_resource_report(resource_path)
    artifact_sha = resource["artifact_identity_sha256"]
    firmware_sha = resource["artifact_files"]["firmware_image"]["sha256"]
    provisional = {
        "resource_artifact_identity_sha256": artifact_sha,
        "firmware_image_sha256": firmware_sha,
        "kernel": "scalar_q7",
        "paper_eligible": False,
        "board": {
            "target": "nrf52840dk/nrf52840",
            "node_id": 3,
            "hardware_uid": "001050299869",
        },
        "ppk2": {"serial": "TEST-PPK2", "calibrated": False},
        "measurement_contract": {
            "id": "diagnostic-v1",
            "marker_contract": "operator_batch_v1",
            "independent_power_cycles": 1,
            "voltage_mv": 3000,
        },
        "metrics": {
            "mean_decision_energy_uj": 5.0,
            "std_decision_energy_uj": 0.0,
            "p95_decision_energy_uj": 5.0,
            "mean_latency_us": 100.0,
        },
        "raw_sha256": ["1" * 64],
    }
    provenance = {
        "path": str(tmp_path / "provisional-energy.json"),
        "sha256": "e" * 64,
        "paper_eligible": False,
    }

    summary = summarize_candidate(
        candidate,
        [_quality_run(candidate)],
        resource,
        resource_provenance,
        provisional,
        provenance,
    )

    assert summary["mean_provisional_energy_diagnostic_uj"] == 5.0
    assert "mean_measured_decision_energy_uj" not in summary
    with pytest.raises(ValueError, match="every candidate"):
        pareto_names([summary], include_measured_energy=True)


def test_resource_loader_rejects_changed_firmware_image(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, row, path = _resource_fixture(tmp_path, candidate)
    Path(row["artifact_files"]["firmware_image"]["path"]).write_bytes(b"changed")

    with pytest.raises(ValueError, match="size changed|SHA-256 changed"):
        load_resource_report(path)


def test_resource_loader_rejects_tampered_build_source_snapshot(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    report, _, path = _resource_fixture(tmp_path, candidate)
    report["build_source_snapshot"]["files"][0]["size_bytes"] += 1
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="build source snapshot is inconsistent"):
        load_resource_report(path)


def test_resource_loader_rejects_tampered_flash_budget_contract(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    report, _, path = _resource_fixture(tmp_path, candidate)
    report["flash_layout_contract"]["release_budget_bytes"] -= 1
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Flash layout contract is inconsistent"):
        load_resource_report(path)


def test_legacy_resource_report_missing_identity_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported or missing capacity schema"):
        resource_rows(
            {
                "candidates": [
                    {
                        "shape": DeployableCandidate("small", 8, 8, 8).shape,
                        "build_passed": True,
                    }
                ]
            }
        )


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        (
            "model_io_contract",
            {"sensor_dim": 99, "sensor_mask_dim": 99},
            "model_io_contract mismatch",
        ),
        ("role_contract", {"roles": {"mode": "continuous"}}, "role.*disagree"),
        (
            "quantization_runtime_contract",
            {"rounding": "ties_to_even"},
            "quantization_runtime_contract mismatch",
        ),
        ("deployment_config_sha256", "0" * 64, "deployment_config_sha256 mismatch"),
    ],
)
def test_resource_join_rejects_incompatible_contract(
    tmp_path: Path, field: str, replacement: object, message: str
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, _, path = _resource_fixture(tmp_path, candidate)
    indexed, provenance = load_resource_report(path)
    run = _quality_run(candidate)
    contract = deepcopy(run["deployment_contract"])
    if isinstance(replacement, dict):
        contract[field] = {**contract[field], **replacement}
    else:
        contract[field] = replacement
    run["deployment_contract"] = contract

    with pytest.raises(ValueError, match=message):
        summarize_candidate(
            candidate,
            [run],
            indexed[tuple(candidate.shape.values())],
            provenance,
        )


def test_resource_join_rejects_missing_provenance(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, _, path = _resource_fixture(tmp_path, candidate)
    indexed, _ = load_resource_report(path)

    with pytest.raises(ValueError, match="report path and SHA provenance"):
        summarize_candidate(
            candidate,
            [_quality_run(candidate)],
            indexed[tuple(candidate.shape.values())],
        )


def test_evidence_resource_join_direct_api_requires_checkpoint_binding(
    tmp_path: Path,
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    quality = _quality_run(candidate, tmp_path / "quality")
    _, resource, path = _resource_fixture(
        tmp_path, candidate, tmp_path / "quality" / "qat.pt"
    )
    _, provenance = load_resource_report(path)
    contract = quality["deployment_contract"]
    with pytest.raises(ValueError, match="requires quality checkpoint evidence"):
        validate_resource_join(contract, resource, provenance)
    with pytest.raises(ValueError, match="absent from quality evidence"):
        validate_resource_join(
            contract,
            resource,
            provenance,
            quality_checkpoint_sha256s=["a" * 64],
        )
    assert validate_resource_join(
        contract,
        resource,
        provenance,
        quality_checkpoint_sha256s=[resource["weight_source"]["checkpoint_sha256"]],
    ) == resource["deployment_contract"]


def test_seed_specific_config_hashes_can_share_one_deployment_contract() -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    first = _quality_run(candidate)
    second = deepcopy(first)
    second["seed"] = 2
    second["deployment_contract"]["source_config_sha256"] = "f" * 64

    summary = summarize_candidate(candidate, [first, second])

    assert summary["run_count"] == 2
    assert summary["quality_source_config_sha256s"] == [
        first["deployment_contract"]["source_config_sha256"],
        "f" * 64,
    ]


def test_resource_join_rejects_unsupported_kernel(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, _, path = _resource_fixture(tmp_path, candidate)
    indexed, provenance = load_resource_report(path)
    run = _quality_run(candidate)
    run["deployment_contract"]["compatible_kernels"] = ["direct_smlad_q7"]

    with pytest.raises(ValueError, match="does not support the resource kernel"):
        summarize_candidate(
            candidate,
            [run],
            indexed[tuple(candidate.shape.values())],
            provenance,
        )


def test_profile_cli_dry_run_is_non_mutating(tmp_path: Path) -> None:
    out = tmp_path / "profile"
    command = [
        sys.executable,
        str(ROOT / "scripts/export/profile_deployable_models.py"),
        "--candidate",
        "tiny:h=4,se=4,me=4",
        "--seeds",
        "1",
        "--out",
        str(out),
        "--qat-checkpoint-selection",
        "best_val",
        "--upstream-checkpoint-selection",
        "best_val",
        "--set",
        "training.max_grad_norm=1.0",
        "--dry-run",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    assert payload["schema"] == "autorole.deployable-profile-report"
    assert payload["schema_version"] == 1
    assert len(payload["generator"]["script"]["sha256"]) == 64
    assert payload["candidates"][0]["name"] == "tiny"
    assert payload["qat_checkpoint_selection"] == "best_val"
    assert payload["upstream_checkpoint_selection"] == "best_val"
    assert payload["config_overrides"] == ["training.max_grad_norm=1.0"]
    assert payload["energy_reports"] == []
    assert payload["runtime_reports"] == []
    assert payload["allow_provisional_energy"] is False
    assert payload["allow_provisional_runtime"] is False
    assert payload["include_measured_energy"] is False
    assert payload["include_measured_latency"] is False
    assert not out.exists()


def test_profile_console_result_keeps_full_contract_in_report_only(tmp_path: Path) -> None:
    payload = {
        "schema": "autorole.deployable-profile-report",
        "qat_checkpoint_selection": "best_val",
        "summaries": [
            {
                "candidate": "tiny",
                "shape": {"hidden_dim": 4},
                "run_count": 1,
                "mean_qat_val_auprc": 0.9,
                "quality_deployment_contract": {"large": "payload"},
            }
        ],
        "pareto_candidates": ["tiny"],
    }
    result = PROFILE["_console_result"](tmp_path / "report.json", payload)
    assert result["summaries"][0]["mean_qat_val_auprc"] == 0.9
    assert "quality_deployment_contract" not in result["summaries"][0]


def test_resume_contract_checks_manifest_budget_and_checkpoint_hash(tmp_path: Path) -> None:
    candidate = DeployableCandidate("tiny", 4, 4, 4)
    cfg = candidate.apply(load_config("configs/default.yaml"))
    cfg["seed"] = 1
    stage_dir = tmp_path / "tiny" / "seed_1" / "teacher"
    stage_dir.mkdir(parents=True)
    checkpoint = stage_dir / "teacher.pt"
    payload = {
        "cfg": cfg,
        "stage": "teacher",
        "seed": 1,
        "task": "external_event_validation",
        "data_fingerprint": "d" * 64,
        "split_id": "s" * 64,
        "chain_id": "c" * 64,
        "config_fingerprint": config_fingerprint(cfg),
        "parent_checkpoint": None,
        "parent_sha256": None,
    }
    torch.save(payload, checkpoint)
    evaluation_path = stage_dir / "evaluation.json"
    evaluation_path.write_text(
        json.dumps(
            {
                split: {"evaluation_protocol": EVALUATION_PROTOCOL}
                for split in ("train", "val", "test")
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "evaluation_sha256": sha256_file(evaluation_path),
        "evaluation_checkpoint_sha256": sha256_file(checkpoint),
        "config_fingerprint": config_fingerprint(cfg),
        "data_fingerprint": "d" * 64,
        "split_id": "s" * 64,
        "chain_id": "c" * 64,
        "task": "external_event_validation",
        "stage": "teacher",
        "seed": 1,
        "epochs": 2,
        "max_steps_requested": 16,
        "device": "cpu",
        "parent_checkpoint": None,
        "parent_sha256": None,
    }
    manifest_path = stage_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    kwargs = {
        "stage": "teacher",
        "seed": 1,
        "shape": candidate.shape,
        "expected_cfg": cfg,
        "data_fingerprint": "d" * 64,
        "split_id": "s" * 64,
        "chain_id": "c" * 64,
        "task": "external_event_validation",
        "parent": None,
        "epochs": 2,
        "max_steps": 16,
        "device": "cpu",
        "checkpoint_selection": "final",
    }
    assert PROFILE["_checkpoint_matches"](checkpoint, **kwargs)
    provenance = PROFILE["_quality_run_provenance"](checkpoint, payload)
    assert provenance["checkpoint"]["sha256"] == manifest["checkpoint_sha256"]
    assert provenance["data_fingerprint"] == "d" * 64

    manifest["max_steps_requested"] = 32
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not PROFILE["_checkpoint_matches"](checkpoint, **kwargs)
