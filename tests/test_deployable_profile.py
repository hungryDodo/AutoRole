from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from autorole.train.deployable_profile import (
    DeployableCandidate,
    load_resource_report,
    pareto_names,
    parse_candidate,
    quality_deployment_contract,
    resource_rows,
    summarize_candidate,
)
from autorole.train.checkpoints import config_fingerprint, sha256_file
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.utils.config import load_config
from autorole.utils.provenance import file_evidence


ROOT = Path(__file__).resolve().parents[1]
CAPACITY = runpy.run_path(
    "scripts/hardware/search_capacity.py", run_name="deployable_capacity_test"
)
PROFILE = runpy.run_path(
    "scripts/profile_deployable_models.py", run_name="deployable_profile_test"
)


def _resource_fixture(tmp_path: Path, candidate: DeployableCandidate):
    shape = CAPACITY["ModelShape"](**candidate.shape)
    report = CAPACITY["run_search"](
        SimpleNamespace(
            config=Path("configs/default.yaml"),
            widths=(),
            shape=(shape,),
            multiaxis_trials=0,
            work_dir=tmp_path / "capacity-work",
            output=tmp_path / "capacity.json",
            timeout=1.0,
            stop_on_failure=True,
            dry_run=True,
            cmsis_nn=False,
            cmsis_output_tile=64,
            cmsis_message_batch=1,
            direct_dsp=False,
            inference_strides=(1,),
            communication_rounds=(1,),
            base_period_ms=20,
        )
    )
    row = report["candidates"][0]
    row["build_passed"] = True
    row["resources"] = {
        "flash": {"used_bytes": 10},
        "ram": {"static_used_bytes": 5},
    }
    row["release_budget_fit"] = True
    header = Path(row["generated_dir"]) / "weights_autorole.h"
    elf = Path(row["build_dir"]) / "zephyr" / "zephyr.elf"
    image = Path(row["build_dir"]) / "zephyr" / "zephyr.hex"
    for artifact, content in ((header, b"h"), (elf, b"e"), (image, b"i")):
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(content)
    row["artifact_files"] = {
        "schema": report["artifact_file_schema"],
        "weights_header": file_evidence(
            header, purpose="quantized_weights_c_header", reproducible=True
        ),
        "diagnostic_elf": file_evidence(
            elf,
            purpose="section_symbol_and_stack_diagnostics",
            reproducible=False,
        ),
        "firmware_image": {
            **file_evidence(
                image, purpose="flashable_firmware_identity", reproducible=True
            ),
            "format": "intel_hex",
        },
    }
    path = tmp_path / "capacity.json"
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    return report, row, path


def _quality_run(candidate: DeployableCandidate) -> dict[str, object]:
    cfg = candidate.apply(load_config("configs/default.yaml"))
    return {
        "seed": 1,
        "autorole_val_auprc": 0.8,
        "qat_val_auprc": 0.75,
        "qat_val_calibrated_f1": 0.7,
        "qat_test_auprc": 0.1,
        "qat_test_calibrated_f1": 0.2,
        "deployment_contract": quality_deployment_contract(cfg),
    }


def test_candidate_parse_and_summary_keep_test_out_of_selection() -> None:
    candidate = parse_candidate("deep:h=12,se=8,me=4,m=3,d=4")
    assert candidate.shape["state_depth"] == 4
    runs = [
        {
            "seed": 1,
            "autorole_val_auprc": 0.8,
            "qat_val_auprc": 0.75,
            "qat_val_calibrated_f1": 0.7,
            "qat_test_auprc": 0.1,
            "qat_test_calibrated_f1": 0.2,
        },
        {
            "seed": 2,
            "autorole_val_auprc": 0.9,
            "qat_val_auprc": 0.85,
            "qat_val_calibrated_f1": 0.8,
            "qat_test_auprc": 0.99,
            "qat_test_calibrated_f1": 0.95,
        },
    ]
    summary = summarize_candidate(candidate, runs)
    assert summary["mean_qat_val_auprc"] == 0.8
    assert summary["mean_qat_val_auprc_delta"] == pytest.approx(-0.05)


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
    assert summary["resource_artifacts"]["firmware_image"]["format"] == "intel_hex"
    assert summary["resource_artifacts"]["diagnostic_elf"]["reproducible"] is False


def test_measured_energy_is_an_explicit_pareto_axis() -> None:
    base = {
        "mean_qat_val_auprc": 0.8,
        "flash_bytes": 10,
        "static_ram_bytes": 10,
        "estimated_macs_per_decision": 10,
        "estimated_inference_scratch_bytes": 10,
    }
    rows = [
        {"candidate": "lower_energy", **base, "mean_measured_decision_energy_uj": 4.0},
        {
            "candidate": "higher_energy",
            **base,
            "mean_qat_val_auprc": 0.81,
            "mean_measured_decision_energy_uj": 8.0,
        },
    ]

    assert pareto_names(rows) == ["higher_energy"]
    assert pareto_names(rows, include_measured_energy=True) == [
        "lower_energy",
        "higher_energy",
    ]
    with pytest.raises(ValueError, match="every candidate"):
        pareto_names(
            [dict(rows[0]), {key: value for key, value in rows[1].items() if key != "mean_measured_decision_energy_uj"}],
            include_measured_energy=True,
        )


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
        str(ROOT / "scripts/profile_deployable_models.py"),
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
    assert payload["allow_provisional_energy"] is False
    assert payload["include_measured_energy"] is False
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
