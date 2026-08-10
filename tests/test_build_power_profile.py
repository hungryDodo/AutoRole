from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.power_profile_build import (
    load_resource_model_evidence,
    power_profile_manifest,
    publish_power_profile_artifact,
)
from autorole.hardware.power_profile_contract import load_power_profile_build_manifest


ROOT = Path(__file__).resolve().parents[1]


def _resource_report(tmp_path: Path) -> tuple[Path, str, Path]:
    generated = tmp_path / "generated"
    generated.mkdir()
    weights = generated / "weights_autorole.h"
    weights.write_text("#define AUTOROLE_SENSOR_DIM 2\n", encoding="utf-8")
    checkpoint = tmp_path / "qat.pt"
    checkpoint.write_bytes(b"checkpoint")
    weights_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    identity = "a" * 64
    report = tmp_path / "resource.json"
    report.write_text(
        json.dumps(
            {
                "schema": "autorole.capacity-search",
                "schema_version": 2,
                "candidates": [
                    {
                        "artifact_identity_sha256": identity,
                        "generated_dir": str(generated),
                        "artifact_files": {
                            "weights_header": {
                                "path": str(weights),
                                "sha256": weights_sha,
                            }
                        },
                        "weight_source": {
                            "kind": "qat_checkpoint",
                            "checkpoint_sha256": checkpoint_sha,
                            "checkpoint": {
                                "path": str(checkpoint),
                                "sha256": checkpoint_sha,
                            },
                        },
                        "deployment_contract": {
                            "kernel": "cmsis_s8_s32_tile",
                            "cmsis_output_tile": 16,
                            "cmsis_message_batch": 2,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return report, identity, weights


def test_power_profile_manifest_binds_hex_and_batch_contract(tmp_path: Path) -> None:
    hex_path = tmp_path / "zephyr.hex"
    hex_path.write_bytes(b":00000001FF\n")

    manifest = power_profile_manifest(hex_path, repeats=256, role_seconds=30)

    expected = hashlib.sha256(hex_path.read_bytes()).hexdigest()
    assert manifest["hex_sha256"] == expected
    assert manifest["firmware_sha256"] == expected
    assert manifest["hex_path"] == "zephyr.hex"
    assert manifest["operator_batch_contract"] == "operator_batch_v1"
    assert manifest["operator_batch_repeats"] == 256


def test_build_power_profile_dry_run_is_write_free(tmp_path: Path) -> None:
    out = tmp_path / "artifact"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/build_power_profile.py"),
            "--build-dir",
            str(tmp_path / "build"),
            "--out-dir",
            str(out),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    plan = json.loads(completed.stdout)
    assert plan["operator_batch_repeats"] == 256
    assert plan["gpio_markers_enabled"] is True
    assert not out.exists()


def test_resource_bound_power_profile_manifest_copies_and_revalidates_lineage(
    tmp_path: Path,
) -> None:
    report, identity, weights = _resource_report(tmp_path)
    evidence = load_resource_model_evidence(report, identity)
    hex_path = tmp_path / "zephyr.hex"
    hex_path.write_bytes(b":00000001FF\n")
    out = tmp_path / "artifact"

    manifest_path, manifest = publish_power_profile_artifact(
        hex_path,
        out,
        repeats=256,
        role_seconds=30,
        model_evidence=evidence,
    )
    binding = load_power_profile_build_manifest(manifest_path)

    assert manifest["schema_version"] == 2
    assert binding["model_evidence"]["artifact_identity_sha256"] == identity
    assert binding["model_evidence"]["weights_sha256"] == hashlib.sha256(
        weights.read_bytes()
    ).hexdigest()
    assert binding["model_evidence"]["kernel"] == "cmsis_s8_s32_tile"
    assert binding["model_evidence"]["cmsis_output_tile"] == 16
    assert binding["model_evidence"]["cmsis_message_batch"] == 2

    (out / "weights_autorole.h").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="weights"):
        load_power_profile_build_manifest(manifest_path)


def test_resource_evidence_rejects_tampered_source_header(tmp_path: Path) -> None:
    report, identity, weights = _resource_report(tmp_path)
    weights.write_text("tampered", encoding="utf-8")

    with pytest.raises(ValueError, match="weights"):
        load_resource_model_evidence(report, identity)


def test_resource_bound_dry_run_derives_kernel_and_generated_dir(tmp_path: Path) -> None:
    report, identity, _ = _resource_report(tmp_path)
    out = tmp_path / "artifact"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/build_power_profile.py"),
            "--resource-report",
            str(report),
            "--artifact-identity",
            identity,
            "--build-dir",
            str(tmp_path / "build"),
            "--out-dir",
            str(out),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    plan = json.loads(completed.stdout)
    assert plan["model_evidence"]["artifact_identity_sha256"] == identity
    assert plan["model_evidence"]["kernel"] == "cmsis_s8_s32_tile"
    cxx_flags = next(
        arg for arg in plan["command"] if arg.startswith("-DCMAKE_CXX_FLAGS=")
    )
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in cxx_flags
    assert "-DAUTOROLE_CMSIS_OUTPUT_TILE=16" in cxx_flags
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in cxx_flags
    assert not out.exists()


@pytest.mark.parametrize("kernel", ["scalar_q7", "direct_smlad_q7"])
def test_non_cmsis_resource_profile_preserves_null_tile(
    tmp_path: Path, kernel: str
) -> None:
    report, identity, _ = _resource_report(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    deployment = payload["candidates"][0]["deployment_contract"]
    deployment["kernel"] = kernel
    deployment["cmsis_output_tile"] = None
    deployment["cmsis_message_batch"] = 1
    report.write_text(json.dumps(payload), encoding="utf-8")

    evidence = load_resource_model_evidence(report, identity)
    hex_path = tmp_path / "zephyr.hex"
    hex_path.write_bytes(b":00000001FF\n")
    manifest_path, _ = publish_power_profile_artifact(
        hex_path,
        tmp_path / "artifact",
        repeats=256,
        role_seconds=30,
        model_evidence=evidence,
    )
    binding = load_power_profile_build_manifest(manifest_path)

    assert evidence.kernel == kernel
    assert evidence.cmsis_output_tile is None
    assert binding["model_evidence"]["cmsis_output_tile"] is None


def test_direct_dry_run_includes_cmsis_support_headers(tmp_path: Path) -> None:
    report, identity, _ = _resource_report(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    deployment = payload["candidates"][0]["deployment_contract"]
    deployment.update(
        {
            "kernel": "direct_smlad_q7",
            "cmsis_output_tile": None,
            "cmsis_message_batch": 1,
        }
    )
    report.write_text(json.dumps(payload), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/build_power_profile.py"),
            "--resource-report",
            str(report),
            "--artifact-identity",
            identity,
            "--build-dir",
            str(tmp_path / "build"),
            "--out-dir",
            str(tmp_path / "artifact"),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    command = json.loads(completed.stdout)["command"]
    extra = next(part for part in command if part.startswith("-DEXTRA_CONF_FILE="))
    flags = next(part for part in command if part.startswith("-DCMAKE_CXX_FLAGS="))
    assert "cmsis_nn.conf" in extra
    assert "-DAUTOROLE_USE_DIRECT_DSP=1" in flags
