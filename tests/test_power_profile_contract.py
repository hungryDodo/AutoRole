from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.power_profile_contract import (
    PowerProfileContractError,
    load_power_profile_build_manifest,
    validate_power_profile_binding,
)


ROOT = Path(__file__).resolve().parents[1]


def _manifest(tmp_path: Path, **changes) -> tuple[Path, Path]:
    (tmp_path / "zephyr").mkdir(parents=True)
    hex_path = tmp_path / "zephyr/zephyr.hex"
    hex_path.write_bytes(b":020000040000FA\n:00000001FF\n")
    digest = hashlib.sha256(hex_path.read_bytes()).hexdigest()
    payload = {
        "schema": "autorole.power-profile-build",
        "schema_version": 1,
        "hex_path": "zephyr/zephyr.hex",
        "hex_sha256": digest,
        "firmware_sha256": digest,
        "operator_batch_contract": "operator_batch_v1",
        "operator_batch_repeats": 256,
        "gpio_markers_enabled": True,
        "uart_markers_enabled": False,
        "logging_enabled": False,
    }
    payload.update(changes)
    manifest_path = tmp_path / "power_profile_build_manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path, hex_path


def test_verified_manifest_binds_hex_hash_and_operator_contract(tmp_path):
    manifest_path, _ = _manifest(tmp_path)

    binding = load_power_profile_build_manifest(manifest_path)

    assert binding["calibration_evidence_eligible"] is True
    assert binding["firmware_sha256"] == binding["hex_sha256"]
    assert binding["operator_batch_contract"] == "operator_batch_v1"
    assert binding["operator_batch_repeats"] == 256
    assert validate_power_profile_binding(binding) == binding


def test_manifest_fails_closed_for_tampered_hex_or_polluting_output(tmp_path):
    manifest_path, hex_path = _manifest(tmp_path)
    binding = load_power_profile_build_manifest(manifest_path)
    hex_path.write_bytes(b"tampered")

    with pytest.raises(PowerProfileContractError, match="HEX SHA-256"):
        validate_power_profile_binding(binding)

    other = tmp_path / "other"
    other.mkdir()
    unsafe_manifest, _ = _manifest(other, uart_markers_enabled=True)
    with pytest.raises(PowerProfileContractError, match="uart_markers_enabled"):
        load_power_profile_build_manifest(unsafe_manifest)


def test_capture_series_cli_requires_unsafe_or_a_verified_manifest(tmp_path):
    common = [
        sys.executable,
        str(ROOT / "scripts/hardware/ppk2.py"),
        "capture-series",
        "--port",
        "/dev/fake-ppk2",
        "--out",
        str(tmp_path / "series"),
        "--powered-seconds",
        "2",
        "--dry-run",
    ]
    rejected = subprocess.run(
        [*common, "--firmware-sha256", "a" * 64],
        check=False,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 2
    assert "unsafe_exploratory" in rejected.stderr

    manifest_path, _ = _manifest(tmp_path / "verified")
    profile = load_power_profile_build_manifest(manifest_path)
    accepted = subprocess.run(
        [
            *common,
            "--firmware-sha256",
            str(profile["firmware_sha256"]),
            "--power-profile-manifest",
            str(manifest_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(accepted.stdout)
    assert plan["calibration_evidence_eligible"] is True
    assert plan["operator_batch_repeats"] == 256
    assert not (tmp_path / "series").exists()
