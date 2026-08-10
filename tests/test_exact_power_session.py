from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest
import yaml

from autorole.hardware.exact_power_session import (
    execute_session,
    load_exact_power_session,
    session_commands,
    validate_completed_service_session,
)


def _fixture(tmp_path: Path) -> Path:
    artifact = tmp_path / "firmware"
    artifact.mkdir()
    hex_path = artifact / "zephyr.hex"
    hex_path.write_bytes(b":00000001FF\n")
    weights = artifact / "weights_autorole.h"
    weights.write_text("#define AUTOROLE_SENSOR_DIM 2\n", encoding="utf-8")
    weights_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    report = artifact / "resource_report.json"
    report.write_text(
        json.dumps(
            {
                "schema": "autorole.capacity-search",
                "candidates": [
                    {
                        "artifact_identity_sha256": "a" * 64,
                        "artifact_files": {
                            "weights_header": {"sha256": weights_sha}
                        },
                        "weight_source": {
                            "kind": "qat_checkpoint",
                            "checkpoint_sha256": "b" * 64,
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
    manifest = artifact / "power_profile_build_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "autorole.power-profile-build",
                "schema_version": 2,
                "board": "nrf52840dk/nrf52840",
                "hex_path": "zephyr.hex",
                "hex_sha256": hashlib.sha256(hex_path.read_bytes()).hexdigest(),
                "firmware_sha256": hashlib.sha256(hex_path.read_bytes()).hexdigest(),
                "marker_mode": "gpio_d0_d7",
                "marker_contract_version": 2,
                "operator_batch_contract": "operator_batch_v1",
                "operator_batch_repeats": 256,
                "role_seconds": 30,
                "gpio_markers_enabled": True,
                "uart_markers_enabled": False,
                "logging_enabled": False,
                "model_evidence": {
                    "schema": "autorole.power-profile-model-evidence",
                    "schema_version": 1,
                    "resource_report_path": "resource_report.json",
                    "resource_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                    "weights_path": "weights_autorole.h",
                    "weights_sha256": weights_sha,
                    "artifact_identity_sha256": "a" * 64,
                    "checkpoint_sha256": "b" * 64,
                    "kernel": "cmsis_s8_s32_tile",
                    "cmsis_output_tile": 16,
                    "cmsis_message_batch": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    contract = tmp_path / "session.yaml"
    contract.write_text(
        yaml.safe_dump(
            {
                "schema": "autorole.exact-power-session",
                "schema_version": 1,
                "node_id": 3,
                "probe_serial": "001050299869",
                "ppk2_serial": "D9BCD57B39C3",
                "power_profile_manifest": str(manifest),
                "power_profile_manifest_sha256": hashlib.sha256(
                    manifest.read_bytes()
                ).hexdigest(),
                "hex_sha256": hashlib.sha256(hex_path.read_bytes()).hexdigest(),
                "output_dir": str(tmp_path / "capture"),
                "voltage_mv": 3000,
                "prepower_seconds": 0.5,
                "powered_seconds": 160.0,
                "postpower_seconds": 0.5,
                "flash_delay_seconds": 1.0,
                "flash_timeout_seconds": 45.0,
                "current_limit_ma": 50.0,
                "overcurrent_samples": 100,
                "recover": True,
                "programmer_container_image": "pytorch/pytorch:test",
                "evidence_scope": "single_cycle_uncalibrated_provisional",
            }
        ),
        encoding="utf-8",
    )
    return contract


def test_exact_session_binds_image_identity_and_builds_commands(tmp_path: Path) -> None:
    session = load_exact_power_session(_fixture(tmp_path))
    commands = session_commands(
        session,
        ppk_port="/dev/ttyACM0",
        openocd_root=tmp_path / "openocd",
    )

    assert session.model_evidence["artifact_identity_sha256"] == "a" * 64
    assert commands["capture"][0:3] == ["uv", "run", "--frozen"]
    assert "--confirm-source-meter-wiring" in commands["capture"]
    assert commands["flash"][:4] == ["docker", "run", "--rm", "--privileged"]
    assert "adapter serial 001050299869" in commands["flash"]
    assert "pytorch/pytorch:test" in commands["flash"]
    assert any("nrf52_recover" in part for part in commands["flash"])


def test_exact_session_rejects_changed_hex(tmp_path: Path) -> None:
    contract = _fixture(tmp_path)
    payload = yaml.safe_load(contract.read_text(encoding="utf-8"))
    manifest = Path(payload["power_profile_manifest"])
    (manifest.parent / "zephyr.hex").write_bytes(b"changed")

    with pytest.raises(ValueError, match="HEX"):
        load_exact_power_session(contract)


def test_flash_failure_terminates_capture_and_forces_ppk_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = load_exact_power_session(_fixture(tmp_path))
    openocd_root = tmp_path / "openocd"
    commands = session_commands(
        session, ppk_port="/dev/fake", openocd_root=openocd_root
    )
    shutdown_ports: list[str] = []

    class FakeCapture:
        returncode: int | None = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def communicate(self, timeout=None):
            del timeout
            return "capture-out", "capture-err"

    capture = FakeCapture()
    monkeypatch.setattr(
        "autorole.hardware.exact_power_session.force_output_off",
        shutdown_ports.append,
    )
    monkeypatch.setattr(
        "autorole.hardware.exact_power_session.subprocess.Popen",
        lambda *args, **kwargs: capture,
    )
    monkeypatch.setattr(
        "autorole.hardware.exact_power_session.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 7, stdout="flash-out", stderr="flash-failed"
        ),
    )
    monkeypatch.setattr("autorole.hardware.exact_power_session.time.sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="OpenOCD failed"):
        execute_session(session, commands, ppk_port="/dev/fake")

    assert capture.returncode == -15
    assert shutdown_ports == ["/dev/fake", "/dev/fake"]


def test_service_session_binding_rejects_failed_or_relabelled_flash(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    manifest = run / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    session = {
        "schema": "autorole.exact-power-session-result",
        "status": "complete",
        "flash_returncode": 0,
        "ppk_output_off_on_return": True,
        "capture_manifest": str(manifest),
        "session": {
            "power_profile_manifest_sha256": "a" * 64,
            "hex_sha256": "b" * 64,
        },
    }
    path = run / "service_session.json"
    path.write_text(json.dumps(session), encoding="utf-8")

    evidence = validate_completed_service_session(
        run, build_manifest_sha256="a" * 64, hex_sha256="b" * 64
    )
    assert evidence["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    session["flash_returncode"] = 1
    path.write_text(json.dumps(session), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        validate_completed_service_session(
            run, build_manifest_sha256="a" * 64, hex_sha256="b" * 64
        )
