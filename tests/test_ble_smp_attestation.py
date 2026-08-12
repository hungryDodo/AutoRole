from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.ble_smp_attestation import (
    CURRENT_FIRMWARE_ENDPOINT_AVAILABLE,
    MAX_JSON_BYTES,
    AttestationError,
    build_dry_plan,
    build_parser_evidence,
    load_attestation_manifest,
    parse_attestation_response,
    run_live_attestation,
)


DIGEST = hashlib.sha256(b"current-image").hexdigest()
CHALLENGE = "ab" * 32
ROOT = Path(__file__).resolve().parents[1]


def _tool(tmp_path: Path, content: bytes | None = None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "attest-tool"
    path.write_bytes(content or b"#!/bin/sh\nexit 99\n")
    path.chmod(0o700)
    return path


def _manifest(
    tmp_path: Path, *, tool_content: bytes | None = None, **changes: object
) -> Path:
    tool = _tool(tmp_path, tool_content)
    payload = {
        "schema": "autorole.ble-smp-attestation-manifest.v1",
        "attestation_id": "node-4-preflight",
        "node_id": "4",
        "hardware_uid": "nrf52840-ficr-0011223344556677",
        "expected_mcuboot_image_sha256": DIGEST,
        "minimum_boot_epoch": 11,
        "locator": {
            "controller_address": "00:11:22:33:44:55",
            "peer_identity_address": "C0:98:E5:00:00:04",
            "credential_reference": "bluez-agent:autorole-node-4",
        },
        "tool": {
            "path": str(tool.resolve()),
            "sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
            "protocol": "autorole-external-mcumgr-json-v1",
        },
        "timeout_seconds": 5,
    }
    payload.update(changes)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _response(**changes: object) -> bytes:
    payload = {
        "schema": "autorole.ble-smp-attestation-response.v1",
        "operation": "read_only_attestation",
        "challenge": CHALLENGE,
        "controller": {"address": "00:11:22:33:44:55", "powered": True},
        "peer": {
            "identity_address": "C0:98:E5:00:00:04",
            "connected": True,
            "authenticated": True,
            "encrypted": True,
            "bonded": True,
        },
        "device": {
            "hardware_uid": "nrf52840-ficr-0011223344556677",
            "boot_epoch": 12,
        },
        "images": [
            {"slot": 0, "active": True, "confirmed": True, "sha256": DIGEST},
            {"slot": 1, "active": False, "confirmed": False, "sha256": "1" * 64},
        ],
        "mutation": {"requested": False, "performed": False},
    }
    payload.update(changes)
    return json.dumps(payload, separators=(",", ":")).encode()


def test_strict_response_binds_full_read_only_attestation(tmp_path: Path):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    observed = parse_attestation_response(_response(), manifest, challenge=CHALLENGE)
    assert observed.active_slot == 0
    assert observed.confirmed is True
    assert observed.boot_epoch == 12
    evidence = build_parser_evidence(
        manifest, _response(), challenge=CHALLENGE, origin="injected_test"
    )
    assert evidence["claim"] == {
        "evidence_class": "injected_parser_only_no_hardware_evidence",
        "fake_or_replay": True,
        "hardware_mutated": False,
        "read_only": True,
        "real_hil": False,
    }
    assert evidence["transport_security"]["authenticated"] is True
    assert evidence["transport_security"]["encrypted"] is True
    assert evidence["tool"]["sha256"] == manifest.tool_sha256
    assert set(evidence["source_sha256"]) == {
        "src/autorole/hardware/ble_smp_attestation.py",
        "src/autorole/hardware/ble_smp_process.py",
        "scripts/hardware/attest_ble_smp.py",
    }


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b'{"schema":"x"', "JSON"),
        (
            b'{"schema":"autorole.ble-smp-attestation-response.v1",'
            b'"schema":"autorole.ble-smp-attestation-response.v1"}',
            "duplicate",
        ),
        (b"\xff", "UTF-8"),
    ],
)
def test_truncated_duplicate_and_non_utf8_json_fail_closed(
    tmp_path: Path, payload: bytes, message: str
):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    with pytest.raises(AttestationError, match=message):
        parse_attestation_response(payload, manifest, challenge=CHALLENGE)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"challenge": "cd" * 32}, "challenge"),
        ({"device": {"hardware_uid": "wrong", "boot_epoch": 12}}, "UID"),
        (
            {
                "device": {
                    "hardware_uid": "nrf52840-ficr-0011223344556677",
                    "boot_epoch": 10,
                }
            },
            "stale",
        ),
        (
            {
                "images": [
                    {"slot": 0, "active": True, "confirmed": True, "sha256": DIGEST},
                    {"slot": 0, "active": False, "confirmed": False, "sha256": "1" * 64},
                ]
            },
            "duplicate slot",
        ),
        (
            {"mutation": {"requested": True, "performed": False}},
            "mutation",
        ),
    ],
)
def test_identity_freshness_duplicate_slot_and_mutation_attacks_fail(
    tmp_path: Path, changes: dict[str, object], message: str
):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    with pytest.raises(AttestationError, match=message):
        parse_attestation_response(_response(**changes), manifest, challenge=CHALLENGE)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"controller": {"address": "00:11:22:33:44:66", "powered": True}},
            "controller locator",
        ),
        (
            {
                "peer": {
                    "identity_address": "C0:98:E5:00:00:05",
                    "connected": True,
                    "authenticated": True,
                    "encrypted": True,
                    "bonded": True,
                }
            },
            "peer identity locator",
        ),
        (
            {
                "peer": {
                    "identity_address": "C0:98:E5:00:00:04",
                    "connected": True,
                    "authenticated": False,
                    "encrypted": True,
                    "bonded": True,
                }
            },
            "authenticated",
        ),
        (
            {
                "peer": {
                    "identity_address": "C0:98:E5:00:00:04",
                    "connected": True,
                    "authenticated": True,
                    "encrypted": False,
                    "bonded": True,
                }
            },
            "encrypted",
        ),
        (
            {"controller": {"address": "00:11:22:33:44:55", "powered": False}},
            "controller powered",
        ),
        (
            {
                "peer": {
                    "identity_address": "C0:98:E5:00:00:04",
                    "connected": False,
                    "authenticated": True,
                    "encrypted": True,
                    "bonded": True,
                }
            },
            "connected",
        ),
        (
            {
                "peer": {
                    "identity_address": "C0:98:E5:00:00:04",
                    "connected": True,
                    "authenticated": True,
                    "encrypted": True,
                    "bonded": False,
                }
            },
            "bonded",
        ),
        (
            {
                "images": [
                    {"slot": 0, "active": True, "confirmed": True, "sha256": "2" * 64},
                    {"slot": 1, "active": False, "confirmed": False, "sha256": "1" * 64},
                ]
            },
            "digest mismatch",
        ),
        (
            {
                "images": [
                    {"slot": 1, "active": True, "confirmed": True, "sha256": DIGEST},
                    {"slot": 0, "active": False, "confirmed": False, "sha256": "1" * 64},
                ]
            },
            "slot-zero",
        ),
        (
            {
                "images": [
                    {"slot": 0, "active": True, "confirmed": False, "sha256": DIGEST},
                    {"slot": 1, "active": False, "confirmed": False, "sha256": "1" * 64},
                ]
            },
            "not confirmed",
        ),
        (
            {
                "images": [
                    {"slot": 0, "active": True, "confirmed": True, "sha256": DIGEST},
                    {"slot": 1, "active": False, "confirmed": False, "sha256": DIGEST},
                ]
            },
            "duplicate digest",
        ),
    ],
)
def test_each_transport_identity_and_image_binding_fails_independently(
    tmp_path: Path, changes: dict[str, object], message: str
):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    with pytest.raises(AttestationError, match=message):
        parse_attestation_response(_response(**changes), manifest, challenge=CHALLENGE)


@pytest.mark.parametrize(
    "secret_key", ["password", "passkey", "token", "private_key", "credential"]
)
def test_manifest_rejects_inline_secret_fields(tmp_path: Path, secret_key: str):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["locator"][secret_key] = "secret"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AttestationError, match="strict fields"):
        load_attestation_manifest(path)


def test_manifest_requires_stable_identity_locator_and_reference(tmp_path: Path):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["locator"]["peer_identity_address"] = "autorole-ota-nonprod"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AttestationError, match="identity address"):
        load_attestation_manifest(path)
    path = _manifest(tmp_path / "inline")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["locator"]["credential_reference"] = "123456"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AttestationError, match="credential reference"):
        load_attestation_manifest(path)


@pytest.mark.parametrize(
    "reference",
    [
        "bluez-agent:node-4/secret",
        "keyring:node-4-token",
        "secret-service:node-4-material",
        "bluez-agent://autorole/node-4",
        "bluez-agent:node 4",
    ],
)
def test_credential_reference_is_opaque_approved_id_without_sensitive_path(
    tmp_path: Path, reference: str
):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["locator"]["credential_reference"] = reference
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AttestationError, match="credential reference"):
        load_attestation_manifest(path)


def test_dry_plan_has_no_runner_call_and_reports_current_blockers(tmp_path: Path):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    plan = build_dry_plan(manifest)
    assert CURRENT_FIRMWARE_ENDPOINT_AVAILABLE is False
    assert plan["hardware_io_executed"] is False
    assert plan["ready_for_live_attestation"] is False
    assert "firmware_endpoint_unavailable" in plan["blockers"]
    assert plan["claim"]["real_hil"] is False


def test_live_gate_matches_current_nonproduction_firmware_boundary():
    config = (ROOT / "firmware/nrf52840/prj_ota.conf").read_text(encoding="utf-8")
    source = (ROOT / "firmware/nrf52840/src/ota_smp.cpp").read_text(encoding="utf-8")
    assert "CONFIG_BT_SMP=n" in config
    assert "mgmt_register_group" not in source
    assert CURRENT_FIRMWARE_ENDPOINT_AVAILABLE is False


def test_live_and_replay_sources_have_no_unbounded_capture_shortcut():
    backend = (ROOT / "src/autorole/hardware/ble_smp_process.py").read_text(
        encoding="utf-8"
    )
    cli = (ROOT / "scripts/hardware/attest_ble_smp.py").read_text(encoding="utf-8")
    assert ".communicate(" not in backend
    assert "capture_output" not in backend
    assert ".read_bytes()" not in cli
    assert "read_bounded_response(args.replay_json)" in cli
    assert 'f"/proc/self/fd/{self.descriptor}"' in backend


def test_live_path_fails_before_subprocess_or_bluetooth_io(tmp_path: Path):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    calls: list[object] = []

    def forbidden_popen(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        calls.append((args, kwargs))
        raise AssertionError("Popen must not execute")

    with pytest.raises(AttestationError, match="firmware.*endpoint"):
        run_live_attestation(manifest, popen_factory=forbidden_popen)
    assert calls == []


def test_tool_missing_or_changed_is_reported_without_execution(tmp_path: Path):
    manifest_path = _manifest(tmp_path)
    manifest = load_attestation_manifest(manifest_path)
    Path(manifest.tool_path).write_bytes(b"changed")
    plan = build_dry_plan(manifest)
    assert "tool_sha256_mismatch" in plan["blockers"]
    Path(manifest.tool_path).unlink()
    plan = build_dry_plan(manifest)
    assert "tool_missing" in plan["blockers"]


def test_timeout_from_injected_subprocess_is_never_hil(tmp_path: Path, monkeypatch):
    manifest = load_attestation_manifest(
        _manifest(
            tmp_path,
            tool_content=b"#!/bin/sh\nsleep 5\n",
            timeout_seconds=1,
        )
    )
    monkeypatch.setattr(
        "autorole.hardware.ble_smp_attestation.CURRENT_FIRMWARE_ENDPOINT_AVAILABLE", True
    )

    with pytest.raises(AttestationError, match="timed out"):
        run_live_attestation(
            manifest,
            popen_factory=subprocess.Popen,
            challenge_factory=lambda: CHALLENGE,
        )


def test_injected_subprocess_proves_command_adapter_but_never_hil(
    tmp_path: Path, monkeypatch
):
    arguments = tmp_path / "arguments.txt"
    response_text = _response().decode()
    script = (
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > '{arguments}'\n"
        f"printf '%s' '{response_text}'\n"
    ).encode()
    manifest = load_attestation_manifest(_manifest(tmp_path, tool_content=script))
    monkeypatch.setattr(
        "autorole.hardware.ble_smp_attestation.CURRENT_FIRMWARE_ENDPOINT_AVAILABLE", True
    )
    report = run_live_attestation(
        manifest,
        popen_factory=subprocess.Popen,
        challenge_factory=lambda: CHALLENGE,
    )
    observed_arguments = arguments.read_text(encoding="utf-8").splitlines()
    assert observed_arguments[:2] == ["attest", "--read-only"]
    assert not any(
        value in observed_arguments for value in ("upload", "reset", "test", "confirm")
    )
    assert report["tool"]["descriptor_executed"] is True
    assert report["tool"]["pre_execution"] == report["tool"]["post_execution"]
    assert report["claim"]["real_hil"] is False
    assert report["claim"]["evidence_class"] == (
        "injected_subprocess_only_no_hardware_evidence"
    )


def test_live_stdout_is_bounded_during_read(tmp_path: Path, monkeypatch):
    script = b"#!/bin/sh\nhead -c 65537 /dev/zero\n"
    manifest = load_attestation_manifest(_manifest(tmp_path, tool_content=script))
    monkeypatch.setattr(
        "autorole.hardware.ble_smp_attestation.CURRENT_FIRMWARE_ENDPOINT_AVAILABLE", True
    )
    with pytest.raises(AttestationError, match="bounded stdout"):
        run_live_attestation(
            manifest,
            popen_factory=subprocess.Popen,
            challenge_factory=lambda: CHALLENGE,
        )


def test_tool_path_swap_during_execution_fails_closed(tmp_path: Path, monkeypatch):
    tool_path = tmp_path / "attest-tool"
    replacement = tmp_path / "replacement"
    response_text = _response().decode()
    script = (
        "#!/usr/bin/env python3\n"
        "import os\n"
        "from pathlib import Path\n"
        f"replacement = Path({str(replacement)!r})\n"
        "replacement.write_bytes(b'#!/bin/sh\\nexit 77\\n')\n"
        "replacement.chmod(0o700)\n"
        f"os.replace(replacement, Path({str(tool_path)!r}))\n"
        f"print({response_text!r}, end='')\n"
    ).encode()
    manifest = load_attestation_manifest(_manifest(tmp_path, tool_content=script))
    monkeypatch.setattr(
        "autorole.hardware.ble_smp_attestation.CURRENT_FIRMWARE_ENDPOINT_AVAILABLE", True
    )
    with pytest.raises(AttestationError, match="tool (path identity|descriptor) changed"):
        run_live_attestation(
            manifest,
            popen_factory=subprocess.Popen,
            challenge_factory=lambda: CHALLENGE,
        )


@pytest.mark.parametrize("mutation", ["unlink", "same_inode_modify"])
def test_tool_unlink_or_same_inode_modify_during_execution_fails_closed(
    tmp_path: Path, monkeypatch, mutation: str
):
    tool_path = tmp_path / "attest-tool"
    response_text = _response().decode()
    operation = (
        f"os.unlink({str(tool_path)!r})"
        if mutation == "unlink"
        else f"Path({str(tool_path)!r}).open('ab').write(b'changed')"
    )
    script = (
        "#!/usr/bin/env python3\nimport os\nfrom pathlib import Path\n"
        f"{operation}\nprint({response_text!r}, end='')\n"
    ).encode()
    manifest = load_attestation_manifest(_manifest(tmp_path, tool_content=script))
    inode_before = tool_path.stat().st_ino
    monkeypatch.setattr(
        "autorole.hardware.ble_smp_attestation.CURRENT_FIRMWARE_ENDPOINT_AVAILABLE", True
    )
    with pytest.raises(AttestationError, match="bound tool descriptor changed"):
        run_live_attestation(
            manifest,
            popen_factory=subprocess.Popen,
            challenge_factory=lambda: CHALLENGE,
        )
    if mutation == "same_inode_modify":
        assert tool_path.stat().st_ino == inode_before


def test_cli_defaults_dry_is_create_once_and_execute_fails_closed(tmp_path: Path):
    manifest_path = _manifest(tmp_path)
    output = tmp_path / "plan.json"
    command = [
        sys.executable,
        "scripts/hardware/attest_ble_smp.py",
        "--manifest",
        str(manifest_path),
        "--output",
        str(output),
    ]
    first = subprocess.run(command, text=True, capture_output=True, check=False)
    assert first.returncode == 0, first.stderr
    plan = json.loads(first.stdout)
    assert plan["hardware_io_executed"] is False
    assert plan["claim"]["real_hil"] is False
    assert json.loads(output.read_text(encoding="utf-8")) == plan
    second = subprocess.run(command, text=True, capture_output=True, check=False)
    assert second.returncode == 2
    assert "refusing overwrite" in second.stderr

    live = subprocess.run(
        command[:-2] + ["--execute"], text=True, capture_output=True, check=False
    )
    assert live.returncode == 2
    assert "firmware lacks" in live.stderr


def test_cli_replay_is_explicitly_non_hil(tmp_path: Path):
    manifest_path = _manifest(tmp_path)
    replay = tmp_path / "response.json"
    replay.write_bytes(_response())
    result = subprocess.run(
        [
            sys.executable,
            "scripts/hardware/attest_ble_smp.py",
            "--manifest",
            str(manifest_path),
            "--replay-json",
            str(replay),
            "--challenge",
            CHALLENGE,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["claim"]["fake_or_replay"] is True
    assert report["claim"]["real_hil"] is False
    assert report["claim"]["evidence_class"] == "replay_parser_only_no_hardware_evidence"


def test_cli_replay_oversize_is_rejected_by_bounded_reader(tmp_path: Path):
    manifest_path = _manifest(tmp_path)
    replay = tmp_path / "oversize.json"
    replay.write_bytes(b"{" + b" " * MAX_JSON_BYTES)
    result = subprocess.run(
        [
            sys.executable,
            "scripts/hardware/attest_ble_smp.py",
            "--manifest",
            str(manifest_path),
            "--replay-json",
            str(replay),
            "--challenge",
            CHALLENGE,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "1..65536 bytes" in result.stderr


@pytest.mark.parametrize("action", ["upload", "reset", "test_boot", "confirm"])
def test_mutating_actions_are_unconditionally_rejected(tmp_path: Path, action: str):
    manifest = load_attestation_manifest(_manifest(tmp_path))
    with pytest.raises(PermissionError, match="read-only"):
        manifest.run_action(action)
