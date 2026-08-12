"""Strict, read-only BLE SMP attestation prerequisite.

The current firmware does not expose the authenticated identity/boot-epoch endpoint
required by this contract.  Live execution therefore fails before starting a tool.
Injected and replay payloads exist only to validate the adapter and parser.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import secrets
from typing import Any, Callable

from autorole.hardware.ble_smp_process import (
    BoundedExecution,
    PopenFactory,
    ProcessBoundaryError,
    ToolSnapshot,
    inspect_executable,
    open_bound_executable,
    read_bounded_regular,
    run_bound_json_tool,
)


MANIFEST_SCHEMA = "autorole.ble-smp-attestation-manifest.v1"
RESPONSE_SCHEMA = "autorole.ble-smp-attestation-response.v1"
REPORT_SCHEMA = "autorole.ble-smp-attestation-report.v1"
TOOL_PROTOCOL = "autorole-external-mcumgr-json-v1"
CURRENT_FIRMWARE_ENDPOINT_AVAILABLE = False
MAX_JSON_BYTES = 64 * 1024

_SHA256 = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_MAC = re.compile(r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}")
_CREDENTIAL_REFERENCE = re.compile(
    r"(bluez-agent|keyring|secret-service):([A-Za-z0-9][A-Za-z0-9._-]{0,63})"
)
_SENSITIVE_REFERENCE_WORDS = ("secret", "token", "material", "password", "passkey", "private")
_MANIFEST_KEYS = {
    "schema", "attestation_id", "node_id", "hardware_uid",
    "expected_mcuboot_image_sha256", "minimum_boot_epoch", "locator", "tool",
    "timeout_seconds",
}
_LOCATOR_KEYS = {
    "controller_address", "peer_identity_address", "credential_reference"
}
_TOOL_KEYS = {"path", "sha256", "protocol"}
_RESPONSE_KEYS = {
    "schema", "operation", "challenge", "controller", "peer", "device", "images",
    "mutation",
}


class AttestationError(ValueError):
    """Fail-closed attestation input or observation error."""


def _exact_object(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise AttestationError(f"{label} has strict fields {sorted(keys)}")
    return value


def _text(value: Any, label: str, *, token: bool = False) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise AttestationError(f"{label} must be non-empty normalized text")
    if token and _TOKEN.fullmatch(value) is None:
        raise AttestationError(f"{label} must be a stable token")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise AttestationError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        suffix = f"..{maximum}" if maximum is not None else " or greater"
        raise AttestationError(f"{label} must be an integer {minimum}{suffix}")
    return value


def _boolean(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise AttestationError(f"{label} must be an exact boolean")
    return value


def _address(value: Any, label: str) -> str:
    text = _text(value, label)
    if _MAC.fullmatch(text) is None:
        raise AttestationError(f"{label} must be a stable uppercase BLE identity address")
    return text


def _credential_reference(value: Any) -> str:
    text = _text(value, "credential reference")
    match = _CREDENTIAL_REFERENCE.fullmatch(text)
    if match is None or any(word in match.group(2).lower() for word in _SENSITIVE_REFERENCE_WORDS):
        raise AttestationError(
            "credential reference must be an approved scheme plus opaque non-sensitive key ID"
        )
    return text


def _duplicate_rejecting_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise AttestationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json_bytes(data: bytes, label: str) -> dict[str, Any]:
    if not isinstance(data, bytes) or not data or len(data) > MAX_JSON_BYTES:
        raise AttestationError(f"{label} JSON must contain 1..{MAX_JSON_BYTES} bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AttestationError(f"{label} must be UTF-8 JSON") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=lambda item: (_ for _ in ()).throw(
                AttestationError(f"non-finite JSON value: {item}")
            ),
        )
    except AttestationError:
        raise
    except json.JSONDecodeError as exc:
        raise AttestationError(f"{label} JSON is truncated or invalid") from exc
    if not isinstance(value, dict):
        raise AttestationError(f"{label} JSON must be an object")
    return value


def _regular_json(path: str | Path, label: str) -> tuple[Path, bytes]:
    try:
        return read_bounded_regular(path, label=label, max_bytes=MAX_JSON_BYTES)
    except ProcessBoundaryError as exc:
        raise AttestationError(str(exc)) from exc


def read_bounded_response(path: str | Path) -> bytes:
    try:
        _resolved, data = read_bounded_regular(
            path, label="attestation replay", max_bytes=MAX_JSON_BYTES
        )
    except ProcessBoundaryError as exc:
        if exc.code == "oversize":
            raise AttestationError(
                f"attestation response JSON must contain 1..{MAX_JSON_BYTES} bytes"
            ) from exc
        raise AttestationError(str(exc)) from exc
    return data


@dataclass(frozen=True)
class AttestationManifest:
    attestation_id: str
    node_id: str
    hardware_uid: str
    expected_digest: str
    minimum_boot_epoch: int
    controller_address: str
    peer_identity_address: str
    credential_reference: str
    tool_path: str
    tool_sha256: str
    timeout_seconds: int
    manifest_path: str
    manifest_sha256: str

    def run_action(self, action: str) -> None:
        _text(action, "action")
        raise PermissionError("BLE SMP attestation is read-only; mutating actions are forbidden")


@dataclass(frozen=True)
class AttestationObservation:
    hardware_uid: str
    boot_epoch: int
    active_slot: int
    confirmed: bool
    digest: str
    controller_powered: bool
    connected: bool
    authenticated: bool
    encrypted: bool
    bonded: bool


def load_attestation_manifest(path: str | Path) -> AttestationManifest:
    resolved, data = _regular_json(path, "attestation manifest")
    payload = _exact_object(_strict_json_bytes(data, "manifest"), _MANIFEST_KEYS, "manifest")
    if payload["schema"] != MANIFEST_SCHEMA:
        raise AttestationError("unsupported attestation manifest schema")
    locator = _exact_object(payload["locator"], _LOCATOR_KEYS, "manifest locator")
    tool = _exact_object(payload["tool"], _TOOL_KEYS, "manifest tool")
    tool_path = Path(_text(tool["path"], "tool path"))
    if not tool_path.is_absolute():
        raise AttestationError("tool path must be absolute")
    if tool["protocol"] != TOOL_PROTOCOL:
        raise AttestationError("unsupported external tool protocol")
    return AttestationManifest(
        attestation_id=_text(payload["attestation_id"], "attestation_id", token=True),
        node_id=_text(payload["node_id"], "node_id", token=True),
        hardware_uid=_text(payload["hardware_uid"], "hardware_uid", token=True),
        expected_digest=_digest(
            payload["expected_mcuboot_image_sha256"], "expected MCUboot image digest"
        ),
        minimum_boot_epoch=_integer(payload["minimum_boot_epoch"], "minimum_boot_epoch"),
        controller_address=_address(locator["controller_address"], "controller address"),
        peer_identity_address=_address(
            locator["peer_identity_address"], "peer identity address"
        ),
        credential_reference=_credential_reference(locator["credential_reference"]),
        tool_path=str(tool_path),
        tool_sha256=_digest(tool["sha256"], "tool sha256"),
        timeout_seconds=_integer(payload["timeout_seconds"], "timeout_seconds", minimum=1, maximum=60),
        manifest_path=str(resolved),
        manifest_sha256=hashlib.sha256(data).hexdigest(),
    )


def parse_attestation_response(
    data: bytes, manifest: AttestationManifest, *, challenge: str
) -> AttestationObservation:
    _digest(challenge, "challenge")
    payload = _exact_object(
        _strict_json_bytes(data, "attestation response"), _RESPONSE_KEYS, "response"
    )
    if payload["schema"] != RESPONSE_SCHEMA or payload["operation"] != "read_only_attestation":
        raise AttestationError("unsupported read-only attestation response")
    if payload["challenge"] != challenge:
        raise AttestationError("attestation challenge mismatch; replay rejected")
    controller = _exact_object(payload["controller"], {"address", "powered"}, "controller")
    peer = _exact_object(
        payload["peer"],
        {"identity_address", "connected", "authenticated", "encrypted", "bonded"},
        "peer",
    )
    device = _exact_object(payload["device"], {"hardware_uid", "boot_epoch"}, "device")
    mutation = _exact_object(payload["mutation"], {"requested", "performed"}, "mutation")
    if _boolean(mutation["requested"], "mutation.requested") or _boolean(
        mutation["performed"], "mutation.performed"
    ):
        raise AttestationError("mutation was requested or performed")
    if _address(controller["address"], "observed controller address") != manifest.controller_address:
        raise AttestationError("BLE controller locator mismatch")
    if _address(peer["identity_address"], "observed peer identity address") != manifest.peer_identity_address:
        raise AttestationError("BLE peer identity locator mismatch")
    security = {
        "controller powered": _boolean(controller["powered"], "controller.powered"),
        "peer connected": _boolean(peer["connected"], "peer.connected"),
        "peer authenticated": _boolean(peer["authenticated"], "peer.authenticated"),
        "peer encrypted": _boolean(peer["encrypted"], "peer.encrypted"),
        "peer bonded": _boolean(peer["bonded"], "peer.bonded"),
    }
    missing = [name for name, value in security.items() if not value]
    if missing:
        raise AttestationError(f"BLE security state is not accepted: {missing}")
    uid = _text(device["hardware_uid"], "observed hardware UID", token=True)
    if uid != manifest.hardware_uid:
        raise AttestationError("hardware UID mismatch")
    epoch = _integer(device["boot_epoch"], "observed boot_epoch")
    if epoch < manifest.minimum_boot_epoch:
        raise AttestationError("stale boot epoch")
    images = payload["images"]
    if not isinstance(images, list) or not images:
        raise AttestationError("images must be a non-empty array")
    parsed: list[tuple[int, bool, bool, str]] = []
    slots: set[int] = set()
    digests: set[str] = set()
    for raw in images:
        image = _exact_object(raw, {"slot", "active", "confirmed", "sha256"}, "image")
        slot = _integer(image["slot"], "image slot", maximum=255)
        digest = _digest(image["sha256"], "image sha256")
        if slot in slots:
            raise AttestationError("duplicate slot in image list")
        if digest in digests:
            raise AttestationError("duplicate digest in image list")
        slots.add(slot)
        digests.add(digest)
        parsed.append(
            (slot, _boolean(image["active"], "image active"),
             _boolean(image["confirmed"], "image confirmed"), digest)
        )
    active = [image for image in parsed if image[1]]
    if len(active) != 1 or active[0][0] != 0:
        raise AttestationError("exactly one active slot-zero image is required")
    slot, _is_active, confirmed, digest = active[0]
    if not confirmed:
        raise AttestationError("active image is not confirmed")
    if digest != manifest.expected_digest:
        raise AttestationError("active MCUboot image digest mismatch")
    return AttestationObservation(
        hardware_uid=uid, boot_epoch=epoch, active_slot=slot, confirmed=confirmed,
        digest=digest, controller_powered=True, connected=True, authenticated=True,
        encrypted=True, bonded=True,
    )


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    relative = (
        "src/autorole/hardware/ble_smp_attestation.py",
        "src/autorole/hardware/ble_smp_process.py",
        "scripts/hardware/attest_ble_smp.py",
    )
    result: dict[str, str] = {}
    for name in relative:
        path = root / name
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _tool_state(manifest: AttestationManifest) -> tuple[str | None, ToolSnapshot | None]:
    return inspect_executable(manifest.tool_path, manifest.tool_sha256)


def _claim(origin: str, real_hil: bool) -> dict[str, Any]:
    fake = origin != "live_external_tool"
    if fake and real_hil:
        raise AttestationError("fake or replay evidence cannot be real HIL")
    evidence_class = (
        "live_read_only_ble_smp_attestation"
        if real_hil
        else "injected_parser_only_no_hardware_evidence"
        if origin == "injected_test"
        else "replay_parser_only_no_hardware_evidence"
        if origin == "replay_file"
        else "injected_subprocess_only_no_hardware_evidence"
    )
    return {
        "evidence_class": evidence_class,
        "fake_or_replay": fake,
        "hardware_mutated": False,
        "read_only": True,
        "real_hil": real_hil,
    }


def _build_evidence(
    manifest: AttestationManifest,
    response: bytes,
    *,
    challenge: str,
    origin: str,
    real_hil: bool,
    execution: BoundedExecution | None = None,
) -> dict[str, Any]:
    observed = parse_attestation_response(response, manifest, challenge=challenge)
    tool_blocker, observed_tool = _tool_state(manifest)
    if execution is not None:
        observed_tool = execution.post_tool
        tool_blocker = None
    if real_hil and tool_blocker:
        raise AttestationError(f"live attestation tool changed during capture: {tool_blocker}")
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "attestation_id": manifest.attestation_id,
        "node_id": manifest.node_id,
        "manifest_sha256": manifest.manifest_sha256,
        "response_sha256": hashlib.sha256(response).hexdigest(),
        "challenge": challenge,
        "locator": {
            "controller_address": manifest.controller_address,
            "peer_identity_address": manifest.peer_identity_address,
            "credential_reference": manifest.credential_reference,
        },
        "transport_security": {
            "controller_powered": observed.controller_powered,
            "connected": observed.connected,
            "authenticated": observed.authenticated,
            "encrypted": observed.encrypted,
            "bonded": observed.bonded,
        },
        "device": {"hardware_uid": observed.hardware_uid, "boot_epoch": observed.boot_epoch},
        "active_image": {
            "slot": observed.active_slot,
            "confirmed": observed.confirmed,
            "mcuboot_image_sha256": observed.digest,
        },
        "tool": {
            "path": manifest.tool_path,
            "sha256": manifest.tool_sha256,
            "observed_sha256": observed_tool.sha256 if observed_tool else None,
            "hash_verified": tool_blocker is None,
            "descriptor_executed": execution.descriptor_executed if execution else False,
            "pre_execution": execution.pre_tool.evidence() if execution else None,
            "post_execution": execution.post_tool.evidence() if execution else None,
            "protocol": TOOL_PROTOCOL,
        },
        "source_sha256": _source_hashes(),
        "claim": _claim(origin, real_hil),
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    report["report_sha256"] = hashlib.sha256(canonical).hexdigest()
    return report


def build_parser_evidence(
    manifest: AttestationManifest,
    response: bytes,
    *,
    challenge: str,
    origin: str,
) -> dict[str, Any]:
    if origin not in {"injected_test", "replay_file"}:
        raise AttestationError("parser evidence origin must be injected_test or replay_file")
    return _build_evidence(
        manifest, response, challenge=challenge, origin=origin, real_hil=False
    )


def build_dry_plan(manifest: AttestationManifest) -> dict[str, Any]:
    blockers: list[str] = []
    if not CURRENT_FIRMWARE_ENDPOINT_AVAILABLE:
        blockers.append("firmware_endpoint_unavailable")
    tool_blocker, observed_tool = _tool_state(manifest)
    if tool_blocker:
        blockers.append(tool_blocker)
    return {
        "schema": "autorole.ble-smp-attestation-plan.v1",
        "attestation_id": manifest.attestation_id,
        "node_id": manifest.node_id,
        "manifest_sha256": manifest.manifest_sha256,
        "locator": {
            "controller_address": manifest.controller_address,
            "peer_identity_address": manifest.peer_identity_address,
            "credential_reference": manifest.credential_reference,
        },
        "tool": {
            "path": manifest.tool_path,
            "expected_sha256": manifest.tool_sha256,
            "observed_sha256": observed_tool.sha256 if observed_tool else None,
            "protocol": TOOL_PROTOCOL,
        },
        "source_sha256": _source_hashes(),
        "blockers": blockers,
        "ready_for_live_attestation": not blockers,
        "hardware_io_executed": False,
        "claim": {
            "evidence_class": "dry_plan_no_bluetooth_io",
            "fake_or_replay": False,
            "hardware_mutated": False,
            "read_only": True,
            "real_hil": False,
        },
    }


def run_live_attestation(
    manifest: AttestationManifest,
    *,
    popen_factory: PopenFactory | None = None,
    challenge_factory: Callable[[], str] | None = None,
) -> dict[str, Any]:
    if not CURRENT_FIRMWARE_ENDPOINT_AVAILABLE:
        raise AttestationError(
            "current firmware lacks the authenticated read-only attestation endpoint"
        )
    challenge = (challenge_factory or (lambda: secrets.token_hex(32)))()
    _digest(challenge, "generated challenge")
    arguments = [
        "attest",
        "--read-only",
        "--protocol", TOOL_PROTOCOL,
        "--controller", manifest.controller_address,
        "--peer", manifest.peer_identity_address,
        "--credential-ref", manifest.credential_reference,
        "--challenge", challenge,
    ]
    try:
        with open_bound_executable(manifest.tool_path, manifest.tool_sha256) as executable:
            execution = run_bound_json_tool(
                executable,
                arguments,
                timeout_seconds=manifest.timeout_seconds,
                max_stdout_bytes=MAX_JSON_BYTES,
                popen_factory=popen_factory,
            )
    except ProcessBoundaryError as exc:
        raise AttestationError(str(exc)) from exc
    return _build_evidence(
        manifest,
        execution.stdout,
        challenge=challenge,
        origin="live_external_tool" if popen_factory is None else "injected_subprocess",
        real_hil=popen_factory is None,
        execution=execution,
    )


__all__ = [
    "CURRENT_FIRMWARE_ENDPOINT_AVAILABLE",
    "AttestationError",
    "AttestationManifest",
    "AttestationObservation",
    "build_dry_plan",
    "build_parser_evidence",
    "load_attestation_manifest",
    "parse_attestation_response",
    "read_bounded_response",
    "run_live_attestation",
]
