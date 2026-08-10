"""Verifiable firmware/build bindings for PPK2 operator-batch measurements."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Mapping


BUILD_MANIFEST_SCHEMA = "autorole.power-profile-build"
BINDING_SCHEMA = "autorole.power-profile-evidence"
OPERATOR_BATCH_CONTRACT = "operator_batch_v1"
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_SAFE_EVIDENCE_CLASS = "verified_build_manifest"
_UNSAFE_EVIDENCE_CLASSES = {"unbound_capture", "unsafe_exploratory_cli"}


class PowerProfileContractError(ValueError):
    """A build or capture does not prove the claimed power-profile contract."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(value: object, field: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise PowerProfileContractError(f"{field} must contain exactly 64 hexadecimal characters")
    return value.lower()


def _positive_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise PowerProfileContractError(f"{field} must be a positive integer")
    return value


def _contract(value: object) -> str:
    if value != OPERATOR_BATCH_CONTRACT:
        raise PowerProfileContractError(
            f"operator_batch_contract must be {OPERATOR_BATCH_CONTRACT!r}"
        )
    return OPERATOR_BATCH_CONTRACT


def _bound_artifact_file(directory: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise PowerProfileContractError(f"{field} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise PowerProfileContractError(f"{field} must stay inside the artifact directory")
    candidate = directory / relative
    if candidate.is_symlink():
        raise PowerProfileContractError(f"{field} must not be a symlink")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(directory.resolve()):
        raise PowerProfileContractError(f"{field} escapes the artifact directory")
    if not resolved.is_file():
        raise PowerProfileContractError(f"{field} is missing: {resolved}")
    return resolved


def _verified_model_evidence(manifest_path: Path, value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise PowerProfileContractError("model_evidence must be an object")
    expected_keys = {
        "schema",
        "schema_version",
        "resource_report_path",
        "resource_report_sha256",
        "weights_path",
        "weights_sha256",
        "artifact_identity_sha256",
        "checkpoint_sha256",
        "kernel",
        "cmsis_output_tile",
        "cmsis_message_batch",
    }
    if set(value) != expected_keys:
        raise PowerProfileContractError("model_evidence fields are incomplete or unsupported")
    if (
        value.get("schema") != "autorole.power-profile-model-evidence"
        or value.get("schema_version") != 1
    ):
        raise PowerProfileContractError("unsupported power-profile model evidence schema")
    directory = manifest_path.parent.resolve()
    report_path = _bound_artifact_file(
        directory, value.get("resource_report_path"), "resource_report_path"
    )
    weights_path = _bound_artifact_file(
        directory, value.get("weights_path"), "weights_path"
    )
    report_sha = _sha256(value.get("resource_report_sha256"), "resource_report_sha256")
    weights_sha = _sha256(value.get("weights_sha256"), "weights_sha256")
    identity = _sha256(
        value.get("artifact_identity_sha256"), "artifact_identity_sha256"
    )
    checkpoint_sha = _sha256(value.get("checkpoint_sha256"), "checkpoint_sha256")
    if sha256_file(report_path) != report_sha:
        raise PowerProfileContractError("resource report SHA-256 no longer matches")
    if sha256_file(weights_path) != weights_sha:
        raise PowerProfileContractError("weights SHA-256 no longer matches")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PowerProfileContractError("resource report is not valid JSON") from exc
    if not isinstance(report, dict) or report.get("schema") != "autorole.capacity-search":
        raise PowerProfileContractError("resource report schema is unsupported")
    candidates = report.get("candidates")
    if not isinstance(candidates, list):
        raise PowerProfileContractError("resource report candidates must be a list")
    matches = [row for row in candidates if row.get("artifact_identity_sha256") == identity]
    if len(matches) != 1 or not isinstance(matches[0], Mapping):
        raise PowerProfileContractError("resource artifact identity is not unique")
    candidate = matches[0]
    files = candidate.get("artifact_files")
    header = files.get("weights_header") if isinstance(files, Mapping) else None
    if not isinstance(header, Mapping) or header.get("sha256") != weights_sha:
        raise PowerProfileContractError("resource report weights evidence disagrees")
    source = candidate.get("weight_source")
    if (
        not isinstance(source, Mapping)
        or source.get("kind") != "qat_checkpoint"
        or source.get("checkpoint_sha256") != checkpoint_sha
    ):
        raise PowerProfileContractError("resource report QAT checkpoint disagrees")
    deployment = candidate.get("deployment_contract")
    if not isinstance(deployment, Mapping):
        raise PowerProfileContractError("resource deployment contract is missing")
    kernel = value.get("kernel")
    if kernel not in {"scalar_q7", "direct_smlad_q7", "cmsis_s8_s32_tile"}:
        raise PowerProfileContractError("power-profile kernel is unsupported")
    tile_value = value.get("cmsis_output_tile")
    if kernel == "cmsis_s8_s32_tile":
        tile = _positive_int(tile_value, "cmsis_output_tile")
    else:
        if tile_value is not None:
            raise PowerProfileContractError(
                "cmsis_output_tile must be null for non-CMSIS kernels"
            )
        tile = None
    batch = _positive_int(value.get("cmsis_message_batch"), "cmsis_message_batch")
    if (
        deployment.get("kernel") != kernel
        or deployment.get("cmsis_output_tile") != tile
        or deployment.get("cmsis_message_batch") != batch
    ):
        raise PowerProfileContractError("power-profile kernel contract disagrees with resource")
    return dict(value)


def _base_binding(
    *,
    evidence_class: str,
    eligible: bool,
    firmware_sha256: str | None,
    operator_batch_repeats: int | None,
    operator_batch_contract: str | None,
) -> dict[str, object]:
    return {
        "schema": BINDING_SCHEMA,
        "schema_version": 1,
        "evidence_class": evidence_class,
        "calibration_evidence_eligible": eligible,
        "firmware_sha256": firmware_sha256,
        "hex_sha256": None,
        "hex_path": None,
        "build_manifest_path": None,
        "build_manifest_sha256": None,
        "operator_batch_contract": operator_batch_contract,
        "operator_batch_repeats": operator_batch_repeats,
        "gpio_markers_enabled": None,
        "uart_markers_enabled": None,
        "logging_enabled": None,
    }


def unbound_power_profile_binding() -> dict[str, object]:
    """Describe a capture that has no firmware/profile identity evidence."""
    return _base_binding(
        evidence_class="unbound_capture",
        eligible=False,
        firmware_sha256=None,
        operator_batch_repeats=None,
        operator_batch_contract=None,
    )


def exploratory_power_profile_binding(
    firmware_sha256: str | None,
    operator_batch_repeats: int | None = None,
    operator_batch_contract: str = OPERATOR_BATCH_CONTRACT,
) -> dict[str, object]:
    """Bind legacy CLI declarations while making their non-evidence status explicit."""
    firmware = _sha256(firmware_sha256, "firmware_sha256", optional=True)
    repeats = (
        _positive_int(operator_batch_repeats, "operator_batch_repeats")
        if operator_batch_repeats is not None
        else None
    )
    contract = _contract(operator_batch_contract) if repeats is not None else None
    return _base_binding(
        evidence_class="unsafe_exploratory_cli",
        eligible=False,
        firmware_sha256=firmware,
        operator_batch_repeats=repeats,
        operator_batch_contract=contract,
    )


def load_power_profile_build_manifest(path: str | Path) -> dict[str, object]:
    """Load a build manifest and verify the referenced HEX before returning evidence."""
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise PowerProfileContractError(f"power-profile build manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PowerProfileContractError("power-profile build manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PowerProfileContractError("power-profile build manifest must be a JSON object")
    schema_version = payload.get("schema_version")
    if payload.get("schema") != BUILD_MANIFEST_SCHEMA or schema_version not in {1, 2}:
        raise PowerProfileContractError("unsupported power-profile build manifest schema")

    hex_name = payload.get("hex_path")
    if not isinstance(hex_name, str) or not hex_name.strip():
        raise PowerProfileContractError("hex_path must be a non-empty string")
    hex_path = Path(hex_name)
    if not hex_path.is_absolute():
        hex_path = manifest_path.parent / hex_path
    hex_path = hex_path.resolve()
    if not hex_path.is_file():
        raise PowerProfileContractError(f"power-profile HEX is missing: {hex_path}")

    hex_sha = _sha256(payload.get("hex_sha256"), "hex_sha256")
    firmware_sha = _sha256(payload.get("firmware_sha256"), "firmware_sha256")
    if firmware_sha != hex_sha:
        raise PowerProfileContractError("firmware_sha256 must identify the same HEX artifact")
    actual_hex_sha = sha256_file(hex_path)
    if actual_hex_sha != hex_sha:
        raise PowerProfileContractError(
            "power-profile HEX SHA-256 does not match its build manifest"
        )

    repeats = _positive_int(
        payload.get("operator_batch_repeats"), "operator_batch_repeats"
    )
    contract = _contract(payload.get("operator_batch_contract"))
    required_modes = {
        "gpio_markers_enabled": True,
        "uart_markers_enabled": False,
        "logging_enabled": False,
    }
    for field, expected in required_modes.items():
        if payload.get(field) is not expected:
            raise PowerProfileContractError(
                f"{field} must be {str(expected).lower()} for calibration evidence"
            )

    binding = {
        "schema": BINDING_SCHEMA,
        "schema_version": 1,
        "evidence_class": _SAFE_EVIDENCE_CLASS,
        "calibration_evidence_eligible": True,
        "firmware_sha256": firmware_sha,
        "hex_sha256": hex_sha,
        "hex_path": str(hex_path),
        "build_manifest_path": str(manifest_path),
        "build_manifest_sha256": sha256_file(manifest_path),
        "operator_batch_contract": contract,
        "operator_batch_repeats": repeats,
        **required_modes,
    }
    if schema_version == 2:
        binding["model_evidence"] = _verified_model_evidence(
            manifest_path, payload.get("model_evidence")
        )
    return binding


def validate_power_profile_binding(
    value: Mapping[str, object] | None,
    *,
    verify_files: bool = True,
) -> dict[str, object]:
    """Canonicalize capture evidence and optionally re-verify its build artifact."""
    if value is None:
        return unbound_power_profile_binding()
    if not isinstance(value, Mapping):
        raise PowerProfileContractError("power_profile evidence must be an object")
    if value.get("schema") != BINDING_SCHEMA or value.get("schema_version") != 1:
        raise PowerProfileContractError("unsupported capture power-profile evidence schema")
    evidence_class = value.get("evidence_class")
    eligible = value.get("calibration_evidence_eligible")

    if evidence_class == _SAFE_EVIDENCE_CLASS:
        if eligible is not True:
            raise PowerProfileContractError("verified build evidence must be calibration eligible")
        manifest_path = value.get("build_manifest_path")
        if not isinstance(manifest_path, str) or not manifest_path:
            raise PowerProfileContractError("verified evidence is missing build_manifest_path")
        expected_manifest_sha = _sha256(
            value.get("build_manifest_sha256"), "build_manifest_sha256"
        )
        if verify_files:
            if sha256_file(manifest_path) != expected_manifest_sha:
                raise PowerProfileContractError("bound build manifest SHA-256 no longer matches")
            verified = load_power_profile_build_manifest(manifest_path)
            if dict(value) != verified:
                raise PowerProfileContractError(
                    "capture power-profile evidence does not match the verified build manifest"
                )
            return verified
        firmware = _sha256(value.get("firmware_sha256"), "firmware_sha256")
        hex_sha = _sha256(value.get("hex_sha256"), "hex_sha256")
        if firmware != hex_sha:
            raise PowerProfileContractError("capture firmware and HEX SHA-256 values differ")
        _contract(value.get("operator_batch_contract"))
        _positive_int(value.get("operator_batch_repeats"), "operator_batch_repeats")
        for field, expected in (
            ("gpio_markers_enabled", True),
            ("uart_markers_enabled", False),
            ("logging_enabled", False),
        ):
            if value.get(field) is not expected:
                raise PowerProfileContractError(f"capture evidence has unsafe {field}")
        return dict(value)

    if evidence_class not in _UNSAFE_EVIDENCE_CLASSES or eligible is not False:
        raise PowerProfileContractError("unverified power-profile evidence must be fail-closed")
    firmware = _sha256(value.get("firmware_sha256"), "firmware_sha256", optional=True)
    repeats_value = value.get("operator_batch_repeats")
    repeats = (
        _positive_int(repeats_value, "operator_batch_repeats")
        if repeats_value is not None
        else None
    )
    contract = _contract(value.get("operator_batch_contract")) if repeats is not None else None
    expected = _base_binding(
        evidence_class=str(evidence_class),
        eligible=False,
        firmware_sha256=firmware,
        operator_batch_repeats=repeats,
        operator_batch_contract=contract,
    )
    if dict(value) != expected:
        raise PowerProfileContractError("unverified power-profile evidence has unsupported fields")
    return expected


__all__ = [
    "BINDING_SCHEMA",
    "BUILD_MANIFEST_SCHEMA",
    "OPERATOR_BATCH_CONTRACT",
    "PowerProfileContractError",
    "exploratory_power_profile_binding",
    "load_power_profile_build_manifest",
    "sha256_file",
    "unbound_power_profile_binding",
    "validate_power_profile_binding",
]
