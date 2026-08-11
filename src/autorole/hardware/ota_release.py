"""Read-only, fail-closed validation of an MCUboot release bundle."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from typing import Any

from intelhex import IntelHex

from autorole.hardware.flash_layout import OTA_PROFILE, load_layout_manifest
from autorole.hardware.slot_capacity import (
    MCUBOOT_SHA256_TLV,
    MCUBOOT_SIGNATURE_TLVS,
    audit_slot_capacity,
    inspect_hex_firmware,
)


SCHEMA = "autorole.ota-release-report.v1"
METADATA_SCHEMA = "autorole.ota-release.v1"
MCUBOOT_HEADER_FORMAT = "<IIHHIIBBHII"
TEST_KEY_IDS = frozenset({"mcuboot_bundled_test_key"})
SIGNATURE_LENGTHS = {0x20: ("RSA-2048", 256), 0x22: ("ECDSA-P256", 64)}
_METADATA_KEYS = {"schema", "artifact", "version", "signing", "diagnostic"}
_ARTIFACT_KEYS = {"path", "sha256", "size_bytes"}
_VERSION_KEYS = {"major", "minor", "revision", "build"}
_SIGNING_KEYS = {"key_id", "algorithm", "rotation"}


def _regular(path: str | Path, label: str) -> Path:
    candidate = Path(path)
    info = candidate.stat()
    if candidate.is_symlink() or not candidate.is_file() or not os.path.isfile(candidate):
        raise ValueError(f"{label} must be a regular non-symlink file")
    if info.st_nlink != 1:
        raise ValueError(f"{label} hardlinks are not accepted")
    return candidate.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json(path: Path) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate metadata key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid release metadata: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("release metadata must be a JSON object")
    return value


def _object(value: Any, required: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"{label} has strict required fields {sorted(required)}")
    return value


def _version(value: Any, field: str) -> tuple[int, int, int, int]:
    value = _object(value, _VERSION_KEYS, field)
    result: list[int] = []
    for key in ("major", "minor", "revision", "build"):
        item = value[key]
        if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 0xFFFFFFFF:
            raise ValueError(f"{field}.{key} must be an unsigned 32-bit integer")
        result.append(item)
    return tuple(result)  # type: ignore[return-value]


def _check_tlvs(artifact: Path, firmware: Any) -> tuple[str | None, str | None]:
    """Check exact digest/signature lengths and map MCUboot signature type to algorithm."""
    if not firmware.mcuboot_image_structure_valid or not firmware.mcuboot_tlv:
        return None, "mcuboot_tlv_invalid"
    image = IntelHex(str(artifact))
    tlv = firmware.mcuboot_tlv
    header = firmware.mcuboot_header
    if header and int(header["protected_tlv_size_bytes"]):
        first = int(firmware.hex_segments[0][0])
        protected_start = first + int(header["header_size_bytes"]) + int(header["image_size_bytes"])
        protected_end = protected_start + int(header["protected_tlv_size_bytes"])
        if protected_end > int(tlv["offset"]):
            return None, "mcuboot_protected_tlv_range_invalid"
        if protected_start + 4 > protected_end:
            return None, "mcuboot_protected_tlv_truncated"
        protected_magic, protected_total = struct.unpack(
            "<HH", image.tobinarray(start=protected_start, size=4).tobytes()
        )
        if protected_magic != 0x6908 or protected_total != protected_end - protected_start:
            return None, "mcuboot_protected_tlv_header_invalid"
        protected_cursor = protected_start + 4
        while protected_cursor < protected_end:
            if protected_cursor + 4 > protected_end:
                return None, "mcuboot_protected_tlv_entry_truncated"
            _entry_type, _pad, length = struct.unpack(
                "<BBH", image.tobinarray(start=protected_cursor, size=4).tobytes()
            )
            protected_cursor += 4
            if protected_cursor + length > protected_end:
                return None, "mcuboot_protected_tlv_entry_length_invalid"
            protected_cursor += length
        if protected_cursor != protected_end:
            return None, "mcuboot_protected_tlv_length_invalid"
    cursor = int(tlv["offset"]) + 4
    end = int(tlv["offset"]) + int(tlv["total_bytes"])
    found_sha = False
    algorithm: str | None = None
    signature_count = 0
    while cursor < end:
        if cursor + 4 > end:
            return None, "mcuboot_tlv_entry_truncated"
        entry_type, _pad, length = struct.unpack("<BBH", image.tobinarray(start=cursor, size=4).tobytes())
        cursor += 4
        if cursor + length > end:
            return None, "mcuboot_tlv_entry_length_invalid"
        if entry_type == MCUBOOT_SHA256_TLV:
            if length != 32:
                return None, "mcuboot_sha256_length_invalid"
            found_sha = True
        elif entry_type in MCUBOOT_SIGNATURE_TLVS:
            signature_count += 1
            if signature_count > 1:
                return None, "mcuboot_multiple_signatures"
            if entry_type not in SIGNATURE_LENGTHS:
                return None, "mcuboot_signature_type_unsupported"
            algorithm, expected = SIGNATURE_LENGTHS[entry_type]
            if length != expected:
                return None, "mcuboot_signature_length_invalid"
        cursor += length
    if cursor != end or not found_sha or algorithm is None:
        return None, "mcuboot_signature_tlv_missing"
    return algorithm, None


def validate_ota_release(
    artifact_path: str | Path,
    metadata_path: str | Path,
    *,
    layout_manifest: str | Path,
    release_margin_bytes: int = 32 * 1024,
    current_version: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Validate an artifact and metadata without flashing, network, or signature trust."""
    if isinstance(release_margin_bytes, bool) or not isinstance(release_margin_bytes, int):
        raise ValueError("release margin must be an integer")
    if release_margin_bytes < 32 * 1024:
        raise ValueError("release margin cannot be lowered below frozen 32768 bytes")
    artifact = _regular(artifact_path, "artifact")
    metadata_file = _regular(metadata_path, "metadata")
    layout_file = _regular(layout_manifest, "layout manifest")
    metadata = _strict_json(metadata_file)
    if set(metadata) != _METADATA_KEYS or metadata.get("schema") != METADATA_SCHEMA:
        raise ValueError("unsupported OTA release metadata schema or fields")
    artifact_meta = _object(metadata["artifact"], _ARTIFACT_KEYS, "artifact metadata")
    signing = _object(metadata["signing"], _SIGNING_KEYS, "signing metadata")
    declared_path = artifact_meta["path"]
    if not isinstance(declared_path, str) or Path(declared_path).name != declared_path:
        raise ValueError("artifact path must be a basename without traversal")
    blockers: list[str] = []
    if artifact.name != declared_path:
        blockers.append("artifact_path_mismatch")
    actual_sha = _sha256(artifact)
    actual_size = artifact.stat().st_size
    if artifact_meta["sha256"] != actual_sha:
        blockers.append("artifact_sha256_mismatch")
    if isinstance(artifact_meta["size_bytes"], bool) or not isinstance(artifact_meta["size_bytes"], int):
        blockers.append("artifact_size_invalid")
    elif artifact_meta["size_bytes"] != actual_size:
        blockers.append("artifact_size_mismatch")

    requested_version = _version(metadata["version"], "version")
    current = None
    if current_version is not None:
        if len(current_version) != 4 or any(
            isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 0xFFFFFFFF
            for item in current_version
        ):
            raise ValueError("current_version must contain four unsigned 32-bit integers")
        current = tuple(current_version)
    if current is not None and requested_version <= current:
        blockers.append("version_not_monotonic")
    key_id = signing["key_id"]
    algorithm = signing["algorithm"]
    rotation = signing["rotation"]
    signing_types_valid = all(isinstance(item, str) and bool(item) for item in (key_id, algorithm, rotation))
    if not signing_types_valid:
        blockers.append("signing_metadata_incomplete")
    if isinstance(key_id, str) and key_id in TEST_KEY_IDS:
        blockers.append("test_or_dev_signing_key")
    # No trusted production registry is present in this repository.
    blockers.append("trusted_signing_key_registry_missing")
    # MCUboot's generic signature TLV carries no key identifier. Metadata cannot
    # bind a key identity without a trusted registry or embedded key hash.
    blockers.append("artifact_signing_key_identity_unbound")

    firmware = inspect_hex_firmware(artifact, profile=OTA_PROFILE, linked_flash_bytes=None)
    header_version = None
    if firmware.mcuboot_header:
        header_version = tuple(firmware.mcuboot_header["version"].values())
        if header_version != requested_version:
            blockers.append("metadata_header_version_mismatch")
    observed_algorithm, tlv_error = _check_tlvs(artifact, firmware)
    if tlv_error:
        blockers.append(tlv_error)
    elif not isinstance(algorithm, str) or observed_algorithm != algorithm:
        blockers.append("signing_algorithm_mismatch")
    layout, layout_evidence = load_layout_manifest(layout_file)
    capacity = audit_slot_capacity(layout, firmware, release_margin_bytes=release_margin_bytes, layout_evidence={"manifest": layout_evidence})
    ota = capacity["profiles"][OTA_PROFILE]
    blockers.extend(str(item) for item in ota["blockers"] if item not in blockers)
    blockers.append("production_signature_not_cryptographically_verified")
    diagnostic = metadata["diagnostic"]
    if not isinstance(diagnostic, bool):
        raise ValueError("diagnostic must be boolean")
    static_failures = set(blockers).difference(
        {
            "production_signature_not_cryptographically_verified",
            "trusted_signing_key_registry_missing",
            "artifact_signing_key_identity_unbound",
            # A raw application bundle can be inspected diagnostically without a
            # separately supplied MCUboot ELF; deployment still requires it.
            "bootloader_evidence_missing",
        }
    )
    static_accepted = not static_failures
    report = {
        "schema": SCHEMA,
        "execution_mode": "read_only_no_flash_no_ota",
        "claim_scope": "static_image_structure_and_untrusted_metadata_only",
        "artifact": {"path": str(artifact), "sha256": actual_sha, "file_size_bytes": actual_size, "hex_segments": firmware.evidence.get("segments")},
        "metadata_sha256": _sha256(metadata_file),
        "metadata_path": str(metadata_file),
        "layout_manifest_sha256": _sha256(layout_file),
        "current_version": current,
        "version": {key: requested_version[index] for index, key in enumerate(("major", "minor", "revision", "build"))},
        "header_version": header_version,
        "signing": {"key_id": key_id, "algorithm": algorithm, "rotation": rotation, "trusted_registry": False, "key_identity_bound": False},
        "diagnostic": diagnostic,
        "capacity": capacity,
        "blockers": sorted(set(blockers)),
        "static_bundle_accepted": static_accepted,
        "status": "static_bundle_accepted" if static_accepted else "rejected",
        "deployment_ready": False,
        "hardware_mutated": False,
    }
    return report


__all__ = ["SCHEMA", "validate_ota_release"]
