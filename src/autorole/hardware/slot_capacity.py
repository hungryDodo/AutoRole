"""Fail-closed, read-only firmware capacity auditing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, Mapping

from intelhex import IntelHex

from autorole.hardware.firmware_report import analyze_firmware
from autorole.hardware.flash_layout import (
    FlashLayout,
    OTA_PROFILE,
    Region,
    SINGLE_PROFILE,
    dotconfig,
    inspect_zephyr_layout,
    integer,
    sysbuild_domains,
)
from autorole.utils.provenance import file_evidence


REPORT_SCHEMA = "autorole.slot-capacity-audit.v1"
MCUBOOT_V1_MAGIC = bytes.fromhex("3db8f396")
MCUBOOT_HEADER_FORMAT = "<IIHHIIBBHII"
MCUBOOT_HEADER_BYTES = struct.calcsize(MCUBOOT_HEADER_FORMAT)
MCUBOOT_TLV_INFO_MAGIC = 0x6907
MCUBOOT_PROTECTED_TLV_INFO_MAGIC = 0x6908
MCUBOOT_SHA256_TLV = 0x10
MCUBOOT_SIGNATURE_TLVS = frozenset(range(0x20, 0x30))


@dataclass(frozen=True)
class FirmwareEvidence:
    profile: str | None
    linked_flash_bytes: int | None
    hex_path: Path | None
    hex_segments: tuple[tuple[int, int], ...]
    mcuboot_header_magic: bool | None
    evidence: Mapping[str, Any]
    signing_key_class: str = "unknown"
    bootloader: Mapping[str, Any] | None = None
    mcuboot_header: Mapping[str, Any] | None = None
    mcuboot_tlv: Mapping[str, Any] | None = None
    mcuboot_image_structure_valid: bool | None = None


def _range_is_populated(
    segments: tuple[tuple[int, int], ...], start: int, end: int
) -> bool:
    cursor = start
    for segment_start, segment_end in segments:
        if segment_end <= cursor:
            continue
        if segment_start > cursor:
            return False
        cursor = max(cursor, segment_end)
        if cursor >= end:
            return True
    return cursor >= end


def _mcuboot_structure(
    image: IntelHex, segments: tuple[tuple[int, int], ...], magic: bool
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
    if not magic:
        return None, None, False
    first = segments[0][0]
    if not _range_is_populated(segments, first, first + MCUBOOT_HEADER_BYTES):
        return None, None, False
    fields = struct.unpack(
        MCUBOOT_HEADER_FORMAT,
        image.tobinarray(start=first, size=MCUBOOT_HEADER_BYTES).tobytes(),
    )
    (
        header_magic,
        load_address,
        header_size,
        protected_tlv_size,
        image_size,
        flags,
        version_major,
        version_minor,
        version_revision,
        version_build,
        _padding,
    ) = fields
    header = {
        "magic": header_magic,
        "load_address": load_address,
        "header_size_bytes": header_size,
        "protected_tlv_size_bytes": protected_tlv_size,
        "image_size_bytes": image_size,
        "flags": flags,
        "version": {
            "major": version_major,
            "minor": version_minor,
            "revision": version_revision,
            "build": version_build,
        },
    }
    if header_size < MCUBOOT_HEADER_BYTES or image_size <= 0:
        return header, None, False
    image_end = first + header_size + image_size
    if not _range_is_populated(segments, first, image_end):
        return header, None, False
    tlv_start = image_end
    protected = None
    if protected_tlv_size:
        protected_end = tlv_start + protected_tlv_size
        if protected_tlv_size < 4 or not _range_is_populated(
            segments, tlv_start, protected_end
        ):
            return header, None, False
        protected_magic, protected_total = struct.unpack(
            "<HH", image.tobinarray(start=tlv_start, size=4).tobytes()
        )
        protected = {
            "magic": protected_magic,
            "total_bytes": protected_total,
        }
        if (
            protected_magic != MCUBOOT_PROTECTED_TLV_INFO_MAGIC
            or protected_total != protected_tlv_size
        ):
            return header, {"protected": protected}, False
        tlv_start = protected_end
    if not _range_is_populated(segments, tlv_start, tlv_start + 4):
        return header, {"protected": protected}, False
    tlv_magic, tlv_total = struct.unpack(
        "<HH", image.tobinarray(start=tlv_start, size=4).tobytes()
    )
    tlv_end = tlv_start + tlv_total
    tlv = {
        "offset": tlv_start,
        "magic": tlv_magic,
        "total_bytes": tlv_total,
        "entry_types": [],
        "protected": protected,
    }
    if (
        tlv_magic != MCUBOOT_TLV_INFO_MAGIC
        or tlv_total < 4
        or not _range_is_populated(segments, tlv_start, tlv_end)
    ):
        return header, tlv, False
    cursor = tlv_start + 4
    entry_types: list[int] = []
    while cursor < tlv_end:
        if cursor + 4 > tlv_end:
            return header, tlv, False
        entry_type, _pad, length = struct.unpack(
            "<BBH", image.tobinarray(start=cursor, size=4).tobytes()
        )
        cursor += 4
        if cursor + length > tlv_end:
            return header, tlv, False
        entry_types.append(entry_type)
        cursor += length
    tlv["entry_types"] = entry_types
    exact_end = tlv_end == segments[-1][1]
    signed = MCUBOOT_SHA256_TLV in entry_types and any(
        entry in MCUBOOT_SIGNATURE_TLVS for entry in entry_types
    )
    return header, tlv, bool(cursor == tlv_end and exact_end and signed)


def _inspect_hex(path: Path) -> tuple[tuple[tuple[int, int], ...], bool, dict[str, Any]]:
    try:
        image = IntelHex(str(path))
        segments = tuple((int(start), int(end)) for start, end in image.segments())
    except Exception as exc:
        raise ValueError(f"invalid Intel HEX: {path}") from exc
    if not segments:
        raise ValueError(f"Intel HEX has no data: {path}")
    first = segments[0][0]
    magic = image.tobinarray(start=first, size=4).tobytes() == MCUBOOT_V1_MAGIC
    header, tlv, structure_valid = _mcuboot_structure(image, segments, magic)
    evidence = file_evidence(path, purpose="firmware_intel_hex")
    evidence.update(
        {
            "segments": [
                {"start": start, "end_exclusive": end, "bytes": end - start}
                for start, end in segments
            ],
            "populated_bytes": sum(end - start for start, end in segments),
            "address_span_bytes": segments[-1][1] - segments[0][0],
            "mcuboot_v1_header_magic": magic,
            "mcuboot_header": header,
            "mcuboot_tlv": tlv,
            "mcuboot_image_structure_valid": structure_valid,
            "cryptographic_signature_verified": False,
        }
    )
    return segments, magic, evidence


def inspect_hex_firmware(
    hex_path: str | Path | None,
    *,
    profile: str | None,
    linked_flash_bytes: int | None,
) -> FirmwareEvidence:
    if profile not in {None, SINGLE_PROFILE, OTA_PROFILE}:
        raise ValueError(f"unsupported firmware profile: {profile!r}")
    if linked_flash_bytes is not None:
        linked_flash_bytes = integer(linked_flash_bytes, "linked_flash_bytes", positive=True)
    if hex_path is None:
        return FirmwareEvidence(profile, linked_flash_bytes, None, (), None, {})
    source = Path(hex_path).resolve()
    segments, magic, evidence = _inspect_hex(source)
    return FirmwareEvidence(
        profile,
        linked_flash_bytes,
        source,
        segments,
        magic,
        evidence,
        mcuboot_header=evidence["mcuboot_header"],
        mcuboot_tlv=evidence["mcuboot_tlv"],
        mcuboot_image_structure_valid=evidence["mcuboot_image_structure_valid"],
    )


def _classify_key(config: Mapping[str, Any]) -> str:
    value = str(config.get("CONFIG_MCUBOOT_SIGNATURE_KEY_FILE", ""))
    if value.endswith("/bootloader/mcuboot/root-rsa-2048.pem"):
        return "mcuboot_bundled_test_key"
    return "configured_unverified" if value else "not_configured"


def inspect_zephyr_build(
    build_dir: str | Path,
) -> tuple[FirmwareEvidence, FlashLayout, dict[str, Any]]:
    build_path = Path(build_dir)
    root, app, mcuboot = sysbuild_domains(build_path)
    layout, layout_evidence = inspect_zephyr_layout(build_path)
    config = dotconfig(app / "zephyr/.config")
    is_ota = config.get("CONFIG_BOOTLOADER_MCUBOOT") is True
    if is_ota and mcuboot is None:
        raise ValueError("MCUboot sysbuild domain missing for OTA build")
    report = analyze_firmware(app, flash_capacity=layout.physical_flash.size_bytes)
    hex_path = app / ("zephyr/zephyr.signed.hex" if is_ota else "zephyr/zephyr.hex")
    segments, magic, hex_evidence = _inspect_hex(hex_path)
    boot_evidence = None
    if mcuboot is not None:
        boot_report = analyze_firmware(mcuboot, flash_capacity=layout.physical_flash.size_bytes)
        boot_segments, _, boot_hex = _inspect_hex(mcuboot / "zephyr/zephyr.hex")
        boot_evidence = {
            "linked_flash_bytes": boot_report["flash"]["used_bytes"],
            "elf": file_evidence(
                mcuboot / "zephyr/zephyr.elf",
                purpose="bootloader_elf_section_diagnostics",
            ),
            "hex": boot_hex,
            "segments": boot_segments,
        }
    evidence = dict(layout_evidence)
    evidence.update(
        {
            "elf": file_evidence(app / "zephyr/zephyr.elf", purpose="application_elf"),
            "hex": hex_evidence,
        }
    )
    firmware = FirmwareEvidence(
        OTA_PROFILE if is_ota else SINGLE_PROFILE,
        report["flash"]["used_bytes"],
        hex_path,
        segments,
        magic,
        evidence,
        _classify_key(config),
        boot_evidence,
        hex_evidence["mcuboot_header"],
        hex_evidence["mcuboot_tlv"],
        hex_evidence["mcuboot_image_structure_valid"],
    )
    return firmware, layout, evidence


def _evaluate(
    profile: str,
    region: Region,
    reserved: int,
    margin: int,
    firmware: FirmwareEvidence,
    *,
    require_magic: bool,
    expected_header_bytes: int | None = None,
) -> dict[str, Any]:
    usable = region.size_bytes - reserved
    if margin >= usable:
        raise ValueError(f"release margin leaves no capacity for {profile}")
    budget = usable - margin
    allowed_end = region.offset + budget
    linked_fit = (
        None
        if firmware.linked_flash_bytes is None
        else firmware.linked_flash_bytes <= budget
    )
    hex_fit = None
    origin_matches = None
    required_span = firmware.linked_flash_bytes or 0
    if firmware.hex_segments:
        origin_matches = firmware.hex_segments[0][0] == region.offset
        hex_fit = origin_matches and all(
            start >= region.offset and end <= allowed_end
            for start, end in firmware.hex_segments
        )
        required_span = max(required_span, firmware.hex_segments[-1][1] - region.offset)
    profile_matches = firmware.profile == profile if firmware.profile is not None else None
    blockers = []
    if linked_fit is False:
        blockers.append("linked_flash_exceeds_release_budget")
    if not firmware.hex_segments:
        blockers.append("hex_address_evidence_missing")
    elif not origin_matches:
        blockers.append("hex_origin_does_not_match_application_region")
    elif hex_fit is False:
        blockers.append("hex_crosses_release_budget_boundary")
    if profile_matches is None:
        blockers.append("firmware_profile_unknown")
    elif profile_matches is False:
        blockers.append("firmware_profile_mismatch")
    if require_magic and firmware.mcuboot_header_magic is not True:
        blockers.append("mcuboot_signed_image_header_missing")
    elif require_magic and firmware.mcuboot_image_structure_valid is not True:
        blockers.append("mcuboot_image_structure_invalid")
    elif require_magic and expected_header_bytes is not None:
        observed_header = (
            int(firmware.mcuboot_header["header_size_bytes"])
            if firmware.mcuboot_header is not None
            else None
        )
        if observed_header != expected_header_bytes:
            blockers.append("mcuboot_header_size_mismatch")
    capacity_fit = linked_fit is not False and hex_fit is not False and bool(
        firmware.linked_flash_bytes or firmware.hex_segments
    )
    return {
        "region": region.as_dict(),
        "metadata_reserved_bytes": reserved,
        "release_margin_bytes": margin,
        "usable_before_margin_bytes": usable,
        "release_budget_bytes": budget,
        "observed_required_span_bytes": required_span or None,
        "release_headroom_bytes": budget - required_span if required_span else None,
        "linked_flash_fit": linked_fit,
        "hex_address_fit": hex_fit,
        "profile_matches": profile_matches,
        "capacity_fit": capacity_fit,
        "application_slot_capacity_accepted": not blockers,
        "capacity_and_layout_accepted": not blockers,
        "blockers": blockers,
    }


def audit_slot_capacity(
    layout: FlashLayout,
    firmware: FirmwareEvidence,
    *,
    release_margin_bytes: int,
    layout_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    margin = integer(release_margin_bytes, "release_margin_bytes", positive=True)
    single = _evaluate(
        SINGLE_PROFILE,
        layout.single_application,
        0,
        margin,
        firmware,
        require_magic=False,
    )
    if layout.has_dual_slot:
        assert layout.primary is not None
        assert layout.metadata_reserved_bytes_per_slot is not None
        ota = _evaluate(
            OTA_PROFILE,
            layout.primary,
            layout.metadata_reserved_bytes_per_slot,
            margin,
            firmware,
            require_magic=True,
            expected_header_bytes=layout.image_header_bytes,
        )
    else:
        ota = {
            "capacity_and_layout_accepted": False,
            "capacity_fit": False,
            "blockers": ["dual_slot_layout_evidence_missing"],
        }
    bootloader_fit = None
    bootloader_headroom = None
    bootloader_used = None
    bootloader_span = None
    bootloader_origin_matches = None
    if layout.bootloader is not None and firmware.bootloader is not None:
        linked = firmware.bootloader.get("linked_flash_bytes")
        segments = tuple(firmware.bootloader.get("segments", ()))
        bootloader_used = int(linked) if linked is not None else None
        if segments:
            bootloader_origin_matches = segments[0][0] == layout.bootloader.offset
            address_fit = all(
                start >= layout.bootloader.offset and end <= layout.bootloader.end
                for start, end in segments
            )
            address_span = segments[-1][1] - layout.bootloader.offset
        else:
            address_fit = False
            address_span = 0
        bootloader_span = max(bootloader_used or 0, address_span)
        bootloader_fit = bool(
            bootloader_used is not None
            and segments
            and bootloader_origin_matches
            and address_fit
            and bootloader_span <= layout.bootloader.size_bytes
        )
        bootloader_headroom = layout.bootloader.size_bytes - bootloader_span
    if layout.has_dual_slot:
        if firmware.bootloader is None:
            ota["blockers"].append("bootloader_evidence_missing")
        elif bootloader_fit is not True:
            if bootloader_origin_matches is False:
                ota["blockers"].append("bootloader_origin_does_not_match_partition")
            if bootloader_span is not None and bootloader_span > layout.bootloader.size_bytes:
                ota["blockers"].append("bootloader_exceeds_partition")
            if bootloader_fit is False and not any(
                blocker.startswith("bootloader_") for blocker in ota["blockers"]
            ):
                ota["blockers"].append("bootloader_evidence_incomplete")
        ota["capacity_and_layout_accepted"] = not ota["blockers"]
    selected = (
        single
        if firmware.profile == SINGLE_PROFILE
        else ota if firmware.profile == OTA_PROFILE else None
    )
    return {
        "schema": REPORT_SCHEMA,
        "execution_mode": "read_only_no_flash_no_ota",
        "claim_scope": "static_capacity_and_address_layout_only",
        "layout": {
            "layout_id": layout.layout_id,
            "board_target": layout.board_target,
            "physical_flash": layout.physical_flash.as_dict(),
            "bootloader": layout.bootloader.as_dict() if layout.bootloader else None,
            "primary": layout.primary.as_dict() if layout.primary else None,
            "secondary": layout.secondary.as_dict() if layout.secondary else None,
            "storage": layout.storage.as_dict() if layout.storage else None,
            "metadata_reserved_bytes_per_slot": layout.metadata_reserved_bytes_per_slot,
            "image_header_bytes": layout.image_header_bytes,
            "evidence": dict(layout_evidence or {}),
        },
        "firmware": {
            "profile": firmware.profile,
            "linked_flash_bytes": firmware.linked_flash_bytes,
            "hex_path": str(firmware.hex_path) if firmware.hex_path else None,
            "mcuboot_v1_header_magic": firmware.mcuboot_header_magic,
            "mcuboot_image_structure_valid": firmware.mcuboot_image_structure_valid,
            "mcuboot_header": (
                dict(firmware.mcuboot_header) if firmware.mcuboot_header else None
            ),
            "mcuboot_tlv": dict(firmware.mcuboot_tlv) if firmware.mcuboot_tlv else None,
            "signing_key_class": firmware.signing_key_class,
            "cryptographic_signature_verified": False,
            "evidence": dict(firmware.evidence),
        },
        "profiles": {SINGLE_PROFILE: single, OTA_PROFILE: ota},
        "bootloader": {
            "evidence_present": firmware.bootloader is not None,
            "partition_size_bytes": (
                layout.bootloader.size_bytes if layout.bootloader is not None else None
            ),
            "linked_flash_bytes": bootloader_used,
            "required_span_bytes": bootloader_span,
            "origin_matches": bootloader_origin_matches,
            "fits_partition": bootloader_fit,
            "headroom_bytes": bootloader_headroom,
            "evidence": (
                dict(firmware.bootloader) if firmware.bootloader is not None else None
            ),
        },
        "selected_profile_capacity_accepted": (
            bool(selected["capacity_and_layout_accepted"]) if selected else False
        ),
        "deployment_ready": False,
        "deployment_blockers": [
            "runtime_boot_upload_confirm_rollback_and_power_not_audited",
            "production_signature_and_authorization_not_verified",
        ],
    }


__all__ = [
    "FirmwareEvidence",
    "REPORT_SCHEMA",
    "audit_slot_capacity",
    "inspect_hex_firmware",
    "inspect_zephyr_build",
]
