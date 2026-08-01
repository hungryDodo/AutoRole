from __future__ import annotations

import json
from pathlib import Path
import subprocess
import struct
import sys

from intelhex import IntelHex
import pytest

from autorole.hardware.flash_layout import (
    OTA_PROFILE,
    SINGLE_PROFILE,
    load_layout_manifest,
    sysbuild_domains,
)
from autorole.hardware.slot_capacity import (
    FirmwareEvidence,
    audit_slot_capacity,
    inspect_hex_firmware,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/hardware/nrf52840dk_flash_layout.json"
CLI = ROOT / "scripts/hardware/audit_slot_capacity.py"
MARGIN = 32 * 1024


def _hex(
    path: Path,
    *,
    offset: int,
    size: int,
    mcuboot: bool = False,
    magic_only: bool = False,
) -> Path:
    payload = bytearray((index % 251 for index in range(size)))
    if mcuboot:
        header_size = 512
        tlv_size = 48
        image_size = size - header_size - tlv_size
        assert image_size > 0
        payload[:32] = struct.pack(
            "<IIHHIIBBHII",
            0x96F3B83D,
            0,
            header_size,
            0,
            image_size,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        tlv = header_size + image_size
        payload[tlv : tlv + 4] = struct.pack("<HH", 0x6907, tlv_size)
        payload[tlv + 4 : tlv + 8] = struct.pack("<BBH", 0x10, 0, 32)
        payload[tlv + 40 : tlv + 44] = struct.pack("<BBH", 0x20, 0, 4)
    elif magic_only:
        payload[:4] = bytes.fromhex("3db8f396")
    image = IntelHex()
    image.frombytes(payload, offset=offset)
    image.write_hex_file(str(path))
    return path


def _audit(path: Path | None, profile: str | None, linked: int | None = None):
    layout, manifest_evidence = load_layout_manifest(MANIFEST)
    firmware = inspect_hex_firmware(path, profile=profile, linked_flash_bytes=linked)
    return audit_slot_capacity(
        layout,
        firmware,
        release_margin_bytes=MARGIN,
        layout_evidence={"manifest": manifest_evidence},
    )


def test_manifest_exposes_actual_nrf52840dk_slot_boundaries():
    layout, evidence = load_layout_manifest(MANIFEST)

    assert layout.physical_flash.size_bytes == 1_048_576
    assert layout.bootloader.as_dict() == {
        "offset": 0,
        "end_exclusive": 49_152,
        "size_bytes": 49_152,
    }
    assert layout.primary.offset == 49_152
    assert layout.primary.size_bytes == 483_328
    assert layout.secondary.offset == 532_480
    assert layout.secondary.size_bytes == 483_328
    assert layout.storage.offset == 1_015_808
    assert layout.storage.size_bytes == 32_768
    assert layout.metadata_reserved_bytes_per_slot == 8_192
    assert layout.image_header_bytes == 512
    assert evidence["sha256"]


def test_single_image_and_ota_have_separate_release_budgets(tmp_path):
    single = _audit(
        _hex(tmp_path / "single.hex", offset=0, size=29_764),
        SINGLE_PROFILE,
        29_764,
    )
    single_result = single["profiles"][SINGLE_PROFILE]
    ota_result = single["profiles"][OTA_PROFILE]

    assert single_result["release_budget_bytes"] == 1_015_808
    assert single_result["release_headroom_bytes"] == 986_044
    assert single_result["capacity_and_layout_accepted"] is True
    assert ota_result["release_budget_bytes"] == 442_368
    assert ota_result["capacity_and_layout_accepted"] is False
    assert "firmware_profile_mismatch" in ota_result["blockers"]
    assert single["deployment_ready"] is False

    ota = _audit(
        _hex(tmp_path / "ota.hex", offset=49_152, size=166_496, mcuboot=True),
        OTA_PROFILE,
        166_160,
    )
    ota_result = ota["profiles"][OTA_PROFILE]
    assert ota_result["usable_before_margin_bytes"] == 475_136
    assert ota_result["release_headroom_bytes"] == 275_872
    assert ota_result["application_slot_capacity_accepted"] is True
    assert ota_result["capacity_and_layout_accepted"] is False
    assert "bootloader_evidence_missing" in ota_result["blockers"]
    assert ota["selected_profile_capacity_accepted"] is False


def test_audit_fails_closed_for_overflow_unsigned_ota_and_missing_hex(tmp_path):
    overflow = _audit(
        _hex(tmp_path / "overflow.hex", offset=0, size=32),
        SINGLE_PROFILE,
        1_015_809,
    )
    assert overflow["selected_profile_capacity_accepted"] is False
    assert "linked_flash_exceeds_release_budget" in overflow["profiles"][SINGLE_PROFILE][
        "blockers"
    ]

    unsigned = _audit(
        _hex(tmp_path / "unsigned.hex", offset=49_152, size=1024),
        OTA_PROFILE,
        1024,
    )
    assert unsigned["selected_profile_capacity_accepted"] is False
    assert "mcuboot_signed_image_header_missing" in unsigned["profiles"][OTA_PROFILE][
        "blockers"
    ]

    magic_only = _audit(
        _hex(
            tmp_path / "magic-only.hex",
            offset=49_152,
            size=1024,
            magic_only=True,
        ),
        OTA_PROFILE,
        1024,
    )
    assert "mcuboot_image_structure_invalid" in magic_only["profiles"][OTA_PROFILE][
        "blockers"
    ]

    linked_only = _audit(None, SINGLE_PROFILE, 1000)
    assert linked_only["profiles"][SINGLE_PROFILE]["capacity_fit"] is True
    assert linked_only["selected_profile_capacity_accepted"] is False
    assert "hex_address_evidence_missing" in linked_only["profiles"][SINGLE_PROFILE][
        "blockers"
    ]


def test_manifest_rejects_duplicate_keys_and_overlapping_regions(tmp_path):
    raw = MANIFEST.read_text(encoding="utf-8")
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(raw.replace('"layout_id":', '"layout_id": "first",\n  "layout_id":'), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_layout_manifest(duplicate)

    overlap = json.loads(raw)
    overlap[OTA_PROFILE]["secondary"]["offset"] = 500_000
    overlap_path = tmp_path / "overlap.json"
    overlap_path.write_text(json.dumps(overlap), encoding="utf-8")
    with pytest.raises(ValueError, match="primary overlaps secondary"):
        load_layout_manifest(overlap_path)


def test_cli_is_read_only_and_returns_nonzero_for_unknown_profile(tmp_path):
    image = _hex(tmp_path / "firmware.hex", offset=0, size=128)
    command = [
        sys.executable,
        str(CLI),
        "--hex",
        str(image),
        "--layout-manifest",
        str(MANIFEST),
        "--release-margin-bytes",
        str(MARGIN),
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)

    assert result.returncode == 2
    report = json.loads(result.stdout)
    assert report["execution_mode"] == "read_only_no_flash_no_ota"
    assert report["selected_profile_capacity_accepted"] is False
    assert "firmware_profile_unknown" in report["profiles"][SINGLE_PROFILE]["blockers"]
    assert image.is_file()


def test_release_margin_is_mandatory_and_cannot_consume_the_slot(tmp_path):
    layout, _ = load_layout_manifest(MANIFEST)
    firmware = inspect_hex_firmware(
        _hex(tmp_path / "single.hex", offset=0, size=32),
        profile=SINGLE_PROFILE,
        linked_flash_bytes=32,
    )
    with pytest.raises(ValueError, match="leaves no capacity"):
        audit_slot_capacity(
            layout,
            firmware,
            release_margin_bytes=layout.physical_flash.size_bytes,
        )

    result = subprocess.run(
        [sys.executable, str(CLI), "--hex", str(tmp_path / "single.hex")],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "--release-margin-bytes" in result.stderr


def test_ota_profile_rejects_missing_or_overflowing_bootloader(tmp_path):
    layout, evidence = load_layout_manifest(MANIFEST)
    app_path = _hex(
        tmp_path / "ota.hex", offset=49_152, size=166_496, mcuboot=True
    )
    app = inspect_hex_firmware(
        app_path, profile=OTA_PROFILE, linked_flash_bytes=166_160
    )
    missing = audit_slot_capacity(
        layout, app, release_margin_bytes=MARGIN, layout_evidence=evidence
    )
    assert missing["selected_profile_capacity_accepted"] is False

    boot_path = _hex(tmp_path / "boot.hex", offset=0, size=49_153)
    boot_segments = tuple(IntelHex(str(boot_path)).segments())
    overflow = FirmwareEvidence(
        profile=app.profile,
        linked_flash_bytes=app.linked_flash_bytes,
        hex_path=app.hex_path,
        hex_segments=app.hex_segments,
        mcuboot_header_magic=app.mcuboot_header_magic,
        evidence=app.evidence,
        bootloader={
            "linked_flash_bytes": 49_153,
            "hex": {"path": str(boot_path)},
            "segments": boot_segments,
        },
    )
    report = audit_slot_capacity(
        layout, overflow, release_margin_bytes=MARGIN, layout_evidence=evidence
    )
    assert report["bootloader"]["fits_partition"] is False
    assert report["selected_profile_capacity_accepted"] is False
    assert "bootloader_exceeds_partition" in report["profiles"][OTA_PROFILE]["blockers"]


def test_sysbuild_domains_reject_duplicate_or_incomplete_rows(tmp_path):
    (tmp_path / "domains.yaml").write_text(
        "default: app\ndomains:\n"
        "  - {name: app, build_dir: /tmp/app}\n"
        "  - {name: app, build_dir: /tmp/other}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate sysbuild domain"):
        sysbuild_domains(tmp_path)

    (tmp_path / "domains.yaml").write_text(
        "default: app\ndomains:\n  - {name: app}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="exactly name and build_dir"):
        sysbuild_domains(tmp_path)
