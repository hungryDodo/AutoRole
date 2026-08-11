from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from intelhex import IntelHex

from autorole.hardware.ota_release import validate_ota_release


def _make_hex(path: Path, *, magic: bytes = bytes.fromhex("3db8f396")) -> str:
    payload = b"payload"
    header = magic + bytes(28)
    # magic, load, hdrsz, protected, image size, flags, version, build, pad
    import struct
    header = struct.pack("<IIHHIIBBHII", int.from_bytes(magic, "little"), 0, 512, 0,
                         len(payload), 0, 1, 2, 3, 4, 0)
    tlv = struct.pack("<HH", 0x6907, 4 + 4 + 32 + 4 + 256)
    tlv += struct.pack("<BBH", 0x10, 0, 32) + bytes(32)
    tlv += struct.pack("<BBH", 0x20, 0, 256) + bytes(256)
    image = IntelHex()
    image.frombytes(header + bytes(480) + payload + tlv, offset=0xC000)
    image.write_hex_file(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metadata(path: Path, artifact: Path, *, version=(1, 2, 3, 4), key="release-k1"):
    data = {
        "schema": "autorole.ota-release.v1",
        "artifact": {"path": artifact.name, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "size_bytes": artifact.stat().st_size},
        "version": {"major": version[0], "minor": version[1], "revision": version[2], "build": version[3]},
        "signing": {"key_id": key, "algorithm": "RSA-2048", "rotation": "release-k1"},
        "diagnostic": False,
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_valid_release_is_dry_run_but_not_deployment_ready(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"; _metadata(meta, image)
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert report["execution_mode"] == "read_only_no_flash_no_ota"
    assert report["diagnostic"] is False
    assert report["deployment_ready"] is False
    assert report["static_bundle_accepted"] is True
    assert "production_signature_not_cryptographically_verified" in report["blockers"]


def test_invalid_magic_hash_slot_version_and_test_key_fail_closed(tmp_path: Path):
    image = tmp_path / "bad.hex"; _make_hex(image, magic=b"bad!")
    meta = tmp_path / "release.json"; _metadata(meta, image, version=(0, 1, 0, 0), key="mcuboot_bundled_test_key")
    data = json.loads(meta.read_text()); data["artifact"]["sha256"] = "0" * 64; meta.write_text(json.dumps(data))
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"), current_version=(1, 0, 0, 0))
    assert report["deployment_ready"] is False
    assert {"mcuboot_signed_image_header_missing", "artifact_sha256_mismatch", "test_or_dev_signing_key", "version_not_monotonic"} <= set(report["blockers"])


def test_path_traversal_and_metadata_tamper_rejected(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"; _metadata(meta, image)
    data = json.loads(meta.read_text()); data["artifact"]["path"] = "../signed.hex"; meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="artifact path"):
        validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))


def test_diagnostic_test_key_is_explicitly_not_qualified(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "diagnostic.json"; _metadata(meta, image, key="mcuboot_bundled_test_key")
    data = json.loads(meta.read_text()); data["diagnostic"] = True; meta.write_text(json.dumps(data))
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert report["diagnostic"] is True
    assert report["deployment_ready"] is False
    assert "test_or_dev_signing_key" in report["blockers"]


def test_key_id_reseal_cannot_claim_artifact_key_binding(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"; _metadata(meta, image, key="mcuboot_bundled_test_key")
    data = json.loads(meta.read_text()); data["signing"]["key_id"] = "invented-production-key"; meta.write_text(json.dumps(data))
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert "artifact_signing_key_identity_unbound" in report["blockers"]
    assert report["signing"]["key_identity_bound"] is False


def test_cli_is_dry_run_and_writes_only_requested_report(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "diagnostic.json"; _metadata(meta, image, key="mcuboot_bundled_test_key")
    output = tmp_path / "report.json"
    cli = Path("scripts/hardware/validate_ota_release.py")
    result = subprocess.run(
        [sys.executable, str(cli), "--artifact", str(image), "--metadata", str(meta), "--output", str(output)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert output.is_file()
    report = json.loads(output.read_text())
    assert report["hardware_mutated"] is False


def test_duplicate_unknown_and_non_integer_version_fields_fail_closed(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"
    _metadata(meta, image)
    raw = meta.read_text().replace('"diagnostic": false', '"diagnostic": false, "extra": 1')
    meta.write_text(raw)
    with pytest.raises(ValueError, match="schema or fields"):
        validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    meta.write_text(raw.replace(', "extra": 1', '').replace('"major": 1', '"major": true'))
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    meta.write_text(raw.replace(', "extra": 1', '').replace('"diagnostic": false', '"diagnostic": false, "diagnostic": true'))
    with pytest.raises(ValueError, match="duplicate metadata key"):
        validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))


def test_header_version_and_rsa_signature_length_are_bound(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"; _metadata(meta, image, version=(9, 0, 0, 0))
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert "metadata_header_version_mismatch" in report["blockers"]
    # Rebuild with a malformed RSA-2048 TLV (64 bytes instead of 256).
    bad = tmp_path / "bad-tlv.hex"
    payload = b"payload"
    import struct
    header = struct.pack("<IIHHIIBBHII", int.from_bytes(bytes.fromhex("3db8f396"), "little"), 0, 512, 0, len(payload), 0, 1, 2, 3, 4, 0)
    tlv = struct.pack("<HH", 0x6907, 4 + 4 + 32 + 4 + 64) + struct.pack("<BBH", 0x10, 0, 32) + bytes(32) + struct.pack("<BBH", 0x20, 0, 64) + bytes(64)
    IntelHex().frombytes(header + bytes(480) + payload + tlv, offset=0xC000)
    broken = IntelHex(); broken.frombytes(header + bytes(480) + payload + tlv, offset=0xC000); broken.write_hex_file(str(bad))
    bad_meta = tmp_path / "bad-tlv.json"; _metadata(bad_meta, bad)
    bad_report = validate_ota_release(bad, bad_meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert "mcuboot_signature_length_invalid" in bad_report["blockers"]


def test_symlink_hardlink_and_cli_overwrite_are_rejected(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"; _metadata(meta, image)
    symlink = tmp_path / "link.hex"; symlink.symlink_to(image)
    with pytest.raises(ValueError, match="regular"):
        validate_ota_release(symlink, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    hardlink = tmp_path / "hard.hex"; os.link(image, hardlink)
    with pytest.raises(ValueError, match="hardlinks"):
        validate_ota_release(hardlink, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    result = subprocess.run(
        [sys.executable, "scripts/hardware/validate_ota_release.py", "--artifact", str(image), "--metadata", str(meta), "--output", str(image)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2


def test_signing_key_type_margin_and_output_collisions_fail_closed(tmp_path: Path):
    image = tmp_path / "signed.hex"; _make_hex(image)
    meta = tmp_path / "release.json"; _metadata(meta, image)
    data = json.loads(meta.read_text()); data["signing"]["key_id"] = []
    meta.write_text(json.dumps(data))
    # A malformed key must not reach set membership/registry lookup.
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert "signing_metadata_incomplete" in report["blockers"]
    data["signing"]["key_id"] = "release-k1"; meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="frozen 32768"):
        validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"), release_margin_bytes=1)
    result = subprocess.run(
        [sys.executable, "scripts/hardware/validate_ota_release.py", "--artifact", str(image), "--metadata", str(meta), "--output", str(meta)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_ecdsa_type_is_0x22_not_0x21(tmp_path: Path):
    image = tmp_path / "ecdsa.hex"
    payload = b"payload"
    import struct
    header = struct.pack("<IIHHIIBBHII", int.from_bytes(bytes.fromhex("3db8f396"), "little"), 0, 512, 0, len(payload), 0, 1, 2, 3, 4, 0)
    tlv = struct.pack("<HH", 0x6907, 4 + 4 + 32 + 4 + 64) + struct.pack("<BBH", 0x10, 0, 32) + bytes(32) + struct.pack("<BBH", 0x22, 0, 64) + bytes(64)
    built = IntelHex(); built.frombytes(header + bytes(480) + payload + tlv, offset=0xC000); built.write_hex_file(str(image))
    meta = tmp_path / "ecdsa.json"; _metadata(meta, image); data = json.loads(meta.read_text()); data["signing"]["algorithm"] = "ECDSA-P256"; meta.write_text(json.dumps(data))
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert "signing_algorithm_mismatch" not in report["blockers"]


def test_malformed_protected_tlv_entry_length_is_rejected(tmp_path: Path):
    image = tmp_path / "protected.hex"
    payload = b"payload"
    import struct
    header = struct.pack("<IIHHIIBBHII", int.from_bytes(bytes.fromhex("3db8f396"), "little"), 0, 512, 12, len(payload), 0, 1, 2, 3, 4, 0)
    protected = struct.pack("<HH", 0x6908, 12) + struct.pack("<BBH", 1, 0, 8) + b"1234"
    tlv = struct.pack("<HH", 0x6907, 4 + 4 + 32 + 4 + 256) + struct.pack("<BBH", 0x10, 0, 32) + bytes(32) + struct.pack("<BBH", 0x20, 0, 256) + bytes(256)
    built = IntelHex(); built.frombytes(header + bytes(480) + payload + protected + tlv, offset=0xC000); built.write_hex_file(str(image))
    meta = tmp_path / "protected.json"; _metadata(meta, image)
    report = validate_ota_release(image, meta, layout_manifest=Path("configs/hardware/nrf52840dk_flash_layout.json"))
    assert "mcuboot_protected_tlv_entry_length_invalid" in report["blockers"]
