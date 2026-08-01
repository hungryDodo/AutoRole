import os
import shutil
import subprocess
from pathlib import Path

import pytest

from autorole.hardware.flash_layout import load_layout_manifest, merge_layout_evidence
from autorole.hardware.slot_capacity import audit_slot_capacity, inspect_zephyr_build


ROOT = Path(__file__).resolve().parents[1]
RUN_BUILDS = os.environ.get("AUTOROLE_RUN_ZEPHYR_BUILD_TESTS") == "1"
LAYOUT_MANIFEST = ROOT / "configs/hardware/nrf52840dk_flash_layout.json"
RELEASE_MARGIN_BYTES = 32 * 1024


def _build(build_dir: Path, *extra: str) -> None:
    zephyr_base = os.environ.get("ZEPHYR_BASE")
    west = shutil.which("west")
    if not zephyr_base or not west:
        pytest.fail("ZEPHYR_BASE and west are required for the opt-in build test")
    command = [
        west,
        "-z",
        zephyr_base,
        "build",
        "-p",
        "always",
        "-b",
        "nrf52840dk/nrf52840",
        str(ROOT / "firmware/nrf52840"),
        "--build-dir",
        str(build_dir),
        *extra,
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    not RUN_BUILDS,
    reason="set AUTOROLE_RUN_ZEPHYR_BUILD_TESTS=1 to run clean Zephyr builds",
)
def test_release_and_nonproduction_ota_builds_are_isolated(tmp_path):
    release = tmp_path / "release"
    _build(
        release,
        "--",
        "-DAUTOROLE_DEBUG_LEDS=0",
        "-DAUTOROLE_TELEMETRY=0",
        "-DAUTOROLE_USB_RELAY=0",
    )
    release_ninja = (release / "build.ninja").read_text()
    release_config = (release / "zephyr/.config").read_text()
    assert "ota_smp.cpp" not in release_ninja
    assert "AUTOROLE_OTA_SMP=0" in release_ninja
    assert "# CONFIG_BT is not set" in release_config
    declared_layout, manifest_evidence = load_layout_manifest(LAYOUT_MANIFEST)
    release_firmware, release_layout, release_evidence = inspect_zephyr_build(release)
    release_report = audit_slot_capacity(
        merge_layout_evidence(release_layout, declared_layout),
        release_firmware,
        release_margin_bytes=RELEASE_MARGIN_BYTES,
        layout_evidence={"build": release_evidence, "manifest": manifest_evidence},
    )
    assert release_report["selected_profile_capacity_accepted"] is True
    assert release_report["profiles"]["single_image_no_ota"][
        "release_budget_bytes"
    ] == 1_015_808

    ota = tmp_path / "ota"
    _build(
        ota,
        "--sysbuild",
        "--",
        "-DSB_CONFIG_BOOTLOADER_MCUBOOT=y",
        f"-DEXTRA_CONF_FILE={ROOT / 'firmware/nrf52840/prj_ota.conf'}",
        "-DAUTOROLE_OTA_SMP=1",
        "-DAUTOROLE_NODE_ID=4",
        "-DAUTOROLE_BASE_PERIOD_MS=777",
        "-DAUTOROLE_DEBUG_LEDS=0",
        "-DAUTOROLE_TELEMETRY=0",
        "-DAUTOROLE_USB_RELAY=0",
    )
    app_ninja = (ota / "nrf52840/build.ninja").read_text()
    assert "ota_smp.cpp" in app_ninja
    assert "AUTOROLE_OTA_SMP=1" in app_ninja
    assert "AUTOROLE_NODE_ID=4" in app_ninja
    assert "AUTOROLE_BASE_PERIOD_MS=777" in app_ninja
    assert "AUTOROLE_DEBUG_LEDS=0" in app_ninja
    assert "AUTOROLE_USB_RELAY=0" in app_ninja
    assert (ota / "nrf52840/zephyr/zephyr.signed.bin").is_file()
    assert (ota / "mcuboot/zephyr/zephyr.elf").is_file()
    ota_firmware, ota_layout, ota_evidence = inspect_zephyr_build(ota)
    ota_report = audit_slot_capacity(
        merge_layout_evidence(ota_layout, declared_layout),
        ota_firmware,
        release_margin_bytes=RELEASE_MARGIN_BYTES,
        layout_evidence={"build": ota_evidence, "manifest": manifest_evidence},
    )
    assert ota_report["layout"]["primary"]["size_bytes"] == 483_328
    assert ota_report["layout"]["secondary"]["size_bytes"] == 483_328
    assert ota_report["layout"]["metadata_reserved_bytes_per_slot"] == 8_192
    assert ota_report["profiles"]["dual_slot_ota"]["release_budget_bytes"] == 442_368
    assert ota_report["selected_profile_capacity_accepted"] is True
    assert ota_report["bootloader"]["fits_partition"] is True
    assert ota_report["bootloader"]["linked_flash_bytes"] == 32_642
    assert ota_report["bootloader"]["headroom_bytes"] == 16_510
    assert ota_report["bootloader"]["evidence"]["elf"]["sha256"]
    assert ota_report["firmware"]["mcuboot_v1_header_magic"] is True
    assert ota_report["firmware"]["mcuboot_image_structure_valid"] is True
    assert ota_report["firmware"]["mcuboot_header"]["header_size_bytes"] == 512
    assert 0x10 in ota_report["firmware"]["mcuboot_tlv"]["entry_types"]
    assert ota_report["firmware"]["signing_key_class"] == "mcuboot_bundled_test_key"
    assert ota_report["deployment_ready"] is False
