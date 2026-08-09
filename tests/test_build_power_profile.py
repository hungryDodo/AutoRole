from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from autorole.hardware.power_profile_build import power_profile_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_power_profile_manifest_binds_hex_and_batch_contract(tmp_path: Path) -> None:
    hex_path = tmp_path / "zephyr.hex"
    hex_path.write_bytes(b":00000001FF\n")

    manifest = power_profile_manifest(hex_path, repeats=256, role_seconds=30)

    expected = hashlib.sha256(hex_path.read_bytes()).hexdigest()
    assert manifest["hex_sha256"] == expected
    assert manifest["firmware_sha256"] == expected
    assert manifest["hex_path"] == "zephyr.hex"
    assert manifest["operator_batch_contract"] == "operator_batch_v1"
    assert manifest["operator_batch_repeats"] == 256


def test_build_power_profile_dry_run_is_write_free(tmp_path: Path) -> None:
    out = tmp_path / "artifact"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/build_power_profile.py"),
            "--build-dir",
            str(tmp_path / "build"),
            "--out-dir",
            str(out),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    plan = json.loads(completed.stdout)
    assert plan["operator_batch_repeats"] == 256
    assert plan["gpio_markers_enabled"] is True
    assert not out.exists()
