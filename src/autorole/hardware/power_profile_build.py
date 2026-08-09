"""Build-artifact publishing helpers for the marker power profile."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

from autorole.hardware.power_profile_contract import (
    BUILD_MANIFEST_SCHEMA,
    OPERATOR_BATCH_CONTRACT,
    sha256_file,
)


def power_profile_manifest(
    hex_path: str | Path, *, repeats: int, role_seconds: int
) -> dict[str, object]:
    source = Path(hex_path)
    if not source.is_file():
        raise FileNotFoundError(f"power-profile HEX is missing: {source}")
    if repeats <= 0 or role_seconds <= 0:
        raise ValueError("power-profile repeats and role seconds must be positive")
    digest = sha256_file(source)
    return {
        "schema": BUILD_MANIFEST_SCHEMA,
        "schema_version": 1,
        "board": "nrf52840dk/nrf52840",
        "hex_path": "zephyr.hex",
        "hex_sha256": digest,
        "firmware_sha256": digest,
        "operator_batch_contract": OPERATOR_BATCH_CONTRACT,
        "operator_batch_repeats": int(repeats),
        "role_seconds": int(role_seconds),
        "gpio_markers_enabled": True,
        "uart_markers_enabled": False,
        "logging_enabled": False,
    }


def publish_power_profile_artifact(
    hex_path: str | Path,
    out_dir: str | Path,
    *,
    repeats: int,
    role_seconds: int,
) -> tuple[Path, dict[str, object]]:
    destination = Path(out_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"power-profile artifact directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = power_profile_manifest(
        hex_path, repeats=repeats, role_seconds=role_seconds
    )
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.", dir=destination.parent
    ) as temporary:
        staged = Path(temporary)
        shutil.copyfile(hex_path, staged / "zephyr.hex")
        (staged / "power_profile_build_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.replace(destination)
    return destination / "power_profile_build_manifest.json", manifest


__all__ = ["power_profile_manifest", "publish_power_profile_artifact"]
