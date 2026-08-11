#!/usr/bin/env python3
"""Dry-run-only MCUboot release bundle validation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.ota_release import validate_ota_release  # noqa: E402


def _write_once(path: Path, text: str, inputs: list[Path]) -> None:
    resolved = path.resolve()
    if any(resolved == item.resolve() for item in inputs):
        raise ValueError("output must differ from artifact, metadata, and layout manifest")
    if path.exists() or path.is_symlink():
        raise ValueError("output exists; refusing overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
    except OSError:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an OTA bundle without flashing or network access")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--layout-manifest", type=Path, default=ROOT / "configs/hardware/nrf52840dk_flash_layout.json")
    parser.add_argument("--current-version", nargs=4, type=int, metavar=("MAJOR", "MINOR", "REVISION", "BUILD"))
    parser.add_argument("--release-margin-bytes", type=int, default=32 * 1024)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = validate_ota_release(
            args.artifact,
            args.metadata,
            layout_manifest=args.layout_manifest,
            release_margin_bytes=args.release_margin_bytes,
            current_version=tuple(args.current_version) if args.current_version else None,
        )
    except (OSError, ValueError) as exc:
        parser.error(f"OTA release validation failed closed: {exc}")
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    try:
        if args.output is not None:
            _write_once(args.output, text, [args.artifact, args.metadata, args.layout_manifest])
    except (OSError, ValueError) as exc:
        parser.error(f"OTA release output failed closed: {exc}")
    print(text, end="")
    return 0 if report["status"] == "static_bundle_accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
