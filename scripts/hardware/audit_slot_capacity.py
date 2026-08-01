#!/usr/bin/env python3
"""Read-only capacity audit for single-image and MCUboot dual-slot layouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.flash_layout import (  # noqa: E402
    OTA_PROFILE,
    SINGLE_PROFILE,
    load_layout_manifest,
    merge_layout_evidence,
)
from autorole.hardware.slot_capacity import (  # noqa: E402
    audit_slot_capacity,
    inspect_hex_firmware,
    inspect_zephyr_build,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit firmware Flash use and address placement without flashing or executing OTA"
        )
    )
    parser.add_argument("--build-dir", type=Path, help="Zephyr application or sysbuild directory")
    parser.add_argument("--hex", type=Path, help="Intel HEX artifact for manifest-only auditing")
    parser.add_argument("--linked-flash-bytes", type=int)
    parser.add_argument(
        "--firmware-profile",
        choices=(SINGLE_PROFILE, OTA_PROFILE),
        help="Required to accept a raw HEX; inferred for a Zephyr build",
    )
    parser.add_argument(
        "--layout-manifest",
        type=Path,
        help="Strict explicit layout; required for raw HEX and useful for no-OTA builds",
    )
    parser.add_argument("--release-margin-bytes", type=int, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict:
    if args.build_dir is not None and (
        args.hex is not None
        or args.linked_flash_bytes is not None
        or args.firmware_profile is not None
    ):
        raise ValueError("--build-dir cannot be combined with raw firmware evidence")
    if args.build_dir is None and args.hex is None and args.linked_flash_bytes is None:
        raise ValueError("provide --build-dir, --hex, or --linked-flash-bytes")
    manifest_evidence = None
    declared_layout = None
    if args.layout_manifest is not None:
        declared_layout, manifest_evidence = load_layout_manifest(args.layout_manifest)

    if args.build_dir is not None:
        firmware, actual_layout, build_evidence = inspect_zephyr_build(args.build_dir)
        layout = (
            merge_layout_evidence(actual_layout, declared_layout)
            if declared_layout is not None
            else actual_layout
        )
        layout_evidence = {"build": build_evidence}
        if manifest_evidence is not None:
            layout_evidence["manifest"] = manifest_evidence
    else:
        if declared_layout is None:
            raise ValueError("raw firmware evidence requires --layout-manifest")
        firmware = inspect_hex_firmware(
            args.hex,
            profile=args.firmware_profile,
            linked_flash_bytes=args.linked_flash_bytes,
        )
        layout = declared_layout
        layout_evidence = {"manifest": manifest_evidence}

    return audit_slot_capacity(
        layout,
        firmware,
        release_margin_bytes=args.release_margin_bytes,
        layout_evidence=layout_evidence,
    )


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        report = run(args)
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0 if report["selected_profile_capacity_accepted"] else 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"capacity audit failed closed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
