#!/usr/bin/env python3
"""Discover a PPK2 and perform a conservative read-only metadata check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from autorole.hardware.ppk2 import discover_ppk2, read_metadata
from autorole.hardware.ppk2_trace import (
    summarize_ppk2_marker_raw_file,
    summarize_ppk2_raw_file,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "configs/hardware/ppk2.yaml"


def _expected_serial(path: Path) -> str | None:
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    value = data.get("expected_serial")
    return str(value) if value is not None else None


def _select_port(args: argparse.Namespace) -> tuple[str, str | None]:
    if args.port is not None:
        return str(args.port), args.serial

    expected = args.serial or _expected_serial(args.manifest)
    records = discover_ppk2(args.by_id)
    matches = [record for record in records if expected is None or record.serial_number == expected]
    if not matches:
        detail = f" serial {expected}" if expected else ""
        raise RuntimeError(f"no PPK2{detail} found under {args.by_id}")
    if len(matches) > 1:
        raise RuntimeError("multiple PPK2 devices found; select one with --serial")
    record = matches[0]
    return record.primary_port, record.serial_number


def command_discover(args: argparse.Namespace) -> int:
    expected = _expected_serial(args.manifest)
    records = discover_ppk2(args.by_id)
    payload = {
        "expected_serial": expected,
        "connected_count": len(records),
        "complete": expected is None or any(r.serial_number == expected for r in records),
        "devices": [record.as_dict() for record in records],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["complete"] else 2


def command_metadata(args: argparse.Namespace) -> int:
    port, serial_number = _select_port(args)
    base = {
        "operation": "read_only_metadata",
        "protocol": "experimental_get_metadata_0x19",
        "port": port,
        "serial_number": serial_number,
    }
    if args.dry_run:
        print(json.dumps({**base, "dry_run": True}, indent=2, sort_keys=True))
        return 0
    fields = read_metadata(port, timeout_s=args.timeout)
    print(json.dumps({**base, "fields": fields}, indent=2, sort_keys=True))
    return 0


def command_verify(args: argparse.Namespace) -> int:
    summary = summarize_ppk2_raw_file(args.raw)
    payload = {**summary.as_dict(), "marker_framing_required": args.require_markers}
    valid = summary.valid
    if args.require_markers:
        markers = summarize_ppk2_marker_raw_file(args.raw)
        payload["markers"] = markers.as_dict()
        valid = valid and markers.valid
    payload["valid"] = valid
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if valid else 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safe PPK2 discovery and metadata check; no DUT-power commands are exposed"
    )
    parser.add_argument("--by-id", type=Path, default=Path("/dev/serial/by-id"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    commands = parser.add_subparsers(dest="command", required=True)

    discover = commands.add_parser("discover")
    discover.set_defaults(func=command_discover)

    metadata = commands.add_parser("metadata")
    metadata.add_argument("--serial")
    metadata.add_argument("--port", type=Path)
    metadata.add_argument("--timeout", type=float, default=1.5)
    metadata.add_argument("--dry-run", action="store_true")
    metadata.set_defaults(func=command_metadata)

    verify = commands.add_parser("verify", help="verify an offline samples.raw32le file")
    verify.add_argument("raw", type=Path)
    verify.add_argument(
        "--require-markers",
        action="store_true",
        help="also require one closed D0 trial gate and the four-pulse D7 preamble",
    )
    verify.set_defaults(func=command_verify)
    return parser


def main() -> int:
    parser = build_parser()
    try:
        args = parser.parse_args()
        return int(args.func(args))
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
