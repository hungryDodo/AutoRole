#!/usr/bin/env python3
"""Dry-by-default CLI for read-only BLE SMP attestation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.ble_smp_attestation import (  # noqa: E402
    AttestationError,
    build_dry_plan,
    build_parser_evidence,
    load_attestation_manifest,
    read_bounded_response,
    run_live_attestation,
)


def _write_once(path: Path, text: str, inputs: tuple[Path, ...]) -> None:
    if path.exists() or path.is_symlink():
        raise AttestationError("output exists; refusing overwrite")
    resolved = path.resolve()
    if any(resolved == source.resolve() for source in inputs):
        raise AttestationError("output must differ from every input")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan or run a strictly read-only BLE SMP attestation"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--replay-json", type=Path)
    parser.add_argument("--challenge", help="required only with --replay-json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    inputs = [args.manifest]
    try:
        manifest = load_attestation_manifest(args.manifest)
        if args.replay_json is not None:
            if args.challenge is None:
                raise AttestationError("--replay-json requires --challenge")
            inputs.append(args.replay_json)
            response = read_bounded_response(args.replay_json)
            report = build_parser_evidence(
                manifest, response, challenge=args.challenge, origin="replay_file"
            )
        elif args.execute:
            if args.challenge is not None:
                raise AttestationError("--challenge is only valid with --replay-json")
            report = run_live_attestation(manifest)
        else:
            if args.challenge is not None:
                raise AttestationError("--challenge is only valid with --replay-json")
            report = build_dry_plan(manifest)
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            _write_once(args.output, text, tuple(inputs))
    except (AttestationError, OSError) as exc:
        parser.error(f"BLE SMP attestation failed closed: {exc}")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
