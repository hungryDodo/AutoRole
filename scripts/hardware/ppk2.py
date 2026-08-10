#!/usr/bin/env python3
"""Discover, verify, and safely capture from the configured PPK2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from autorole.hardware.ppk2 import discover_ppk2, read_metadata
from autorole.hardware.ppk2_capture import (
    SourceCaptureConfig,
    capture_source_meter,
    force_output_off,
)
from autorole.hardware.ppk2_energy import (
    DEFAULT_ROLE_ORDER,
    aggregate_role_captures,
    analyze_role_capture,
)
from autorole.hardware.ppk2_marker_diagnostic import diagnose_marker_probe_raw_file
from autorole.hardware.ppk2_retention import prune_analyzed_raw
from autorole.hardware.ppk2_series import (
    SameFirmwareSeriesConfig,
    plan_same_firmware_series,
    run_same_firmware_series,
)
from autorole.hardware.ppk2_trace import (
    summarize_ppk2_marker_raw_file,
    summarize_ppk2_probe_marker_raw_file,
    summarize_ppk2_raw_file,
)
from autorole.hardware.power_profile_contract import (
    load_power_profile_build_manifest,
    validate_power_profile_binding,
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
    marker_mode = (
        "full" if args.require_markers else "probe" if args.require_probe_markers else "none"
    )
    payload = {**summary.as_dict(), "marker_mode": marker_mode}
    valid = summary.valid
    if args.require_markers:
        markers = summarize_ppk2_marker_raw_file(args.raw)
        payload["markers"] = markers.as_dict()
        valid = valid and markers.valid
    elif args.require_probe_markers:
        markers = summarize_ppk2_probe_marker_raw_file(args.raw)
        payload["markers"] = markers.as_dict()
        payload["diagnosis"] = diagnose_marker_probe_raw_file(args.raw).as_dict()
        valid = valid and markers.valid
    payload["valid"] = valid
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if valid else 3


def command_shutdown(args: argparse.Namespace) -> int:
    port, serial_number = _select_port(args)
    base = {
        "operation": "output_off_and_sampling_stop",
        "port": port,
        "serial_number": serial_number,
    }
    if args.dry_run:
        print(json.dumps({**base, "dry_run": True}, indent=2, sort_keys=True))
        return 0
    force_output_off(port)
    print(json.dumps({**base, "complete": True}, indent=2, sort_keys=True))
    return 0


def command_capture_source(args: argparse.Namespace) -> int:
    port, serial_number = _select_port(args)
    power_profile = (
        load_power_profile_build_manifest(args.power_profile_manifest)
        if args.power_profile_manifest is not None
        else None
    )
    config = SourceCaptureConfig(
        port=port,
        serial_number=serial_number,
        output_dir=args.out,
        voltage_mv=args.voltage_mv,
        prepower_seconds=args.prepower_seconds,
        powered_seconds=args.powered_seconds,
        postpower_seconds=args.postpower_seconds,
        current_limit_ma=args.current_limit_ma,
        overcurrent_samples=args.overcurrent_samples,
        power_profile_evidence=power_profile,
    )
    config.validate()
    plan = {
        "operation": "bounded_source_meter_capture",
        "port": port,
        "serial_number": serial_number,
        "output_dir": str(args.out),
        "voltage_mv": args.voltage_mv,
        "prepower_seconds": args.prepower_seconds,
        "powered_seconds": args.powered_seconds,
        "postpower_seconds": args.postpower_seconds,
        "current_limit_ma": args.current_limit_ma,
        "overcurrent_samples": args.overcurrent_samples,
        "power_profile": validate_power_profile_binding(
            power_profile, verify_files=False
        ),
        "shutdown_guarantee": "output_off_and_sampling_stop_in_finally",
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return 0
    if not args.confirm_source_meter_wiring:
        raise RuntimeError(
            "power control requires --confirm-source-meter-wiring after checking docs/ppk2.md"
        )
    result = capture_source_meter(config)
    print(
        json.dumps(
            {
                **plan,
                "status": result.status,
                "sample_count": result.sample_count,
                "peak_abs_current_ua_provisional": result.peak_abs_current_ua,
                "calibrated_flag": result.calibrated_flag,
                "manifest": str(result.manifest_path),
                "raw": str(result.raw_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def command_analyze_roles(args: argparse.Namespace) -> int:
    roles = tuple(part.strip() for part in args.roles.split(",") if part.strip())
    plan = {
        "operation": "analyze_role_energy",
        "run_dir": str(args.run_dir),
        "output": str(args.output),
        "roles": roles,
        "power_profile_manifest": (
            str(args.power_profile_manifest)
            if args.power_profile_manifest is not None
            else None
        ),
        "unsafe_exploratory": args.unsafe_exploratory,
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return 0
    provenance = {
        key: value
        for key, value in {
            "dut_node_id": args.dut_node_id,
            "dut_probe_serial": args.dut_probe_serial,
            "firmware_label": args.firmware_label,
            "firmware_git_commit": args.firmware_git_commit,
            "operator_batch_repeats": args.operator_batch_repeats,
            "operator_batch_contract": (
                "operator_batch_v1" if args.operator_batch_repeats is not None else None
            ),
        }.items()
        if value is not None
    }
    summary = analyze_role_capture(
        args.run_dir,
        output=args.output,
        role_order=roles,
        provenance=provenance,
        power_profile_manifest=args.power_profile_manifest,
        unsafe_exploratory=args.unsafe_exploratory,
    )
    compact = {
        **plan,
        "paper_eligible": summary["paper_eligible"],
        "factory_calibrated_flag": summary["factory_calibrated_flag"],
        "raw_sha256": summary["raw_sha256"],
        "calibration_evidence_eligible": summary[
            "calibration_evidence_eligible"
        ],
        "roles": [
            {
                "role": row["role"],
                "mean_power_uw": row["mean_power_uw"],
                "energy_uj": row["energy_uj"],
                "idle_subtracted_energy_uj": row["idle_subtracted_energy_uj"],
            }
            for row in summary["roles"]
        ],
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


def command_aggregate_series(args: argparse.Namespace) -> int:
    plan = {
        "operation": "aggregate_role_energy_series",
        "run_dirs": [str(path) for path in args.run_dirs],
        "output": str(args.output),
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return 0
    summary = aggregate_role_captures(args.run_dirs, output=args.output)
    compact = {
        **plan,
        "capture_count": summary["capture_count"],
        "paper_eligible": summary["paper_eligible"],
        "factory_calibrated_flag": summary["factory_calibrated_flag"],
        "roles": summary["roles"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


def command_prune_raw(args: argparse.Namespace) -> int:
    result = prune_analyzed_raw(
        args.run_dirs,
        delete=args.delete_verified_raw,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def command_capture_series(args: argparse.Namespace) -> int:
    if not args.dry_run and not args.confirm_source_meter_wiring:
        raise RuntimeError(
            "power control requires --confirm-source-meter-wiring after checking docs/ppk2.md"
        )
    port, serial_number = _select_port(args)
    roles = tuple(part.strip() for part in args.roles.split(",") if part.strip())
    power_profile = (
        load_power_profile_build_manifest(args.power_profile_manifest)
        if args.power_profile_manifest is not None
        else None
    )
    config = SameFirmwareSeriesConfig(
        output_dir=args.out,
        port=port,
        serial_number=serial_number,
        firmware_sha256=args.firmware_sha256,
        repetitions=args.repetitions,
        voltage_mv=args.voltage_mv,
        prepower_seconds=args.prepower_seconds,
        powered_seconds=args.powered_seconds,
        postpower_seconds=args.postpower_seconds,
        current_limit_ma=args.current_limit_ma,
        overcurrent_samples=args.overcurrent_samples,
        role_order=roles,
        operator_batch_repeats=args.operator_batch_repeats,
        power_profile_evidence=power_profile,
        unsafe_exploratory=args.unsafe_exploratory,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(plan_same_firmware_series(config), indent=2, sort_keys=True))
        return 0
    result = run_same_firmware_series(config)
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PPK2 discovery, offline verification, explicit shutdown, and bounded capture"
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
    marker_group = verify.add_mutually_exclusive_group()
    marker_group.add_argument(
        "--require-markers",
        action="store_true",
        help="also require one closed D0 trial gate and the four-pulse D7 preamble",
    )
    marker_group.add_argument(
        "--require-probe-markers",
        action="store_true",
        help="require the D7 preamble and one D0 rise in an intentionally open-gate probe",
    )
    verify.set_defaults(func=command_verify)

    shutdown = commands.add_parser(
        "shutdown", help="send only DUT-output-off and sampling-stop commands"
    )
    shutdown.add_argument("--serial")
    shutdown.add_argument("--port", type=Path)
    shutdown.add_argument("--dry-run", action="store_true")
    shutdown.set_defaults(func=command_shutdown)

    capture = commands.add_parser(
        "capture-source", help="bounded 1.7--3.6 V Source Meter acquisition"
    )
    capture.add_argument("--serial")
    capture.add_argument("--port", type=Path)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--voltage-mv", type=int, default=3000)
    capture.add_argument("--prepower-seconds", type=float, default=0.25)
    capture.add_argument("--powered-seconds", type=float, default=2.0)
    capture.add_argument("--postpower-seconds", type=float, default=0.25)
    capture.add_argument("--current-limit-ma", type=float, default=50.0)
    capture.add_argument("--overcurrent-samples", type=int, default=100)
    capture.add_argument("--power-profile-manifest", type=Path)
    capture.add_argument("--confirm-source-meter-wiring", action="store_true")
    capture.add_argument("--dry-run", action="store_true")
    capture.set_defaults(func=command_capture_source)

    analyze = commands.add_parser(
        "analyze-roles", help="validate and segment a complete D0/D5 role-energy capture"
    )
    analyze.add_argument("run_dir", type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--roles", default=",".join(DEFAULT_ROLE_ORDER))
    analyze.add_argument("--dut-node-id", type=int)
    analyze.add_argument("--dut-probe-serial")
    analyze.add_argument("--firmware-label")
    analyze.add_argument("--firmware-git-commit")
    analyze.add_argument("--operator-batch-repeats", type=int)
    analyze.add_argument("--power-profile-manifest", type=Path)
    analyze.add_argument(
        "--unsafe-exploratory",
        action="store_true",
        help="allow an unverified legacy repeat divisor; never calibration evidence",
    )
    analyze.add_argument("--dry-run", action="store_true")
    analyze.set_defaults(func=command_analyze_roles)

    aggregate = commands.add_parser(
        "aggregate-series", help="aggregate validated role captures across power cycles"
    )
    aggregate.add_argument("run_dirs", nargs="+", type=Path)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--dry-run", action="store_true")
    aggregate.set_defaults(func=command_aggregate_series)

    prune = commands.add_parser(
        "prune-raw",
        help="delete only complete, marker-valid raw captures with hash-matched analysis",
    )
    prune.add_argument("run_dirs", nargs="+", type=Path)
    prune.add_argument(
        "--delete-verified-raw",
        action="store_true",
        help="perform the deletion; without this flag the command is a read-only plan",
    )
    prune.set_defaults(func=command_prune_raw)

    series = commands.add_parser(
        "capture-series",
        help="run independent PPK power cycles for one unchanged firmware image",
    )
    series.add_argument("--serial")
    series.add_argument("--port", type=Path)
    series.add_argument("--out", type=Path, required=True)
    series.add_argument("--firmware-sha256", required=True)
    series.add_argument("--repetitions", type=int, default=3)
    series.add_argument("--voltage-mv", type=int, default=3000)
    series.add_argument("--prepower-seconds", type=float, default=0.25)
    series.add_argument("--powered-seconds", type=float, required=True)
    series.add_argument("--postpower-seconds", type=float, default=0.25)
    series.add_argument("--current-limit-ma", type=float, default=50.0)
    series.add_argument("--overcurrent-samples", type=int, default=100)
    series.add_argument("--roles", default=",".join(DEFAULT_ROLE_ORDER))
    series.add_argument("--operator-batch-repeats", type=int)
    series.add_argument("--power-profile-manifest", type=Path)
    series.add_argument(
        "--unsafe-exploratory",
        action="store_true",
        help="allow legacy CLI firmware/repeat declarations; never calibration evidence",
    )
    series.add_argument("--confirm-source-meter-wiring", action="store_true")
    series.add_argument("--dry-run", action="store_true")
    series.set_defaults(func=command_capture_series)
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
