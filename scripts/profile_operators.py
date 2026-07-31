#!/usr/bin/env python3
"""Profile registered architecture blocks on the host for NAS screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.models.operator_profile import (
    default_operator_cases,
    int8_live_bytes,
    operator_macs,
    profile_operator,
)


def run(args: argparse.Namespace) -> dict:
    widths = tuple(int(width) for width in args.widths)
    if not widths or min(widths) <= 0:
        raise ValueError("--widths must contain positive integers")
    cases = default_operator_cases(
        widths,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
    )
    if args.dry_run:
        profiles = [
            {
                "name": case.name,
                "spec": vars(case.spec),
                "macs_per_sample": operator_macs(case),
                "int8_live_bytes_estimate": int8_live_bytes(case),
            }
            for case in cases
        ]
    else:
        profiles = [
            profile_operator(
                case,
                device=args.device,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            for case in cases
        ]
    return {
        "claim_scope": "host_fp32_operator_screen_not_int8_or_nrf52840_latency_or_task_quality",
        "dry_run": bool(args.dry_run),
        "device": args.device,
        "torch_version": torch.__version__,
        "profiles": profiles,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.sequence_length, args.repeats) <= 0 or args.warmup < 0:
        parser.error("batch/sequence/repeats must be positive and warmup non-negative")
    try:
        payload = run(args)
    except ValueError as error:
        parser.error(str(error))
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None and not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
