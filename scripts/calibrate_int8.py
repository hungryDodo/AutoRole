#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.export.calibration import (
    collect_activation_stats,
    collect_input_q7_diagnostics,
    write_activation_header,
    write_activation_json,
    write_input_q7_diagnostics,
)
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--processed",
        default=None,
        help="Optional processed SensorGraphData; uses reset-safe train sequences.",
    )
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--out", default="firmware/nrf52840/generated/activation_scales_autorole.h")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--input-diagnostics-out", default=None)
    parser.add_argument("--diagnostic-split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()

    cfg = load_config(args.config)
    stats = collect_activation_stats(
        cfg, args.checkpoint, args.steps, processed=args.processed
    )
    write_activation_header(stats, args.out)
    if args.json_out:
        write_activation_json(stats, args.json_out)
    if args.input_diagnostics_out:
        if args.processed is None:
            parser.error("--input-diagnostics-out requires --processed")
        report = collect_input_q7_diagnostics(
            args.processed, split=args.diagnostic_split
        )
        write_input_q7_diagnostics(report, args.input_diagnostics_out)
    print(f"wrote {args.out} with {len(stats)} activation scales")


if __name__ == "__main__":
    main()
