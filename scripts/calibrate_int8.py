#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.export.calibration import collect_activation_stats, write_activation_header, write_activation_json
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--out", default="firmware/nrf52840/generated/activation_scales_autorole.h")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    stats = collect_activation_stats(cfg, args.checkpoint, args.steps)
    write_activation_header(stats, args.out)
    if args.json_out:
        write_activation_json(stats, args.json_out)
    print(f"wrote {args.out} with {len(stats)} activation scales")


if __name__ == "__main__":
    main()
