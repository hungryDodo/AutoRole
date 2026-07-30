#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
from autorole.export.int8_export import export_model_header
from autorole.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default="firmware/nrf52840/generated/weights_autorole.h")
    args = parser.parse_args()
    cfg = load_config(args.config)
    export_model_header(cfg, args.checkpoint, args.out)
    print(f"wrote {args.out} (QAT checkpoints are integer-parity verified automatically)")


if __name__ == "__main__":
    main()
