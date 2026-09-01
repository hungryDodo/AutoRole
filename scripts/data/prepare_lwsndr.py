#!/usr/bin/env python
"""Placeholder converter for LWSNDR.

See docs/datasets.md for expected columns. This script validates the converted
CSV and writes a compressed npz.
"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import argparse
from pathlib import Path
import numpy as np

from autorole.data.lwsndr import load_lwsndr
from autorole.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default="data/processed/lwsndr")
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        x, mask, labels = load_lwsndr(cfg)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "lwsndr_tensor.npz", x=x, mask=mask, labels=labels)
    print(f"wrote {out / 'lwsndr_tensor.npz'}")


if __name__ == "__main__":
    main()
