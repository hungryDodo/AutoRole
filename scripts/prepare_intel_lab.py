#!/usr/bin/env python
"""Normalize Intel Berkeley Lab raw data into tensors.

This script intentionally does not download data automatically. Put the raw file
under `data/raw/intel_lab/` and run this script.
"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
from pathlib import Path
import numpy as np

from autorole.data.intel_lab import load_raw_table, table_to_tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw/intel_lab")
    parser.add_argument("--out-dir", default="data/processed/intel_lab")
    args = parser.parse_args()
    try:
        df = load_raw_table(args.raw_dir)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    x, mask, positions = table_to_tensor(df)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "intel_lab_tensor.npz", x=x, mask=mask, positions=positions)
    print(f"wrote {out / 'intel_lab_tensor.npz'}")


if __name__ == "__main__":
    main()
