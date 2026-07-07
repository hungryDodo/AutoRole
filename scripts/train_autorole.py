#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from autorole.train.smoke import train_smoke
from autorole.utils.config import load_config


def main():
    p = argparse.ArgumentParser(description="Smoke-only AutoRole training wrapper.")
    p.add_argument("--config", required=True); p.add_argument("--processed", required=True)
    p.add_argument("--out", required=True); p.add_argument("--max-batches", type=int, default=2)
    p.add_argument("--device", default="cpu"); p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    rows = train_smoke("autorole", cfg, args.processed, args.out, args.max_batches, args.device)
    print(f"wrote disposable smoke run {args.out}/autorole.pt rows={len(rows)}")


if __name__ == "__main__":
    main()
