#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
from autorole.train.stages import train_student
from autorole.utils.config import apply_overrides, load_config
from autorole.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", default="outputs/stage2_student.pt")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    seed_everything(int(cfg.get("seed", 0)))
    train_student(cfg, epochs=args.epochs, out_path=args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
