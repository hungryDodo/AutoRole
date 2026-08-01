#!/usr/bin/env python3
"""Summarize causal per-fold checkpoint evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.evaluation_summary import summarize_cross_validation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["teacher", "student", "autorole", "qat"],
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "root": str(args.root.resolve()),
                    "run_prefix": args.run_prefix,
                    "folds": args.folds,
                    "stages": args.stages,
                    "seed": args.seed,
                    "split": args.split,
                    "out": str(args.out.resolve()),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    payload = summarize_cross_validation(
        args.root,
        run_prefix=args.run_prefix,
        folds=args.folds,
        stages=args.stages,
        seed=args.seed,
        split=args.split,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
