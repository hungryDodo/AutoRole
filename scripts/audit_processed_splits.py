#!/usr/bin/env python3
"""Audit processed train/validation distributions without opening test by default."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.split_audit import audit_sensor_graph_splits
from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "splits": list(args.splits),
        "out": None if args.out is None else str(args.out),
        "default_scope": "train_and_validation_only",
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return
    try:
        data = load_sensor_graph(args.processed)
        report = {
            **plan,
            "dry_run": False,
            "processed_fingerprint": processed_fingerprint(args.processed),
            **audit_sensor_graph_splits(data, args.splits),
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
