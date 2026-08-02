#!/usr/bin/env python3
"""Probe train-fitted causal neighbor value beyond allowed local history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.neighbor_regression import audit_causal_neighbor_regression
from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--min-train-samples", type=int, default=32)
    parser.add_argument("--min-val-samples", type=int, default=16)
    parser.add_argument("--min-rmse-reduction", type=float, default=0.01)
    parser.add_argument("--min-improved-node-fraction", type=float, default=2 / 3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "channel": args.channel,
        "min_train_samples": args.min_train_samples,
        "min_val_samples": args.min_val_samples,
        "min_rmse_reduction": args.min_rmse_reduction,
        "min_improved_node_fraction": args.min_improved_node_fraction,
        "out": str(args.out),
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return
    try:
        data = load_sensor_graph(args.processed)
        output = {
            **plan,
            "dry_run": False,
            "processed_fingerprint": processed_fingerprint(args.processed),
            **audit_causal_neighbor_regression(
                data,
                channel=args.channel,
                min_train_samples=args.min_train_samples,
                min_val_samples=args.min_val_samples,
                min_incremental_rmse_reduction=args.min_rmse_reduction,
                min_improved_node_fraction=args.min_improved_node_fraction,
            ),
        }
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
