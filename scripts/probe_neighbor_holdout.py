#!/usr/bin/env python3
"""Probe validation-only one-hop recovery after rotating local signal holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.neighbor_holdout import audit_neighbor_signal_holdout
from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--fraction", type=float, nargs="+", default=(0.25, 0.5))
    parser.add_argument("--seed", type=int, nargs="+", default=(7, 13, 23))
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument(
        "--channel",
        type=int,
        help="explicit signal channel; otherwise use event-injection provenance",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "fractions": list(args.fraction),
        "seeds": list(args.seed),
        "horizon": args.horizon,
        "channel": args.channel,
        "out": str(args.out),
        "split": "val",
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
            **audit_neighbor_signal_holdout(
                data,
                fractions=args.fraction,
                seeds=args.seed,
                horizon=args.horizon,
                channel=args.channel,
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
