#!/usr/bin/env python3
"""Compare train/validation event features without consulting held-out test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.event_probe import audit_event_feature_invariance
from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--channel", type=int)
    parser.add_argument("--ema-alpha", type=float, nargs="+", default=(0.001, 0.01, 0.05, 0.2))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "channel": args.channel,
        "ema_alphas": list(args.ema_alpha),
        "out": None if args.out is None else str(args.out),
        "split_scope": ["train", "val"],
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
            **audit_event_feature_invariance(
                data, channel=args.channel, ema_alphas=args.ema_alpha
            ),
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
