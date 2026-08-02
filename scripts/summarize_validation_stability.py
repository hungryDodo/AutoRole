#!/usr/bin/env python3
"""Summarize paired validation blocks and a schedule-matched local baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.validation_stability import summarize_validation_stability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "reports": [str(path) for path in args.report],
        "out": str(args.out),
        "split": "val",
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return
    try:
        data = load_sensor_graph(args.processed)
        data_id = processed_fingerprint(args.processed)
        reports = [
            (str(path), json.loads(path.read_text(encoding="utf-8")))
            for path in args.report
        ]
        output = {
            **plan,
            "dry_run": False,
            "report_sha256": {
                str(path): sha256_file(path) for path in args.report
            },
            **summarize_validation_stability(
                data, reports, processed_fingerprint=data_id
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
