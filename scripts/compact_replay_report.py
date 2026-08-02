#!/usr/bin/env python3
"""Remove embedded replay episodes from an existing exploratory report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.checkpoints import sha256_file
from autorole.train.replay_reporting import compact_replay_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(
            json.dumps(
                {"report": str(args.report), "out": str(args.out), "dry_run": True},
                indent=2,
                sort_keys=True,
            )
        )
        return
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        output = compact_replay_report(
            report,
            source=str(args.report),
            source_sha256=sha256_file(args.report),
        )
    except (json.JSONDecodeError, OSError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(json.dumps({"out": str(args.out), "bytes": len(rendered)}, sort_keys=True))


if __name__ == "__main__":
    main()
