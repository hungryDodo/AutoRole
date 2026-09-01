#!/usr/bin/env python3
"""Summarize deployable reconstruction message ablations across seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.checkpoints import sha256_file
from autorole.train.reconstruction_reporting import summarize_reconstruction_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "reports": [str(path) for path in args.report],
                    "out": str(args.out),
                    "dry_run": True,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    try:
        reports = [
            (
                str(path),
                sha256_file(path),
                json.loads(path.read_text(encoding="utf-8")),
            )
            for path in args.report
        ]
        output = {
            "reports": [str(path) for path in args.report],
            "out": str(args.out),
            "dry_run": False,
            **summarize_reconstruction_ablation(reports),
        }
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
