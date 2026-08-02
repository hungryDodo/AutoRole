#!/usr/bin/env python3
"""Summarize paired float, direct-PTQ, and QAT reconstruction reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.checkpoints import sha256_file
from autorole.train.reconstruction_reporting import (
    summarize_reconstruction_quantization,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for group in ("float", "ptq", "qat"):
        parser.add_argument(f"--{group}-report", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = {
        group: list(getattr(args, f"{group}_report"))
        for group in ("float", "ptq", "qat")
    }
    if args.dry_run:
        print(json.dumps({"reports": paths, "out": args.out, "dry_run": True}, default=str))
        return
    try:
        grouped = {
            group: [
                (
                    str(path),
                    sha256_file(path),
                    json.loads(path.read_text(encoding="utf-8")),
                )
                for path in group_paths
            ]
            for group, group_paths in paths.items()
        }
        output = {
            "reports": {group: [str(path) for path in values] for group, values in paths.items()},
            "out": str(args.out),
            "dry_run": False,
            **summarize_reconstruction_quantization(grouped),
        }
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
