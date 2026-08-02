#!/usr/bin/env python3
"""Summarize paired float/PTQ/QAT-v2/task-scale-v3 reconstruction reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.checkpoints import sha256_file
from autorole.train.reconstruction_scale_reporting import (
    summarize_reconstruction_task_scale,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for group in ("float", "ptq", "qat", "task-scale"):
        parser.add_argument(f"--{group}-report", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = {
        group.replace("-", "_"): list(getattr(args, f"{group.replace('-', '_')}_report"))
        for group in ("float", "ptq", "qat", "task-scale")
    }
    input_paths = [path.resolve() for values in paths.values() for path in values]
    if len(set(input_paths)) != len(input_paths):
        parser.error("input reconstruction reports must be distinct")
    if args.out.resolve() in input_paths:
        parser.error("--out must differ from every input report")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "reports": paths,
                    "out": args.out,
                    "replace": args.replace,
                    "dry_run": True,
                },
                default=str,
            )
        )
        return
    if args.out.exists() and not args.replace:
        parser.error("refusing to overwrite --out without --replace")
    try:
        grouped = {
            group: [
                (str(path), sha256_file(path), json.loads(path.read_text(encoding="utf-8")))
                for path in group_paths
            ]
            for group, group_paths in paths.items()
        }
        output = {
            "input_reports": {
                group: [
                    {
                        "path": str(Path(path).resolve()),
                        "size_bytes": Path(path).stat().st_size,
                        "sha256": report_sha256,
                    }
                    for path, report_sha256, _ in values
                ]
                for group, values in grouped.items()
            },
            **summarize_reconstruction_task_scale(grouped),
        }
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{args.out.name}.", dir=args.out.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(rendered.encode("utf-8"))
        temporary.replace(args.out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(rendered, end="")


if __name__ == "__main__":
    main()
