#!/usr/bin/env python3
"""Read-only dry planner for real N1 Indoor/Intel prepared-v2 sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from autorole.data.n1_prepared_v2_publication import execute_real_publication
from autorole.data.n1_real_prepare import build_real_dry_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate fixed real sources and print an exact no-write prepared-v2 plan.",
    )
    parser.add_argument("--dataset", choices=("indoor_fire", "intel_lab"), required=True)
    parser.add_argument(
        "--data-root", type=Path, default=None,
        help="Optional assertion of the already configured canonical data root.",
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="Reserved; currently fails closed before opening source or output paths.",
    )
    parser.add_argument("--pretty", action="store_true", help="Indent the JSON dry-plan output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.execute:
        execute_real_publication(args.dataset, data_root=args.data_root)
    report = build_real_dry_plan(args.dataset, data_root=args.data_root)
    print(json.dumps(report, sort_keys=True, indent=2 if args.pretty else None, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
