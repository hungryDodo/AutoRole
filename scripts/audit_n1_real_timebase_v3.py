#!/usr/bin/env python3
"""Print the deterministic read-only N1 v3 real-timebase audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from autorole.data.n1_real_timebase_v3 import audit_real_timebase_v3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("indoor_fire", "intel_lab"), required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.execute:
        raise PermissionError("N1 v3 materialization and training remain disabled")
    report = audit_real_timebase_v3(args.dataset, data_root=args.data_root)
    print(json.dumps(
        report, sort_keys=True, indent=2 if args.pretty else None,
        ensure_ascii=False, allow_nan=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
