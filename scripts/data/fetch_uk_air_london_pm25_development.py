#!/usr/bin/env python3
"""Plan, fetch, or verify only the frozen UK-AIR development years."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.uk_air_london_pm25 import load_uk_air_london_pm25  # noqa: E402
from autorole.data.uk_air_london_pm25_source import (  # noqa: E402
    DEFAULT_BOUNDARY,
    DEFAULT_DATA_ROOT,
    DEFAULT_SOURCES,
    acquire_development,
    development_plan,
    load_boundary,
    load_source_catalog,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--actual", action="store_true", help="fetch or verify development files")
    mode.add_argument("--verify-only", action="store_true", help="verify and parse local development files")
    args = parser.parse_args(argv)

    load_source_catalog(args.sources)
    boundary = load_boundary(args.config)
    if args.verify_only:
        trace = load_uk_air_london_pm25(boundary, root=args.root)
        result = {
            "source": "uk_air_london_pm25",
            "verified": True,
            "rows": len(trace.timestamps),
            "observed_cells": trace.audit["observed_cells"],
            "missing_cells": trace.audit["missing_cells"],
            "held_values_opened": False,
            "uses_network": False,
            "writes_output": False,
        }
    elif args.actual:
        result = acquire_development(boundary, root=args.root)
    else:
        result = development_plan(boundary)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
