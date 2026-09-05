#!/usr/bin/env python3
"""Plan, acquire, or verify the pinned UWA development files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autorole.data.uwa_underground_farm_source import (
    DEFAULT_BOUNDARY,
    DEFAULT_DATA_ROOT,
    acquire_development,
    development_plan,
    verify_development,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--actual", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.actual:
        result = acquire_development(args.data_root, boundary_path=args.boundary)
    elif args.verify_only:
        result = verify_development(args.data_root, boundary_path=args.boundary)
    else:
        result = development_plan(args.boundary)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
