#!/usr/bin/env python3
"""Fetch only Room Climate locations A/B from the pinned upstream Git tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.room_climate_source import (  # noqa: E402
    DEFAULT_BOUNDARY,
    DEFAULT_DATA_ROOT,
    acquire_development,
    development_plan,
    fetch_tree,
    load_boundary,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--actual", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    boundary = load_boundary(args.config)
    tree = fetch_tree(boundary)
    result = (
        acquire_development(boundary, tree, root=args.root, workers=args.workers)
        if args.actual
        else development_plan(boundary, tree)
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
