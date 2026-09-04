#!/usr/bin/env python3
"""Plan or fetch only Sample00/01 from the Indoor Spatial Patterns dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.indoor_spatial_patterns_source import (  # noqa: E402
    DEFAULT_BOUNDARY,
    DEFAULT_DATA_ROOT,
    DEFAULT_SOURCES,
    acquire_development,
    development_plan,
    load_boundary,
    load_source_catalog,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args()

    load_source_catalog(args.sources)
    boundary = load_boundary(args.config)
    result = acquire_development(boundary, root=args.root) if args.actual else development_plan(boundary)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
