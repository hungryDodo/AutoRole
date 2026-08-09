#!/usr/bin/env python3
"""Convert a validated continuous-role trajectory binary into a C++ header."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.continuous_role_trajectory import render_trajectory_header


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        rendered = render_trajectory_header(args.manifest)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(
            f"trajectory_header={args.out} validated_manifest={args.manifest} "
            f"rendered_bytes={len(rendered.encode('utf-8'))}"
        )
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
