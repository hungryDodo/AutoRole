#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


DEFAULT_PATTERNS = (
    "runs/*smoke*",
    "runs/_smoke",
    "data/processed/*smoke*",
    "data/processed/_smoke",
)


def discover(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(root.glob(pattern))
    return sorted({p for p in paths if p.exists()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove disposable smoke artifacts.")
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--yes", action="store_true", help="delete instead of dry-run")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    paths = discover(root, DEFAULT_PATTERNS)
    if not paths:
        print("no smoke artifacts found")
        return
    action = "deleting" if args.yes else "dry-run"
    print(f"{action} {len(paths)} smoke artifact path(s):")
    for path in paths:
        print(path.relative_to(root))
        if args.yes:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    if not args.yes:
        print("rerun with --yes to delete")


if __name__ == "__main__":
    main()
