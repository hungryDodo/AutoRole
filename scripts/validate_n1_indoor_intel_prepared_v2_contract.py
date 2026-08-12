#!/usr/bin/env python3
"""Validate the N1 Indoor/Intel prepared-v2 design without opening data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from autorole.experiment.n1_indoor_intel_prepared_v2_contract import build_contract


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _status() -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=PROJECT_ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.execute or args.write:
        parser.error("this design-only validator cannot execute or write")
    before = _status()
    contract = build_contract()
    if _status() != before:
        raise RuntimeError("design validator changed the worktree")
    print(json.dumps(contract, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
