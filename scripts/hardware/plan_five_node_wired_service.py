#!/usr/bin/env python3
"""Render a hardware-free, hash-bound five-node wired-service plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autorole.hardware.wired_service_orchestrator import (
    ExactServiceBinding,
    WiredServiceNode,
    WiredServicePlan,
    wired_service_dry_plan,
)


def load_plan(path: Path) -> WiredServicePlan:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if set(payload) != {"nodes", "exact_service"}:
        raise ValueError("plan must contain exactly nodes and exact_service")
    nodes = payload["nodes"]
    if not isinstance(nodes, list):
        raise ValueError("nodes must be a list")
    return WiredServicePlan(
        nodes=tuple(WiredServiceNode(**node) for node in nodes),
        exact_service=ExactServiceBinding(**payload["exact_service"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", default=True)
    args = parser.parse_args()
    try:
        print(json.dumps(wired_service_dry_plan(load_plan(args.plan)), indent=2, sort_keys=True))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
