#!/usr/bin/env python3
"""Dry-plan or execute the frozen switched-reliability mechanism gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.switched_reliability_contract import (  # noqa: E402
    execute_switched_reliability_gate,
    load_switched_reliability_contract,
    switched_reliability_plan,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "configs/experiments/switched_reliability_gate_v1.yaml",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        contract, provenance = load_switched_reliability_contract(args.contract)
        result = (
            execute_switched_reliability_gate(contract, provenance)
            if args.execute
            else {**switched_reliability_plan(contract, provenance), "dry_run": True}
        )
    except (OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
