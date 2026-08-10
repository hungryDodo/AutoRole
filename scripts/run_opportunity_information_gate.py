#!/usr/bin/env python3
"""Dry-plan, train-prepare, or execute the frozen OPPORTUNITY information gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.opportunity_information_contract import (  # noqa: E402
    load_opportunity_information_contract,
    opportunity_information_plan,
)
from autorole.train.opportunity_information_run import (  # noqa: E402
    execute_opportunity_information_gate,
    prepare_opportunity_information_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "configs/experiments/opportunity_information_gate_v1.yaml",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        contract, provenance = load_opportunity_information_contract(args.contract)
        if args.prepare:
            result = prepare_opportunity_information_gate(contract, provenance)
        elif args.execute:
            result = execute_opportunity_information_gate(contract, provenance)
        else:
            result = {
                **opportunity_information_plan(contract, provenance),
                "dry_run": True,
                "archive_members_opened": False,
            }
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
