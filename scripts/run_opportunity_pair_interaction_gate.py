#!/usr/bin/env python3
"""Plan OPPORTUNITY v3; formal execution is reserved for its capture runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.opportunity_pair_interaction_lifecycle import (  # noqa: E402
    DEFAULT_CONTRACT,
    build_dry_plan,
    load_contract,
    plan_sha256,
    write_json_create_once,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--write-dry-plan", help="create-once path below runs/opportunity/_exploratory")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--expected-plan-sha")
    parser.add_argument("--expected-source-snapshot-sha")
    parser.add_argument("--approval-artifact")
    parser.add_argument("--expected-approval-sha")
    parser.add_argument("--expected-commit-sha")
    parser.add_argument("--runner-id")
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    try:
        contract, provenance = load_contract(args.contract)
        if args.execute:
            raise ValueError(
                "formal execution requires "
                "scripts/capture_opportunity_pair_interaction_gate.py"
            )
        else:
            plan = build_dry_plan(contract, provenance, args.runner_id)
            result = {**plan, "plan_sha256": plan_sha256(plan), "dry_run": True}
            if args.write_dry_plan:
                write_json_create_once(args.write_dry_plan, result)
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
