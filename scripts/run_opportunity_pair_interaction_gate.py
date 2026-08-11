#!/usr/bin/env python3
"""Plan OPPORTUNITY v3; formal execution remains disabled by its frozen contract."""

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
    execute_gate,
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
            if args.write_dry_plan:
                raise ValueError("--execute and --write-dry-plan are mutually exclusive")
            if args.expected_plan_sha is None:
                raise ValueError("--execute requires --expected-plan-sha")
            result = execute_gate(
                contract,
                provenance,
                expected_plan_sha256=args.expected_plan_sha,
                expected_source_snapshot_sha256=args.expected_source_snapshot_sha,
                approval_path=args.approval_artifact,
                expected_approval_sha256=args.expected_approval_sha,
                expected_commit_sha=args.expected_commit_sha,
                runner_id=args.runner_id,
                data_root=args.data_root,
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
