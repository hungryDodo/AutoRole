#!/usr/bin/env python3
"""Dry-check or create once an independently reviewed OPPORTUNITY v3 approval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.opportunity_pair_interaction_approval import (  # noqa: E402
    build_approval_candidate,
    check_approval,
    write_approval_create_once,
)
from autorole.train.opportunity_pair_interaction_contract import (  # noqa: E402
    AUTHORIZED_CONTRACT,
    REQUIRED_APPROVAL,
    load_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=AUTHORIZED_CONTRACT)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--expected-plan-sha", required=True)
    parser.add_argument("--expected-source-snapshot-sha", required=True)
    parser.add_argument("--expected-commit-sha", required=True)
    parser.add_argument("--expected-runner-id", required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write-approval")
    action.add_argument("--check-approval")
    parser.add_argument("--expected-approval-sha")
    args = parser.parse_args()
    try:
        contract, provenance = load_contract(args.contract)
        candidate = build_approval_candidate(
            contract,
            provenance,
            reviewer=args.reviewer,
            expected_plan_sha256=args.expected_plan_sha,
            expected_source_snapshot_sha256=args.expected_source_snapshot_sha,
            expected_commit_sha=args.expected_commit_sha,
            expected_runner_id=args.expected_runner_id,
        )
        result: dict[str, object] = candidate
        if args.write_approval:
            write_approval_create_once(args.write_approval, candidate["document"])
            plan = candidate["document"]["approved_plan"] | {
                "execution_approval": REQUIRED_APPROVAL
            }
            evidence = check_approval(
                args.write_approval,
                plan=plan,
                expected_sha256=candidate["approval_sha256"],
            )
            result = {**candidate, "write_performed": True, "evidence": evidence}
        elif args.check_approval:
            if args.expected_approval_sha is None:
                raise ValueError("--check-approval requires --expected-approval-sha")
            plan = candidate["document"]["approved_plan"] | {
                "execution_approval": REQUIRED_APPROVAL
            }
            evidence = check_approval(
                args.check_approval,
                plan=plan,
                expected_sha256=args.expected_approval_sha,
            )
            result = {**candidate, "checked_evidence": evidence}
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
