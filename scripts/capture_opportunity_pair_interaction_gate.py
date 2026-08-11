#!/usr/bin/env python3
"""Dry-check or formally capture the sole authorized OPPORTUNITY v3 attempt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.opportunity_pair_interaction_capture import (  # noqa: E402
    build_capture_intent,
    execute_formal_capture,
)
from autorole.train.opportunity_pair_interaction_contract import (  # noqa: E402
    AUTHORIZED_CONTRACT,
    load_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=AUTHORIZED_CONTRACT)
    parser.add_argument("--expected-plan-sha", required=True)
    parser.add_argument("--expected-source-snapshot-sha", required=True)
    parser.add_argument("--approval-artifact", required=True)
    parser.add_argument("--expected-approval-sha", required=True)
    parser.add_argument("--expected-commit-sha", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    bindings = {
        "expected_plan_sha256": args.expected_plan_sha,
        "expected_source_snapshot_sha256": args.expected_source_snapshot_sha,
        "approval_path": args.approval_artifact,
        "expected_approval_sha256": args.expected_approval_sha,
        "expected_commit_sha": args.expected_commit_sha,
    }
    try:
        contract, provenance = load_contract(args.contract)
        if args.execute:
            code, stdout, stderr, _ = execute_formal_capture(
                contract, provenance, **bindings
            )
            sys.stdout.buffer.write(stdout)
            sys.stderr.buffer.write(stderr)
            return code
        result = build_capture_intent(contract, provenance, **bindings)
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
