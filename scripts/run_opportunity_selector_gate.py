#!/usr/bin/env python3
"""Print the source-bound dry plan for the OPPORTUNITY local selector gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.opportunity_selector_contract import (  # noqa: E402
    load_opportunity_selector_contract,
    opportunity_selector_plan,
)
from autorole.train.opportunity_selector_run import (  # noqa: E402
    execute_opportunity_selector_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "configs/experiments/opportunity_local_selector_gate_v1.yaml",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--expected-source-snapshot-sha")
    args = parser.parse_args()
    try:
        contract, provenance = load_opportunity_selector_contract(args.contract)
        if args.execute:
            if args.expected_source_snapshot_sha is None:
                raise ValueError("--execute requires --expected-source-snapshot-sha")
            result = execute_opportunity_selector_gate(
                contract,
                provenance,
                expected_source_snapshot_sha256=args.expected_source_snapshot_sha,
            )
        else:
            result = {
                **opportunity_selector_plan(contract, provenance),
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
