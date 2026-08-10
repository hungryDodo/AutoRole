#!/usr/bin/env python3
"""Print the write-free pending plan for residual selector v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.opportunity_residual_contract import (  # noqa: E402
    load_opportunity_residual_contract,
    opportunity_residual_plan,
)
from autorole.train.opportunity_residual_run import (  # noqa: E402
    execute_opportunity_residual_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=ROOT / "configs/experiments/opportunity_residual_selector_gate_v2.yaml")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--expected-source-snapshot-sha")
    args = parser.parse_args()
    try:
        contract, provenance = load_opportunity_residual_contract(args.contract)
        if args.execute:
            if args.expected_source_snapshot_sha is None:
                raise ValueError("--execute requires --expected-source-snapshot-sha")
            result = execute_opportunity_residual_gate(
                contract, provenance,
                expected_source_snapshot_sha256=args.expected_source_snapshot_sha,
            )
        else:
            result = {**opportunity_residual_plan(contract, provenance), "dry_run": True}
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
