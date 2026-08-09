#!/usr/bin/env python3
"""Plan or execute the frozen MetroPT temporal-reporter gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.temporal_reporter_contract import (
    execute_temporal_reporter_gate,
    load_temporal_reporter_contract,
    temporal_reporter_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/metropt_temporal_reporter_gate_v1.yaml"),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        contract, provenance = load_temporal_reporter_contract(args.contract)
        result = (
            execute_temporal_reporter_gate(contract, provenance)
            if args.execute
            else {**temporal_reporter_plan(contract, provenance), "dry_run": True}
        )
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
