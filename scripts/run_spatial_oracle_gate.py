#!/usr/bin/env python3
"""Plan or execute the frozen Indoor Fire dynamic-K oracle gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.spatial_oracle_gate import (
    execute_spatial_oracle_gate,
    load_spatial_oracle_contract,
    spatial_oracle_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/indoor_fire_spatial_oracle_gate_v1.yaml"),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        contract, provenance = load_spatial_oracle_contract(args.contract)
        result = (
            execute_spatial_oracle_gate(contract, provenance)
            if args.execute
            else {**spatial_oracle_plan(contract, provenance), "dry_run": True}
        )
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
