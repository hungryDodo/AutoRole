#!/usr/bin/env python3
"""Plan or execute the frozen KAIST persistent target-dropout gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.kaist_dropout_contract import (  # noqa: E402
    execute_kaist_dropout_gate,
    kaist_dropout_plan,
    load_kaist_dropout_contract,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/kaist_persistent_dropout_gate_v1.yaml"),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        contract, provenance = load_kaist_dropout_contract(args.contract)
        result = (
            execute_kaist_dropout_gate(contract, provenance)
            if args.execute
            else {**kaist_dropout_plan(contract, provenance), "dry_run": True}
        )
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
