#!/usr/bin/env python3
"""Read-only validation for the frozen multistage NAS/pretraining/MARL design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autorole.experiment.multistage_nas_marl_contract import (
    CONTRACT_PATH,
    load_multistage_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    args = parser.parse_args()
    report = load_multistage_contract(args.contract)
    report.pop("contract")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
