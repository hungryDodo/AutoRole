#!/usr/bin/env python3
"""Validate and print the non-actuating continuous-role PPK2 experiment plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.continuous_energy_plan import load_continuous_energy_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/continuous_role_energy_v1.yaml"),
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        plan = load_continuous_energy_plan(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    text = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
