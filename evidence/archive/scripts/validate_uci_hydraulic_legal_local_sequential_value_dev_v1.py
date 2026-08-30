#!/usr/bin/env python3
"""Independently recompute a retained UCI sequential-value decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.experiment.uci_hydraulic_sequential_value_publication import validate_output
from autorole.experiment.uci_hydraulic_sequential_value_spec import load_spec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    spec = load_spec()
    report = validate_output(output, gates=spec["terminal_gates"])
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
