#!/usr/bin/env python3
"""Print the deterministic, data-free N0 structural registry; this command never writes."""

from __future__ import annotations

import json

from autorole.experiment.multistage_n0_structure_registry import build_n0_structure_registry
from autorole.experiment.multistage_nas_marl_contract import load_multistage_contract


def main() -> int:
    print(json.dumps(build_n0_structure_registry(load_multistage_contract()["contract"]), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
