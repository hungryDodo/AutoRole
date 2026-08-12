#!/usr/bin/env python3
"""Print the frozen N1 pretraining plan; this command never reads data or writes output."""

from __future__ import annotations

import argparse
import json

from autorole.experiment.n1_anchor_pretraining_contract import (
    build_n1_anchor_pretraining_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build_n1_anchor_pretraining_contract(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
