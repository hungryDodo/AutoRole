#!/usr/bin/env python3
"""Validate and print the non-executable G2b headroom metric design."""

from __future__ import annotations

import argparse
import json

from autorole.experiment.g2b_headroom_metric_contract import (
    load_headroom_metric_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate the non-executable G2b headroom metric design."
    )
    parser.parse_args()
    report = load_headroom_metric_contract()
    summary = {key: value for key, value in report.items() if key != "contract"}
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
