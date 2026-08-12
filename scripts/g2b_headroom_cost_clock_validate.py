#!/usr/bin/env python3
"""Validate the write-free G2b synthetic cost/clock design contract."""

from __future__ import annotations

import argparse
import json

from autorole.experiment.g2b_headroom_cost_clock_contract import (
    EXPECTED_CONTRACT_SHA256,
    EXPECTED_SEMANTIC_SHA256,
    load_g2b_headroom_cost_clock_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    contract = load_g2b_headroom_cost_clock_contract()
    print(json.dumps({
        "claim": contract["claim"],
        "contract_id": contract["contract_id"],
        "execute_authorized": contract["execution"]["execute_authorized"],
        "raw_sha256": EXPECTED_CONTRACT_SHA256,
        "ready_to_execute": contract["execution"]["ready_to_execute"],
        "semantic_sha256": EXPECTED_SEMANTIC_SHA256,
    }, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
