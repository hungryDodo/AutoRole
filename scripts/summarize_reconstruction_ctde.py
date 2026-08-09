#!/usr/bin/env python3
"""Aggregate the complete frozen reconstruction-CTDE matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.reconstruction_ctde_reporting import summarize_reconstruction_ctde


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/uci_ps1_reconstruction_ctde_v1.yaml"),
    )
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    contract_bytes = args.contract.read_bytes()
    contract = yaml.safe_load(contract_bytes) or {}
    if contract.get("schema") != "autorole.reconstruction-ctde-experiment":
        parser.error("unsupported reconstruction CTDE contract")
    contract_sha = hashlib.sha256(contract_bytes).hexdigest()
    plan = {
        "contract": str(args.contract),
        "contract_sha256": contract_sha,
        "inputs": [str(path) for path in args.inputs],
        "out": str(args.out),
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    try:
        reports = [
            (str(path), _sha256(path), json.loads(path.read_text(encoding="utf-8")))
            for path in args.inputs
        ]
        summary = summarize_reconstruction_ctde(
            reports,
            contract_sha256=contract_sha,
            expected_seeds=contract["budget"]["seeds"],
            expected_coefficients=contract["resource"]["coefficients"],
            rmse_noninferiority_margin=float(
                contract["metrics"]["rmse_noninferiority_relative_to_all_on"]
            ),
            minimum_seed_wins=int(contract["acceptance"]["minimum_seed_wins"]),
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
