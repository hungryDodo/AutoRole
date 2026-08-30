#!/usr/bin/env python3
"""Materialize the bounded Intel UTC-30s exploratory data child."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.intel_utc30s_exploratory import (  # noqa: E402
    IntelUtc30sConfig,
    materialize_intel_utc30s,
)


def _load_contract(path: Path) -> tuple[str, IntelUtc30sConfig]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "autorole.intel-utc30s-exploratory-contract.v1":
        raise ValueError("contract schema mismatch")
    contract_id = payload.get("contract_id")
    if not isinstance(contract_id, str) or not contract_id:
        raise ValueError("contract_id must be non-empty text")
    raw = payload.get("materialization")
    if not isinstance(raw, dict):
        raise ValueError("materialization must be an object")
    converted = dict(raw)
    converted["train_blocks"] = tuple(tuple(row) for row in converted["train_blocks"])
    converted["validation_blocks"] = tuple(
        tuple(row) for row in converted["validation_blocks"]
    )
    return contract_id, IntelUtc30sConfig(**converted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract_id, config = _load_contract(args.contract)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps({
            "contract_id": contract_id,
            "ready": True,
            "writes_output": False,
            "output_path": config.output_path,
            "train_blocks": config.train_blocks,
            "validation_blocks": config.validation_blocks,
            "test_blocks": [],
            "test_payload_values_parsed": False,
        }, sort_keys=True))
        return 0
    report = materialize_intel_utc30s(config, project_root=ROOT)
    run = {
        "schema": "autorole.intel-utc30s-reset-safe.run.v1",
        "contract_id": contract_id,
        "contract_path": args.contract.as_posix(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True,
            capture_output=True,
        ).stdout.strip(),
        "command": " ".join(shlex.quote(item) for item in sys.argv),
        "summary": {
            "source": report["source"],
            "splits": report["splits"],
            "normalization": report["normalization"],
            "test_boundary": report["test_boundary"],
            "claim_boundary": report["claim_boundary"],
        },
    }
    output = ROOT / config.output_path
    (output / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output_path": config.output_path,
        "train_block_count": len(config.train_blocks),
        "validation_block_count": len(config.validation_blocks),
        "source": report["source"],
        "normalization": report["normalization"],
        "test_boundary": report["test_boundary"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
