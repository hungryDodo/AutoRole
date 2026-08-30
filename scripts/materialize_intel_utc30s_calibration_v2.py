#!/usr/bin/env python3
"""Materialize all-train-block Intel UTC-30s Q7 calibration v2."""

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

from autorole.data.intel_utc30s_calibration_v2 import (  # noqa: E402
    IntelUtc30sCalibrationV2Config,
    materialize_intel_utc30s_calibration_v2,
)


def _load_contract(path: Path) -> tuple[str, IntelUtc30sCalibrationV2Config]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "autorole.intel-utc30s-calibration-contract.v2":
        raise ValueError("contract schema mismatch")
    contract_id = payload.get("contract_id")
    if not isinstance(contract_id, str) or not contract_id:
        raise ValueError("contract_id must be non-empty text")
    raw = payload.get("materialization")
    if not isinstance(raw, dict):
        raise ValueError("materialization must be an object")
    converted = dict(raw)
    for key in ("replay_train_blocks", "validation_blocks"):
        converted[key] = tuple(tuple(row) for row in converted[key])
    return contract_id, IntelUtc30sCalibrationV2Config(**converted)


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
            "fit_block_scope": "all_125_train_blocks",
            "replay_train_blocks": config.replay_train_blocks,
            "validation_blocks": config.validation_blocks,
            "test_blocks": [],
            "test_payload_values_parsed": False,
            "validation_saturation_stop": config.validation_saturation_stop,
            "trigger_executed": False,
        }, sort_keys=True))
        return 0
    report = materialize_intel_utc30s_calibration_v2(config, project_root=ROOT)
    run = {
        "schema": "autorole.intel-utc30s-all-train-q7.run.v2",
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
            "calibration": report["calibration"],
            "replay": report["replay"],
            "test_boundary": report["test_boundary"],
            "admission": report["admission"],
            "claim_boundary": report["claim_boundary"],
        },
    }
    output = ROOT / config.output_path
    (output / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output_path": config.output_path,
        "source": report["source"],
        "calibration": report["calibration"],
        "replay_saturation": {
            split: report["replay"][split]["saturation_fraction_by_channel"]
            for split in ("train", "val")
        },
        "test_boundary": report["test_boundary"],
        "admission": report["admission"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
