#!/usr/bin/env python3
"""Read-only G2e validator correcting JSON object-order normalization.

The frozen v1 publisher serializes objects with ``sort_keys=True`` while its
retained-output validator incorrectly requires the in-memory insertion order of
``raw_costs``.  This independent validator changes no runner, contract, output,
metric, threshold, or decision.  It restores the declared cost-field order
before calling the frozen report recomputation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.experiment.g2e_gate_publication import (
    OUTPUT_FILES,
    _read_json,
    _read_jsonl,
    _sha256,
    _validate_checkpoint_state,
)
from autorole.experiment.g2e_gate_spec import validation_roster_report
from autorole.experiment.g2e_gate_validation import build_report
from autorole.experiment.g2e_two_stage_runtime import RAW_COST_NAMES


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_output(path: Path) -> dict[str, object]:
    target = Path(path)
    _require(target.is_dir() and not target.is_symlink(), "output must be a real directory")
    _require(
        tuple(sorted(row.name for row in target.iterdir())) == OUTPUT_FILES,
        "retained output file roster changed",
    )
    checkpoints = _read_json(target / "checkpoints.json")
    primary_rows = _read_jsonl(target / "episodes.jsonl")
    route_rows = _read_jsonl(target / "route_roll.jsonl")
    retained_result = _read_json(target / "result.json")
    _require(
        isinstance(checkpoints, list)
        and all(isinstance(row, dict) for row in checkpoints)
        and isinstance(retained_result, dict),
        "retained publication schema changed",
    )
    for row in checkpoints:
        _validate_checkpoint_state(row)
    for row in primary_rows:
        costs = row.get("raw_costs")
        _require(
            isinstance(costs, dict) and set(costs) == set(RAW_COST_NAMES),
            "primary cost-field set changed",
        )
        row["raw_costs"] = {name: costs[name] for name in RAW_COST_NAMES}
    training_hashes = {str(row.get("training_collection_sha256")) for row in checkpoints}
    selection_hashes = {str(row.get("selection_collection_sha256")) for row in checkpoints}
    _require(
        len(training_hashes) == len(selection_hashes) == 1,
        "checkpoint data collection hashes disagree",
    )
    recomputed = build_report(primary_rows, route_rows, checkpoints)
    recomputed.update(
        {
            "training_collection_sha256": next(iter(training_hashes)),
            "selection_collection_sha256": next(iter(selection_hashes)),
            "roster_preflight": validation_roster_report(),
        }
    )
    _require(recomputed == retained_result, "retained G2e result does not recompute")
    return {
        "validator": "g2e_postrun_json_order_normalization_v2",
        "decision": recomputed["decision"],
        "files": {
            name: {
                "bytes": (target / name).stat().st_size,
                "sha256": _sha256(target / name),
            }
            for name in OUTPUT_FILES
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    print(json.dumps(validate_output(output), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
