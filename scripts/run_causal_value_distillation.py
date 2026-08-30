#!/usr/bin/env python3
"""Run soft-value ranking distillation on the legal causal field task."""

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

from autorole.sim.causal_value_distillation import (  # noqa: E402
    ValueDistillationConfig,
    run_value_distillation,
)


def _load_contract(path: Path) -> tuple[str, ValueDistillationConfig]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    contract_id = payload.get("contract_id")
    if not isinstance(contract_id, str) or not contract_id:
        raise ValueError("contract_id must be a non-empty string")
    if payload.get("schema") != "autorole.causal-value-distillation-contract.v1":
        raise ValueError("contract schema mismatch")
    raw = payload.get("experiment")
    if not isinstance(raw, dict):
        raise ValueError("experiment must be an object")
    converted = dict(raw)
    for key in ("train_seeds", "validation_seeds", "student_kinds"):
        if key in converted:
            converted[key] = tuple(converted[key])
    return contract_id, ValueDistillationConfig(**converted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract_id, config = _load_contract(args.contract)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        parser.error(str(error))

    if args.dry_run:
        print(
            json.dumps(
                {
                    "contract_id": contract_id,
                    "ready": True,
                    "writes_output": False,
                    "train_validation_seed_overlap": [],
                    "student_kinds": config.student_kinds,
                },
                sort_keys=True,
            )
        )
        return 0
    if args.output_json is None:
        parser.error("--output-json is required unless --dry-run is used")

    if args.output_json.exists() or args.output_json.is_symlink():
        parser.error(f"experiment output already exists: {args.output_json}")
    result = run_value_distillation(config)
    result.update(
        {
            "contract_id": contract_id,
            "contract_path": args.contract.as_posix(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip(),
            "command": " ".join(shlex.quote(item) for item in sys.argv),
        }
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        kind: {
            "mean_task_loss": row["mean_task_loss"],
            "mean_task_regret": row["mean_task_regret"],
            "regret_reduction_vs_random": row["regret_reduction_vs_random"],
            "regret_reduction_vs_train_static": row[
                "regret_reduction_vs_train_static"
            ],
        }
        for kind, row in result["results"].items()
    }
    print(
        json.dumps(
            {
                "output_json": str(args.output_json),
                "train_fitted_static": result["train_fitted_static"],
                "results": summary,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
