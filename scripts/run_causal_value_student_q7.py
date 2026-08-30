#!/usr/bin/env python3
"""Compare retained float value-ranking students with a fixed-Q0.7 PTQ proxy."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.sim.causal_student_q7 import run_value_q7_proxy_sweep  # noqa: E402
from autorole.sim.causal_value_distillation import ValueDistillationConfig  # noqa: E402


CONTRACT_ID = "autorole-causal-value-student-q7-random-connected-n20-h3-exploration-v1"


def _load_contract(path: Path) -> ValueDistillationConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contract_id") != CONTRACT_ID:
        raise ValueError("contract ID does not identify this value-student Q7 exploration")
    if payload.get("schema") != "autorole.causal-value-student-q7-contract.v1":
        raise ValueError("contract schema mismatch")
    experiment = payload.get("experiment")
    if not isinstance(experiment, dict):
        raise ValueError("experiment must be an object")
    converted = dict(experiment)
    for key in ("train_seeds", "validation_seeds", "student_kinds"):
        converted[key] = tuple(converted[key])
    return ValueDistillationConfig(**converted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config = _load_contract(args.contract)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "contract_id": CONTRACT_ID,
                    "ready": True,
                    "writes_output": False,
                    "student_kinds": config.student_kinds,
                    "topology": config.topology,
                },
                sort_keys=True,
            )
        )
        return 0
    if args.output_json is None:
        parser.error("--output-json is required unless --dry-run is used")
    result = run_value_q7_proxy_sweep(config)
    result.update(
        {
            "contract_id": CONTRACT_ID,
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
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        kind: {
            "action_agreement": row["action_agreement"],
            "float_regret_capture": row["float_regret_reduction_vs_train_static"],
            "q7_regret_capture": row["q7_regret_reduction_vs_train_static"],
            "q7_minus_float_task_regret": row["q7_minus_float_task_regret"],
        }
        for kind, row in result["results"].items()
    }
    print(json.dumps({"output_json": str(args.output_json), "results": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
