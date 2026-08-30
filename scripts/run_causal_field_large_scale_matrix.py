#!/usr/bin/env python3
"""Run the independently named N50/100 full-horizon causal-field matrix."""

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

from autorole.sim.causal_large_scale_matrix import (  # noqa: E402
    LargeScaleMatrixConfig, matrix_cells, run_large_scale_matrix, topology_readiness,
)

SCHEMA = "autorole.causal-field-large-scale-matrix-contract.v1"


def load_contract(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError("contract schema mismatch")
    raw = dict(payload["experiment"])
    for key in ("node_counts", "horizons", "topologies", "policies", "task_seeds",
                "topology_seeds", "transport_seeds"):
        raw[key] = tuple(raw[key])
    config = LargeScaleMatrixConfig(**raw); config.validate()
    return payload["contract_id"], config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract_id, config = load_contract(args.contract)
        cells, readiness = matrix_cells(config), topology_readiness(config)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps({
            "contract_id": contract_id, "ready": True, "matrix_cells": len(cells),
            "node_counts": config.node_counts, "horizons": config.horizons,
            "topologies": config.topologies, "policies": config.policies,
            "paired_cases": len(config.task_seeds), "topology_readiness": readiness,
            "writes_output": False, "scientific_run": False,
        }, sort_keys=True, allow_nan=False))
        return 0
    output = ROOT / config.output_json
    if output.exists() or output.is_symlink():
        parser.error(f"experiment output already exists: {output}")
    result = run_large_scale_matrix(config)
    result.update({
        "contract_id": contract_id, "contract_path": args.contract.as_posix(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                 capture_output=True, text=True).stdout.strip(),
        "command": " ".join(shlex.quote(item) for item in sys.argv),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"matrix_cells": result["matrix_cells"],
                      "summary_rows": len(result["summary"]),
                      "output_json": config.output_json}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
