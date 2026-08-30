#!/usr/bin/env python3
"""Run the exploratory centralized-teacher/local-student capacity sweep."""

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

from autorole.sim.causal_student import ImitationConfig, run_capacity_sweep  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--hops", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument(
        "--topology", choices=("line", "ring", "random_connected"), default="ring"
    )
    parser.add_argument("--topology-seed", type=int)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=[7, 13, 23, 31])
    parser.add_argument("--validation-seeds", nargs="+", type=int, default=[41, 47])
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    config = ImitationConfig(
        node_count=args.nodes,
        horizon=args.hops,
        topology=args.topology,
        topology_seed=args.topology_seed,
        steps=args.steps,
        epochs=args.epochs,
        train_seeds=tuple(args.train_seeds),
        validation_seeds=tuple(args.validation_seeds),
    )
    result = run_capacity_sweep(config)
    result.update(
        {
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
    args.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_json": str(args.output_json), "results": result["results"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
