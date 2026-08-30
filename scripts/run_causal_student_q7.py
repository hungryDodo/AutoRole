#!/usr/bin/env python3
"""Run the exploratory float-versus-Q7 causal-student comparison."""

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

from autorole.sim.causal_student import ImitationConfig  # noqa: E402
from autorole.sim.causal_student_q7 import Q7ProxyConfig, run_q7_proxy_sweep  # noqa: E402


STUDENT_KINDS = (
    "contextual_small",
    "contextual_current",
    "contextual_large",
    "recurrent_current",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--hops", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument(
        "--topology",
        choices=("line", "star", "ring", "mesh", "random_connected"),
        default="random_connected",
    )
    parser.add_argument("--topology-seed", type=int, default=20260825)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=[7, 13])
    parser.add_argument("--validation-seeds", nargs="+", type=int, default=[41, 47])
    parser.add_argument("--student-kinds", nargs="+", choices=STUDENT_KINDS, default=list(STUDENT_KINDS))
    parser.add_argument("--model-seed", type=int, default=20260825)
    parser.add_argument("--contract-path", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _config(args: argparse.Namespace) -> Q7ProxyConfig:
    return Q7ProxyConfig(
        imitation=ImitationConfig(
            node_count=args.nodes,
            horizon=args.hops,
            topology=args.topology,
            topology_seed=args.topology_seed,
            steps=args.steps,
            epochs=args.epochs,
            train_seeds=tuple(args.train_seeds),
            validation_seeds=tuple(args.validation_seeds),
            student_kinds=tuple(args.student_kinds),
        ),
        model_seed=args.model_seed,
    )


def main() -> int:
    args = _parser().parse_args()
    contract = json.loads(args.contract_path.read_text(encoding="utf-8"))
    if contract.get("contract_id") != (
        "autorole-causal-student-q7-random-connected-proxy-exploration-v1"
    ):
        raise ValueError("contract ID does not identify this Q7 proxy exploration")
    config = _config(args)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "contract_id": contract["contract_id"],
                    "config": {
                        "nodes": args.nodes,
                        "hops": args.hops,
                        "topology": args.topology,
                        "topology_seed": args.topology_seed,
                        "steps": args.steps,
                        "epochs": args.epochs,
                        "train_seeds": args.train_seeds,
                        "validation_seeds": args.validation_seeds,
                        "student_kinds": args.student_kinds,
                        "model_seed": args.model_seed,
                    },
                },
                sort_keys=True,
            )
        )
        return 0
    if args.output_json is None:
        raise ValueError("--output-json is required for a non-dry run")
    result = run_q7_proxy_sweep(config)
    result.update(
        {
            "contract_id": contract["contract_id"],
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
            "mean_logit_delta": row["mean_absolute_logit_delta"],
            "task_regret": row["q7_minus_float_task_regret"],
        }
        for kind, row in result["results"].items()
    }
    print(json.dumps({"output_json": str(args.output_json), "results": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
