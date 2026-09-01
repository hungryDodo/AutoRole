#!/usr/bin/env python3
"""Run the scalable causal-field N/H baseline matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.sim.causal_field_benchmark import (  # noqa: E402
    BASELINE_POLICIES,
    CausalFieldConfig,
    run_causal_field_benchmark,
)


HOPS = ("0", "1", "2", "3", "adaptive")
TOPOLOGIES = ("line", "star", "ring", "mesh", "random_connected")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--hops", nargs="+", choices=HOPS, default=list(HOPS))
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=BASELINE_POLICIES,
        default=list(BASELINE_POLICIES),
    )
    parser.add_argument("--topology", choices=TOPOLOGIES, default="ring")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--report-budget", type=int, default=2)
    parser.add_argument("--payload-bytes", type=int, default=4)
    parser.add_argument("--drop-probability", type=float, default=0.08)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--bitrate-bps", type=int, default=1_000_000)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _horizon(value: str) -> int | str:
    return value if value == "adaptive" else int(value)


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if len(args.nodes) != len(set(args.nodes)) or any(node < 2 for node in args.nodes):
        parser.error("--nodes must contain unique integers >= 2")
    if len(args.hops) != len(set(args.hops)):
        parser.error("--hops must not contain duplicates")
    if len(args.policies) != len(set(args.policies)):
        parser.error("--policies must not contain duplicates")
    matrix = [
        {"node_count": node_count, "horizon": _horizon(hops)}
        for node_count in args.nodes
        for hops in args.hops
    ]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "matrix": matrix,
                    "policies": args.policies,
                    "steps": args.steps,
                    "seed": args.seed,
                    "topology": args.topology,
                },
                sort_keys=True,
            )
        )
        return
    runs = []
    for cell in matrix:
        config = CausalFieldConfig(
            node_count=cell["node_count"],
            steps=args.steps,
            horizon=cell["horizon"],
            topology=args.topology,
            seed=args.seed,
            report_budget=args.report_budget,
            payload_bytes=args.payload_bytes,
            drop_probability=args.drop_probability,
            max_retries=args.max_retries,
            bitrate_bps=args.bitrate_bps,
        )
        runs.append(run_causal_field_benchmark(config, policies=args.policies))
    document = {
        "schema": "autorole.scalable-causal-field.exploration-matrix.v1",
        "commit": _git_commit(),
        "seed": args.seed,
        "command": " ".join(shlex.quote(value) for value in sys.argv),
        "runs": runs,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        compact = {
            "schema": document["schema"],
            "commit": document["commit"],
            "seed": args.seed,
            "runs": len(runs),
            "output_json": str(args.output_json),
            "summary": [
                {"config": run["config"], "policies": run["summary"]} for run in runs
            ],
        }
        print(json.dumps(compact, sort_keys=True))
    else:
        print(json.dumps(document, sort_keys=True))


if __name__ == "__main__":
    main()
