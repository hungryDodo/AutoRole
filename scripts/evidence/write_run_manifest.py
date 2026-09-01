#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.experiment.manifest import write_run_manifest


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write an experiment run_manifest.json.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-kind", choices=["official", "exploratory", "smoke"], required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--paper-eligible", action="store_true")
    args = parser.parse_args()

    if args.paper_eligible:
        parser.error(
            "legacy manifests cannot self-declare paper eligibility; "
            "register a separately frozen and validated evidence authority"
        )

    path = write_run_manifest(
        args.out,
        {
            "run_kind": args.run_kind,
            "paper_eligible": False,
            "task": args.task,
            "method": args.method,
            "seed": int(args.seed),
            "config": args.config,
            "processed": args.processed,
            "metrics": args.metrics,
            "git_commit": _git_commit(),
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
