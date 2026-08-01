#!/usr/bin/env python3
"""Reevaluate staged checkpoints with the current causal protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.checkpoint_evaluation import reevaluate_stage_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, nargs="+")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--max-steps-per-split", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_steps_per_split is not None and args.max_steps_per_split <= 0:
        parser.error("--max-steps-per-split must be positive")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "schema": "autorole.checkpoint-reevaluation-plan-v1",
                    "device": args.device,
                    "max_steps_per_split": args.max_steps_per_split,
                    "checkpoints": [str(path.resolve()) for path in args.checkpoint],
                    "writes": [
                        str(path.resolve().parent / "evaluation.json")
                        for path in args.checkpoint
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    results = [
        reevaluate_stage_checkpoint(
            path,
            device=args.device,
            max_steps_per_split=args.max_steps_per_split,
        )
        for path in args.checkpoint
    ]
    summaries = [
        {key: value for key, value in result.items() if key != "metrics"}
        for result in results
    ]
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
