#!/usr/bin/env python3
"""Run validation reconstruction through exact Q7 Python integer inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.integer_reconstruction import (
    evaluate_integer_masked_reconstruction,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--mask-ratio", type=float, default=0.25)
    parser.add_argument("--block-length", type=int, default=8)
    parser.add_argument("--mask-channels", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=100_023)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "checkpoint": str(args.checkpoint),
        "header": str(args.header),
        "max_steps": args.max_steps,
        "split": "val",
        "held_out_test_consulted": False,
        "out": str(args.out),
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return
    try:
        data = load_sensor_graph(args.processed)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        data_id = processed_fingerprint(args.processed)
        if checkpoint.get("data_fingerprint") != data_id:
            raise ValueError("checkpoint and processed data fingerprints differ")
        checkpoint_id = sha256_file(args.checkpoint)
        evaluation = evaluate_integer_masked_reconstruction(
            data,
            checkpoint,
            str(args.header),
            checkpoint_sha256=checkpoint_id,
            processed_fingerprint=data_id,
            max_steps=args.max_steps,
            mask_ratio=args.mask_ratio,
            block_length=args.block_length,
            mask_channels=(
                None if args.mask_channels is None else tuple(args.mask_channels)
            ),
            seed=args.seed,
            device=args.device,
        )
        output = {
            **plan,
            "dry_run": False,
            "processed_fingerprint": data_id,
            "checkpoint_sha256": checkpoint_id,
            "header_sha256": sha256_file(args.header),
            "evaluation": evaluation,
        }
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
