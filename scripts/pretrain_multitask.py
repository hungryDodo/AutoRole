#!/usr/bin/env python3
"""Run the leakage-safe temporal multi-task pretraining stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.multitask_pretrain import train_multitask_pretrain
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--sequence-chunk", type=int, default=16)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--mask-mode", choices=("point", "temporal_block"), default="temporal_block")
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--forecast-horizon", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        report = train_multitask_pretrain(
            load_sensor_graph(args.processed),
            load_config(args.config),
            processed=args.processed,
            out_dir=args.out,
            seed=args.seed,
            epochs=args.epochs,
            max_steps=args.max_steps,
            sequence_chunk=args.sequence_chunk,
            mask_ratio=args.mask_ratio,
            mask_mode=args.mask_mode,
            block_length=args.block_length,
            forecast_horizon=args.forecast_horizon,
            device=args.device,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
