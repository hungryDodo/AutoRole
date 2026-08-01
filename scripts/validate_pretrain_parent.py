#!/usr/bin/env python3
"""Dry-run a multitask-pretraining -> official-student initialization edge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.models.cell import AutoRoleCell
from autorole.train.checkpoints import processed_fingerprint, split_fingerprint
from autorole.train.official import stage_config_for_data
from autorole.train.pretrain_parent import initialize_student_from_pretrain_parent
from autorole.utils.config import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate without writing or training an official initialization parent"
    )
    parser.add_argument("--processed", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()
    try:
        data = load_sensor_graph(args.processed)
        cfg = apply_overrides(load_config(args.config), args.overrides)
        cfg = stage_config_for_data(cfg, data, args.task, "student")
        cfg["seed"] = int(args.seed)
        model = AutoRoleCell(cfg).to(args.device)
        report = initialize_student_from_pretrain_parent(
            model,
            cfg,
            args.checkpoint,
            expected_sha256=args.checkpoint_sha256,
            data_fingerprint=processed_fingerprint(args.processed),
            split_id=split_fingerprint(data.split.train),
            train_indices=data.split.train,
            seed=args.seed,
            device=args.device,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "dry_run": True,
                "mutation": "in_memory_shared_trunk_copy_only_no_training_or_output_write",
                "initialization_parent": report,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
