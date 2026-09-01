#!/usr/bin/env python3
"""Run the leakage-safe temporal multi-task pretraining stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.multitask_pretrain import DEFAULT_TASK_WEIGHTS, train_multitask_pretrain
from autorole.train.replay_topology import REPLAY_TOPOLOGY_MODES, ReplayTopologySpec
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
    parser.add_argument(
        "--mask-mode",
        choices=("point", "temporal_block", "node_block"),
        default="temporal_block",
    )
    parser.add_argument("--mask-channels", type=int, nargs="+")
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--forecast-horizon", type=int, default=1)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--event-class-balance", action="store_true")
    parser.add_argument("--deployable-reconstruction-head", action="store_true")
    parser.add_argument(
        "--quantization-mode", choices=("float", "qat_q7"), default="float"
    )
    parser.add_argument("--task-output-scale-log2", type=int)
    for task, default in DEFAULT_TASK_WEIGHTS.items():
        parser.add_argument(f"--{task}-weight", type=float, default=default)
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--training-topology-mode", choices=sorted(REPLAY_TOPOLOGY_MODES))
    parser.add_argument("--training-topology", default="ring")
    parser.add_argument("--training-topology-seed", type=int, default=23)
    parser.add_argument(
        "--train-topology-families", nargs="+", default=("ring", "random_connected")
    )
    parser.add_argument("--held-out-topology-families", nargs="+", default=("line",))
    parser.add_argument("--virtual-topology-probability", type=float, default=0.5)
    parser.add_argument("--extra-edge-probability", type=float, default=0.25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        if args.learning_rate is not None:
            cfg.setdefault("training", {})["learning_rate"] = args.learning_rate
        if args.task_output_scale_log2 is not None:
            cfg.setdefault("model", {}).setdefault("quantization", {})[
                "task_output_scale_log2"
            ] = args.task_output_scale_log2
        report = train_multitask_pretrain(
            load_sensor_graph(args.processed),
            cfg,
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
            mask_channels=(
                None if args.mask_channels is None else tuple(args.mask_channels)
            ),
            event_class_balance=args.event_class_balance,
            deployable_reconstruction_head=args.deployable_reconstruction_head,
            quantization_mode=args.quantization_mode,
            task_weights={
                task: float(getattr(args, f"{task}_weight"))
                for task in DEFAULT_TASK_WEIGHTS
            },
            initial_checkpoint=args.initial_checkpoint,
            training_topology_spec=(
                None
                if args.training_topology_mode is None
                else ReplayTopologySpec(
                    mode=args.training_topology_mode,
                    static_family=args.training_topology,
                    topology_seed=args.training_topology_seed,
                    train_families=tuple(args.train_topology_families),
                    held_out_families=tuple(args.held_out_topology_families),
                    virtual_probability=args.virtual_topology_probability,
                    extra_edge_probability=args.extra_edge_probability,
                )
            ),
            device=args.device,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
