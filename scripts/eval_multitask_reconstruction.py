#!/usr/bin/env python3
"""Evaluate a multi-task checkpoint with paired message/local reconstruction paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.hardware.capacity_estimates import (
    deployment_config_sha256,
    quantization_contract,
    task_scale_comparison_deployment_sha256,
)
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.reconstruction_evaluation import evaluate_masked_reconstruction
from autorole.train.reconstruction_quantization import ptq_q7_reconstruction_payload
from autorole.train.reconstruction_reporting import (
    reconstruction_optimization_contract,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--mask-ratio", type=float, default=0.25)
    parser.add_argument("--block-length", type=int, default=8)
    parser.add_argument("--mask-channels", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=100_023)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=1,
        help="PyTorch intra-op threads for the tiny CPU graph; ignored on CUDA",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ptq-q7-parent", action="store_true")
    args = parser.parse_args()
    plan = {
        "processed": str(args.processed),
        "checkpoint": str(args.checkpoint),
        "max_steps": args.max_steps,
        "mask_ratio": args.mask_ratio,
        "block_length": args.block_length,
        "mask_channels": args.mask_channels,
        "seed": args.seed,
        "device": args.device,
        "cpu_threads": args.cpu_threads,
        "out": str(args.out),
        "split": "val",
        "held_out_test_consulted": False,
        "ptq_q7_parent": args.ptq_q7_parent,
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return
    if args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive")
    if str(args.device).startswith("cpu"):
        torch.set_num_threads(args.cpu_threads)
    try:
        data = load_sensor_graph(args.processed)
        payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        data_id = processed_fingerprint(args.processed)
        if payload.get("data_fingerprint") != data_id:
            raise ValueError("checkpoint and processed data fingerprints differ")
        source_stage = payload.get("stage")
        if args.ptq_q7_parent:
            payload = ptq_q7_reconstruction_payload(data, payload)
        evaluation = evaluate_masked_reconstruction(
            data,
            payload,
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
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "checkpoint_stage": payload.get("stage"),
            "source_checkpoint_stage": source_stage,
            "checkpoint_quantization_mode": str(
                payload.get("cfg", {})
                .get("model", {})
                .get("quantization", {})
                .get("mode", "unknown")
            ),
            "checkpoint_quantization_contract": quantization_contract(payload["cfg"]),
            "checkpoint_deployment_config_sha256": deployment_config_sha256(
                payload["cfg"]
            ),
            "task_scale_comparison_deployment_sha256": (
                task_scale_comparison_deployment_sha256(payload["cfg"])
            ),
            "initialization_parent": payload.get("initialization_parent"),
            "task_output_scale_initialization": payload.get(
                "task_output_scale_initialization"
            ),
            "task_weights": payload.get("task_weights"),
            "checkpoint_seed": int(payload.get("seed")),
            "optimization_contract": reconstruction_optimization_contract(payload),
            "deployable_reconstruction_head": bool(
                payload.get("deployable_reconstruction_head", False)
            ),
            "quantization_transform": payload.get("quantization_transform"),
            "evaluation": evaluation,
        }
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(json.dumps({"out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
