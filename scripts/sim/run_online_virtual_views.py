#!/usr/bin/env python3
"""Dry-run or smoke one bounded online virtual replay/multitask window."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.data.virtual_views import CausalVirtualViewConfig
from autorole.sim.online_virtual_views import (
    OnlineCausalVirtualReplayFactory,
    sensor_graph_from_online_window,
    temporal_multitask_from_online_window,
)
from autorole.train.multitask_pretrain import train_multitask_pretrain
from autorole.train.pretraining_contract import build_pretrain_source_contract
from autorole.utils.config import load_config


def _source_fingerprint(data) -> str | None:
    source = data.metadata.get("source", {})
    if isinstance(source, dict):
        for key in ("archive_sha256", "sha256", "fingerprint"):
            if source.get(key):
                return str(source[key])
    return None


def _array_bytes(value) -> int:
    return int(value.nbytes) if isinstance(value, np.ndarray) else 0


def _task_bytes(task) -> int:
    names = (
        "input",
        "input_mask",
        "reconstruction_target",
        "reconstruction_mask",
        "forecast_target",
        "forecast_mask",
        "aggregation_target",
        "aggregation_mask",
        "event_target",
        "event_mask",
        "source_indices",
    )
    return sum(_array_bytes(getattr(task, name)) for name in names)


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        contiguous = np.ascontiguousarray(values)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def run(args: argparse.Namespace) -> dict:
    data = load_sensor_graph(args.processed, normalize=args.normalize)
    if args.source_node < 0 or args.source_node >= data.x.shape[1]:
        raise ValueError("--source-node is outside the processed dataset")
    max_neighbors = min(args.max_neighbors, args.nodes - 1)
    virtual = CausalVirtualViewConfig(
        num_nodes=args.nodes,
        max_lag=args.max_lag,
        noise_std=args.noise_std,
        gain_min=args.gain_min,
        gain_max=args.gain_max,
        lag_strategy=args.lag_strategy,
        lag_per_hop=args.lag_per_hop,
        attenuation_per_hop=args.attenuation_per_hop,
        topology_kind=args.topology,
        max_neighbors=max_neighbors,
        seed=args.virtual_seed,
    )
    factory = OnlineCausalVirtualReplayFactory(
        data,
        virtual,
        source_node=args.source_node,
        split=args.split,
        label_name=args.label,
        episode_steps=args.steps,
        selection_seed=args.selection_seed,
        gap_factor=args.gap_factor,
        source_fingerprint=_source_fingerprint(data),
    )
    cfg = load_config(args.config)
    cfg["data"]["num_nodes"] = args.nodes
    cfg["data"]["num_steps"] = args.steps
    cfg["model"]["sensor_dim"] = int(data.x.shape[2])
    cfg["graph"]["max_neighbors"] = max_neighbors
    batch = factory(cfg, args.seed)
    payload = {
        "claim_scope": "bounded_online_data_plumbing_not_model_quality",
        "dry_run": bool(args.dry_run),
        "normalized": bool(args.normalize),
        "factory": factory.describe(),
        "window": {
            **batch.replay_info,
            "source_indices": batch.source_indices.tolist(),
            "x_mask_sha256": _digest(batch.x, batch.mask),
            "shape": list(batch.x.shape),
        },
    }
    if not args.dry_run:
        task = temporal_multitask_from_online_window(
            factory,
            batch,
            mask_ratio=args.mask_ratio,
            mask_mode=args.mask_mode,
            block_length=args.block_length,
            forecast_horizon=args.forecast_horizon,
            seed=args.task_seed,
        )
        payload["multitask"] = {
            "array_bytes": _task_bytes(task),
            "input_sha256": _digest(task.input, task.input_mask),
            "forecast_valid_count": int(np.count_nonzero(task.forecast_mask)),
            "reconstruction_count": int(np.count_nonzero(task.reconstruction_mask)),
            "aggregation_valid_count": int(np.count_nonzero(task.aggregation_mask)),
            "source_indices": task.source_indices.tolist(),
            "provenance": task.provenance,
        }
        if args.train_out is not None:
            if args.split != "train":
                raise ValueError("initialization-eligible pretraining may use only --split train")
            training_view = sensor_graph_from_online_window(factory, batch)
            source_contract = build_pretrain_source_contract(
                data,
                args.processed,
                split=args.split,
                source_indices=batch.source_indices,
                view_kind="online_causal_virtual_views",
                view_provenance=batch.replay_info,
                training_view=training_view,
                training_view_indices=training_view.split.train,
            )
            payload["training"] = train_multitask_pretrain(
                training_view,
                cfg,
                processed=args.processed,
                out_dir=args.train_out,
                seed=args.task_seed,
                epochs=args.epochs,
                max_steps=args.steps,
                sequence_chunk=args.sequence_chunk,
                mask_ratio=args.mask_ratio,
                mask_mode=args.mask_mode,
                block_length=args.block_length,
                forecast_horizon=args.forecast_horizon,
                source_contract=source_contract,
                device=args.device,
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate one memory-bounded causal virtual-view replay window"
    )
    parser.add_argument("--processed", required=True)
    parser.add_argument("--config", default="configs/continuous_role_smoke.yaml")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--label", default="event")
    parser.add_argument("--source-node", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--max-lag", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--gain-min", type=float, default=0.8)
    parser.add_argument("--gain-max", type=float, default=1.2)
    parser.add_argument(
        "--lag-strategy",
        choices=("independent", "graph_distance"),
        default="independent",
    )
    parser.add_argument("--lag-per-hop", type=int, default=1)
    parser.add_argument("--attenuation-per-hop", type=float, default=0.9)
    parser.add_argument(
        "--topology",
        choices=("line", "star", "ring", "mesh", "random_connected"),
        default="random_connected",
    )
    parser.add_argument("--max-neighbors", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23, help="replay window seed")
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--virtual-seed", type=int, default=23)
    parser.add_argument("--task-seed", type=int, default=23)
    parser.add_argument("--gap-factor", type=float, default=1.5)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument(
        "--mask-mode",
        choices=("point", "temporal_block", "node_block"),
        default="temporal_block",
    )
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--forecast-horizon", type=int, default=1)
    parser.add_argument("--train-out", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--sequence-chunk", type=int, default=16)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="sample replay only; skip task arrays"
    )
    args = parser.parse_args()
    if (
        args.nodes <= 1
        or args.steps <= 0
        or args.max_neighbors <= 0
        or args.epochs <= 0
        or args.sequence_chunk <= 0
    ):
        parser.error("--nodes must exceed one; --steps/--max-neighbors must be positive")
    if args.dry_run and args.train_out is not None:
        parser.error("--train-out cannot be combined with --dry-run")
    try:
        payload = run(args)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
