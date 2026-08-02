#!/usr/bin/env python3
"""Evaluate dense causal task/message content under deterministic signal holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.sim.data_replay import SAMPLING_POLICY
from autorole.sim.replay_faults import SignalHoldoutSpec
from autorole.train.checkpoints import processed_fingerprint, sha256_file, split_fingerprint
from autorole.train.replay_evaluation import (
    REPLAY_EVALUATION_PROTOCOL,
    RealizedResourceCost,
    evaluate_replay_policy,
)
from autorole.train.replay_manifest import build_replay_schedule_manifest
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_reporting import compact_replay_schedule_manifest
from autorole.train.replay_topology import REPLAY_TOPOLOGY_MODES, ReplayTopologySpec


SUPPORTED_STAGES = frozenset(
    {"student", "multitask_pretrain", "neighbor_recovery_finetune"}
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="explicitly acknowledge opening the held-out test split",
    )
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=500_007)
    parser.add_argument("--selection-seed", type=int, default=7)
    parser.add_argument(
        "--topology-mode", choices=sorted(REPLAY_TOPOLOGY_MODES), default="real"
    )
    parser.add_argument("--topology", default="ring")
    parser.add_argument("--topology-seed", type=int, default=23)
    parser.add_argument("--signal-holdout-fraction", type=float, default=0.25)
    parser.add_argument("--signal-holdout-channel", type=int, default=0)
    parser.add_argument("--signal-holdout-seed", type=int, default=41)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if min(args.episodes, args.horizon) <= 0:
            raise ValueError("episodes and horizon must be positive")
        if args.split == "test" and not args.allow_test:
            raise ValueError("test evaluation requires explicit --allow-test")
        device_name = (
            "cuda"
            if args.device == "auto" and torch.cuda.is_available()
            else "cpu" if args.device == "auto" else args.device
        )
        device = torch.device(device_name)
        processed = Path(args.processed)
        checkpoint = Path(args.checkpoint)
        data = load_sensor_graph(processed)
        if data.split is None:
            raise ValueError("processed data has no train/val/test split")
        data_id = processed_fingerprint(processed)
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        if payload.get("stage") not in SUPPORTED_STAGES:
            raise ValueError("checkpoint is not a supported replay-content stage")
        if payload.get("data_fingerprint") != data_id:
            raise ValueError("checkpoint and processed data fingerprints differ")
        if payload.get("split_id") != split_fingerprint(data.split.train):
            raise ValueError("checkpoint and processed train split fingerprints differ")
        cfg = payload.get("cfg")
        if not isinstance(cfg, dict) or not isinstance(payload.get("model"), dict):
            raise ValueError("checkpoint is missing cfg or model state")
        holdout = None
        if args.signal_holdout_fraction:
            holdout = SignalHoldoutSpec(
                channel=args.signal_holdout_channel,
                fraction=args.signal_holdout_fraction,
                seed=args.signal_holdout_seed,
            )
            holdout.validate(channels=data.x.shape[2], nodes=data.x.shape[1])
        topology = ReplayTopologySpec(
            mode=args.topology_mode,
            static_family=args.topology,
            topology_seed=args.topology_seed,
        )
        topology.validate()
        policy = ReplayRolePolicy(
            cfg, role_mode="direct", state_dict=payload["model"]
        ).to(device)
        cost = RealizedResourceCost(0.0, int(cfg["model"]["message_dim"]))
        plan = {
            "claim_scope": "dense_all_on_causal_content_quality_not_role_or_energy",
            "paper_eligible": False,
            "processed": str(processed),
            "processed_fingerprint": data_id,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_stage": payload["stage"],
            "split": args.split,
            "held_out_test_consulted": args.split == "test",
            "episodes": args.episodes,
            "horizon": args.horizon,
            "seed": args.seed,
            "selection_seed": args.selection_seed,
            "topology": topology.as_dict(),
            "signal_holdout": None if holdout is None else holdout.as_dict(),
            "intervention": "all_on_gates",
            "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
            "model_selection_metric": (
                "held_system_auprc" if holdout is not None else "system_auprc"
            ),
            "device": str(device),
        }
        if args.dry_run:
            print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
            return
        seeds = [args.seed + episode for episode in range(args.episodes)]
        schedule = build_replay_schedule_manifest(
            data,
            cfg,
            split=args.split,
            seeds=seeds,
            horizon=args.horizon,
            selection_seed=args.selection_seed,
            topology_kind=args.topology,
            topology_seed=args.topology_seed,
            resource_coefficient=0.0,
            resource_weights=cost.weights,
            sampling_policy=SAMPLING_POLICY,
            topology_spec=topology,
            signal_holdout=holdout,
        )
        evaluation = evaluate_replay_policy(
            policy,
            data,
            cfg,
            split=args.split,
            episodes=args.episodes,
            horizon=args.horizon,
            seed=args.seed,
            selection_seed=args.selection_seed,
            topology_kind=args.topology,
            topology_seed=args.topology_seed,
            cost_model=cost,
            sampling_policy=SAMPLING_POLICY,
            intervention="all_on_gates",
            device=device,
            topology_spec=topology,
            signal_holdout=holdout,
        )
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    output = {
        **plan,
        "dry_run": False,
        "schedule": compact_replay_schedule_manifest(schedule),
        "evaluation": evaluation,
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"wrote": str(destination)}, sort_keys=True))


if __name__ == "__main__":
    main()
