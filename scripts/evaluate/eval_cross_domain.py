#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import SplitInfo, load_sensor_graph
from autorole.models.cell import AutoRoleCell
from autorole.models.teacher import CentralizedTeacher
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.evaluation import evaluate_model_splits


def _load_model(checkpoint: Path, device: str):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    stage = str(payload.get("stage"))
    cfg = payload.get("cfg")
    if stage not in {"teacher", "student", "autorole", "qat"} or not isinstance(cfg, dict):
        raise ValueError("checkpoint has no recognized stage/config contract")
    model = CentralizedTeacher(cfg) if stage == "teacher" else AutoRoleCell(cfg)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device), payload


def _class_weights(data) -> np.ndarray:
    if data.split is None or "event" not in data.labels:
        raise ValueError("source data needs an event label and train split")
    target = data.labels["event"][data.split.train].astype(np.int64).reshape(-1)
    counts = np.bincount(target, minlength=2).astype(np.float32)
    if (counts == 0).any():
        raise ValueError("source train split must contain both event classes")
    return counts.sum() / (2.0 * counts)


def _source_normalized_target(source, target):
    if source.channel_names != target.channel_names:
        raise ValueError(
            "source and target channel order differs: "
            f"{source.channel_names!r} != {target.channel_names!r}"
        )
    if source.normalization is None:
        raise ValueError("source processed data has no train-only normalization stats")
    target.normalization = source.normalization
    return target.normalized_copy()


def evaluate_cross_domain(
    checkpoint: Path,
    source_processed: Path,
    target_processed: Path,
    *,
    device: str,
    max_steps_per_split: int | None,
) -> dict:
    source_raw = load_sensor_graph(source_processed, normalize=False)
    target_raw = load_sensor_graph(target_processed, normalize=False)
    source = source_raw.normalized_copy()
    target = _source_normalized_target(source_raw, target_raw)
    model, checkpoint_payload = _load_model(checkpoint, device)
    cfg = checkpoint_payload["cfg"]
    stage = checkpoint_payload["stage"]
    source_fingerprint = processed_fingerprint(source_processed)
    if checkpoint_payload.get("data_fingerprint") != source_fingerprint:
        raise ValueError("checkpoint was not trained on the supplied source artifact")
    if int(cfg["model"]["sensor_dim"]) != len(source.channel_names):
        raise ValueError("checkpoint sensor dimension does not match source channels")
    if stage == "teacher" and len(source.node_ids) != len(target.node_ids):
        raise ValueError("centralized teacher requires equal source/target node counts")
    weights = _class_weights(source)
    source_evaluation = evaluate_model_splits(
        model,
        stage=stage,
        data=source,
        cfg=cfg,
        x=source.x,
        mask=source.mask,
        target=source.labels["event"].astype(np.int64),
        target_mask=None,
        mode="classification",
        device=device,
        class_weights=weights,
        max_steps_per_split=max_steps_per_split,
    )
    threshold = float(source_evaluation["val"]["validation_selected_threshold"])
    target.split = SplitInfo(
        train=np.zeros((0,), dtype=np.int64),
        val=np.zeros((0,), dtype=np.int64),
        test=np.arange(target.x.shape[0], dtype=np.int64),
    )
    target_evaluation = evaluate_model_splits(
        model,
        stage=stage,
        data=target,
        cfg=cfg,
        x=target.x,
        mask=target.mask,
        target=target.labels["event"].astype(np.int64),
        target_mask=None,
        mode="classification",
        device=device,
        class_weights=weights,
        max_steps_per_split=max_steps_per_split,
        calibration_threshold=threshold,
        split_names=("test",),
    )
    return {
        "kind": "cross_domain_evaluation",
        "paper_eligible": False,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_stage": stage,
        "source_processed": str(source_processed),
        "source_fingerprint": source_fingerprint,
        "target_processed": str(target_processed),
        "target_fingerprint": processed_fingerprint(target_processed),
        "channels": source.channel_names,
        "normalization_provenance": "source_train_split_only",
        "threshold_provenance": "source_validation_split_only",
        "source_evaluation_scope": (
            "all_split_steps"
            if max_steps_per_split is None
            else "evenly_spaced_sample_per_split"
        ),
        "target_evaluation_scope": (
            "all_aligned_target_steps"
            if max_steps_per_split is None
            else "evenly_spaced_sample_of_all_aligned_target_steps"
        ),
        "calibration_threshold": threshold,
        "max_steps_per_split": max_steps_per_split,
        "source": source_evaluation,
        "target": target_evaluation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a source checkpoint on a target domain without target fitting."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-processed", required=True)
    parser.add_argument("--target-processed", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps-per-split", type=int, default=512)
    parser.add_argument(
        "--full",
        action="store_true",
        help="evaluate every source-split and aligned target step",
    )
    parser.add_argument("--out")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_steps_per_split is not None and args.max_steps_per_split <= 0:
        parser.error("--max-steps-per-split must be positive")
    evaluation_limit = None if args.full else args.max_steps_per_split
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "checkpoint": args.checkpoint,
                    "source_processed": args.source_processed,
                    "target_processed": args.target_processed,
                    "device": args.device,
                    "max_steps_per_split": evaluation_limit,
                },
                sort_keys=True,
            )
        )
        return
    result = evaluate_cross_domain(
        Path(args.checkpoint),
        Path(args.source_processed),
        Path(args.target_processed),
        device=args.device,
        max_steps_per_split=evaluation_limit,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.out:
        destination = Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
