#!/usr/bin/env python3
"""Materialize a split-safe event task for reproducible replay/CTDE training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import (  # noqa: E402
    NormalizationStats,
    load_sensor_graph,
    save_sensor_graph,
)
from autorole.tasks.event_injection import inject_event_on_background  # noqa: E402
from autorole.train.checkpoints import processed_fingerprint  # noqa: E402


def _new_output_path(value: str | Path) -> Path:
    path = Path(value).expanduser().absolute()
    if path == Path(path.anchor):
        raise ValueError("output must not be a filesystem root")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise ValueError("output path must not traverse a symbolic link")
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--amplitude", type=float, default=2.0)
    parser.add_argument("--channel", type=int, default=-1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.seed < 0:
            raise ValueError("seed must be non-negative")
        output = _new_output_path(args.out)
        source = load_sensor_graph(args.processed, normalize=True)
        if "event" in source.labels:
            raise ValueError("source already has an event label; refusing to replace it")
        source_id = processed_fingerprint(args.processed)
        plan = {
            "schema": "autorole.replay-task-preparation.v1",
            "claim_scope": "seeded_event_injection_not_observed_event_ground_truth",
            "source": str(Path(args.processed)),
            "source_fingerprint": source_id,
            "source_shape": list(source.x.shape),
            "source_graph_provenance": source.metadata.get("graph_provenance"),
            "seed": args.seed,
            "sigma": args.sigma,
            "amplitude": args.amplitude,
            "channel": args.channel,
            "split_policy": "independent_seed_stream_per_train_val_test_split",
            "output": str(output),
        }
        if args.dry_run:
            print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
            return
        derived = inject_event_on_background(
            source,
            sigma=args.sigma,
            amplitude=args.amplitude,
            channel=args.channel,
            seed=args.seed,
            split_independent=True,
        )
        derived.metadata.update(
            {
                "derived_from_processed_fingerprint": source_id,
                "task_label_provenance": "seeded_split_independent_event_injection",
                "paper_eligible": False,
                "normalization_provenance": (
                    "source_train_normalized_before_seeded_event_injection;"
                    "stored_derived_tensor_uses_identity_reload_normalization"
                ),
            }
        )
        channels = derived.x.shape[2]
        derived.normalization = NormalizationStats(
            mean=np.zeros(channels, dtype=np.float32),
            std=np.ones(channels, dtype=np.float32),
            channel_names=list(derived.channel_names),
        )
        save_sensor_graph(derived, output)
        reloaded = load_sensor_graph(output, normalize=True)
        if not np.array_equal(reloaded.labels["event"], derived.labels["event"]):
            raise RuntimeError("saved event labels changed during reload")
        if not np.allclose(reloaded.x, derived.x, rtol=0.0, atol=0.0):
            raise RuntimeError("saved task tensor changed during identity-normalized reload")
    except (FileNotFoundError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    positive_rate = float(np.mean(derived.labels["event"]))
    print(
        json.dumps(
            {
                **plan,
                "dry_run": False,
                "output_fingerprint": processed_fingerprint(output),
                "event_positive_rate": positive_rate,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
