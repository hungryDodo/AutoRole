#!/usr/bin/env python3
"""Run a bounded read-only PAMAP2 adapter and reset-safe sampler smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.pamap2 import load_pamap2_dataset
from autorole.train.real_multidataset_smoke import sample_pretraining_tasks


def _sample_report(data, split: str, *, sequence_length: int, batch_size: int, seed: int):
    batch = sample_pretraining_tasks(
        data,
        "pamap2",
        split_name=split,
        sequence_length=sequence_length,
        batch_size=batch_size,
        mask_ratio=0.25,
        rng=np.random.default_rng(seed),
        source=str(data.metadata["source"]["archive"]),
    )
    reconstruction, forecast = batch.microbatches
    groups = reconstruction.metadata.get("source_groups", [])
    if len(groups) != batch_size:
        raise RuntimeError(f"PAMAP2 {split} samples lack reset-safe group bindings")
    return {
        "input_shape": list(reconstruction.inputs.shape),
        "input_observed": int(reconstruction.input_mask.sum()),
        "reconstruction_targets": reconstruction.valid_target_count,
        "forecast_shape": list(forecast.targets.shape),
        "forecast_targets": forecast.valid_target_count,
        "first_step_resets": reconstruction.reset_mask[:, 0].tolist(),
        "raw_starts": reconstruction.metadata["raw_starts"],
        "subjects": [int(group["subject"]) for group in groups],
        "groups": [str(group["group_id"]) for group in groups],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.home() / "projects/datasets")
    parser.add_argument("--max-rows-per-subject", type=int, default=20_000)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    data = load_pamap2_dataset(
        args.data_root, max_rows_per_subject=args.max_rows_per_subject
    ).normalized_copy()
    metadata = data.metadata
    split_counts = {
        name: int(len(getattr(data.split, name))) for name in ("train", "val", "test")
    }
    result = {
        "kind": "read_only_data_loader_smoke_not_training",
        "source": metadata["source"],
        "source_partition": metadata["source_partition"],
        "evidence_scope": metadata["evidence_scope"],
        "row_limit_per_subject": args.max_rows_per_subject,
        "shape": list(data.x.shape),
        "nodes": data.node_ids,
        "channels": data.channel_names,
        "observed_fraction": float(data.mask.mean()),
        "missing_values": int(data.mask.size - data.mask.sum()),
        "split_counts": split_counts,
        "split_subjects": metadata["split_subjects"],
        "split_strategy": metadata["split_strategy"],
        "split_provenance": metadata["split_provenance"],
        "sequence_resets": len(metadata["sequence_reset_indices"]),
        "subject_stats": metadata["subject_stats"],
        "failure_mechanisms": {
            "activity_zero": "discarded_per_official_readme_and_creates_reset",
            "subject_boundary": "always_creates_reset",
            "timestamp_gap": "non_10ms_gap_creates_reset",
            "raw_nan": "zero_filled_only_where_separate_mask_is_zero",
        },
        "excluded_modalities": metadata["excluded_modalities"],
        "samples": {
            name: _sample_report(
                data,
                name,
                sequence_length=args.sequence_length,
                batch_size=args.batch_size,
                seed=args.seed + index,
            )
            for index, name in enumerate(("train", "val", "test"))
        },
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=False)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
