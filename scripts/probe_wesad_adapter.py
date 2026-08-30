#!/usr/bin/env python3
"""Run a bounded read-only WESAD wrist-ACC adapter smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.wesad import load_wesad_dataset
from autorole.train.real_multidataset_smoke import sample_pretraining_tasks


def _sample_report(data, split: str, *, sequence_length: int, batch_size: int, seed: int):
    batch = sample_pretraining_tasks(
        data,
        "wesad",
        split_name=split,
        sequence_length=sequence_length,
        batch_size=batch_size,
        mask_ratio=0.25,
        rng=np.random.default_rng(seed),
        source=str(data.metadata["source"]["archive"]),
    )
    reconstruction, forecast = batch.microbatches
    groups = reconstruction.metadata.get("source_groups", [])
    return {
        "input_shape": list(reconstruction.inputs.shape),
        "input_observed": int(reconstruction.input_mask.sum()),
        "reconstruction_targets": reconstruction.valid_target_count,
        "forecast_shape": list(forecast.targets.shape),
        "forecast_targets": forecast.valid_target_count,
        "first_step_resets": reconstruction.reset_mask[:, 0].tolist(),
        "subjects": [str(group["subject"]) for group in groups],
        "groups": [str(group["group_id"]) for group in groups],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.home() / "projects/datasets")
    parser.add_argument("--max-rows-per-subject", type=int, default=4096)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=465)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    data = load_wesad_dataset(
        args.data_root,
        max_rows_per_subject=args.max_rows_per_subject,
        include_splits=("train", "val"),
    ).normalized_copy()
    metadata = data.metadata
    result = {
        "kind": "read_only_data_loader_smoke_not_training",
        "source": metadata["source"],
        "evidence_scope": metadata["evidence_scope"],
        "row_limit_per_subject": args.max_rows_per_subject,
        "shape": list(data.x.shape),
        "nodes": data.node_ids,
        "channels": data.channel_names,
        "observed_fraction": float(data.mask.mean()),
        "split_counts": {
            name: int(len(getattr(data.split, name)))
            for name in ("train", "val", "test")
        },
        "official_subject_count": len(metadata["official_subjects"]),
        "loaded_subjects": sorted(metadata["subject_stats"]),
        "split_subjects": metadata["split_subjects"],
        "split_provenance": metadata["split_provenance"],
        "sequence_resets": len(metadata["sequence_reset_indices"]),
        "sampling_rates_hz": metadata["sampling_rates_hz"],
        "selected_view": metadata["selected_view"],
        "task_readiness": metadata["task_readiness"],
        "test_payload_opened": metadata["test_payload_opened"],
        "excluded_modalities": metadata["excluded_modalities"],
        "failure_mechanisms": {
            "pickle": "never_opened_or_deserialized",
            "subject_boundary": "always_creates_reset",
            "nonfinite_acc": "fail_closed_no_imputation",
            "cross_rate_join": "not_attempted_in_minimal_single_sensor_view",
            "supervised_labels": "not_joined_to_raw_E4_without_safe_alignment",
        },
        "samples": {
            name: _sample_report(
                data,
                name,
                sequence_length=args.sequence_length,
                batch_size=args.batch_size,
                seed=args.seed + index,
            )
            for index, name in enumerate(("train", "val"))
        },
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=False)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
