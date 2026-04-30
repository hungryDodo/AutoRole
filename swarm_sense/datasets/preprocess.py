from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .contract import PreprocessContract, SplitSpec, WindowSpec
from .io import write_windowed_npz
from .registry import get_dataset_config, list_datasets
from .synthetic import make_synthetic_windows


def _contract_for(dataset_id: str) -> PreprocessContract:
    cfg = get_dataset_config(dataset_id)
    return PreprocessContract(
        dataset_id=cfg.dataset_id,
        window=WindowSpec(
            window_sec=cfg.default_window_sec,
            stride_sec=cfg.default_stride_sec,
            sample_rate_hz=cfg.sample_rate_hz,
        ),
        split=SplitSpec(),
        label_map=cfg.label_map,
        sensor_names=cfg.modalities,
    )


def _subject_balanced_indices(
    subject_ids: np.ndarray,
    target_total: int,
) -> np.ndarray:
    """Build round-robin indices across subjects for subject-balanced sampling.

    Groups windows by subject, then round-robins across subjects to ensure
    multi-subject coverage even when a subject has fewer windows than target.

    Args:
        subject_ids: (N,) subject ID per window
        target_total: desired number of train windows

    Returns:
        Array of indices to keep (subject-balanced)
    """
    unique_subjects = np.unique(subject_ids)
    subject_groups: Dict[int, List[int]] = {s: [] for s in unique_subjects}
    for idx, subj in enumerate(subject_ids):
        subject_groups[subj].append(idx)

    per_subject_target = target_total // len(unique_subjects)
    remainder = target_total % len(unique_subjects)

    selected: List[int] = []
    for i, subj in enumerate(sorted(unique_subjects)):
        indices = subject_groups[subj]
        n_take = per_subject_target + (1 if i < remainder else 0)
        n_take = min(n_take, len(indices))
        selected.extend(indices[:n_take])

    return np.array(selected, dtype=np.int64)


def _apply_sample_limits(
    data: Dict[str, np.ndarray],
    limit_train: Optional[int],
    limit_test: Optional[int],
    limit_total: Optional[int],
    limit_mode: str = "first",
    class_balanced_train_per_class: Optional[int] = None,
    class_balanced_test_per_class: Optional[int] = None,
    test_balance_mode: str = "natural",
) -> Dict[str, np.ndarray]:
    """Apply sample limits per split.

    Args:
        data: windowed data dict with split, subject_id, etc.
        limit_train: max train windows (None = no limit)
        limit_test: max test windows (None = no limit)
        limit_total: max total windows (proportional distribution)
        limit_mode: "first" (default), "subject_balanced", or "class_balanced"
        class_balanced_train_per_class: max windows per class in train (for class_balanced mode)
        class_balanced_test_per_class: max windows per class in test (for class_balanced mode)
        test_balance_mode: "natural" (keep all test) or "balanced" (limit per class)

    Returns a new data dict with limited arrays.
    """
    # Handle class_balanced mode separately
    if limit_mode == "class_balanced":
        return _apply_class_balanced_limit(
            data,
            train_per_class=class_balanced_train_per_class,
            test_per_class=class_balanced_test_per_class if test_balance_mode == "balanced" else None,
        )

    if limit_train is None and limit_test is None and limit_total is None:
        return data

    # Identify split arrays
    split_arr = data["split"]
    train_mask = split_arr == "train"
    test_mask = split_arr == "test"
    val_mask = split_arr == "val"

    # Determine limits per split
    n_train = int(train_mask.sum())
    n_test = int(test_mask.sum())
    n_val = int(val_mask.sum())
    n_total = len(split_arr)

    # Apply train/test limits
    train_limit = limit_train if limit_train is not None else n_train
    test_limit = limit_test if limit_test is not None else n_test

    if limit_total is not None:
        # Distribute total limit proportionally across splits
        if n_total > 0:
            frac_train = n_train / n_total
            frac_test = n_test / n_total
            train_limit = min(train_limit, int(limit_total * frac_train))
            test_limit = min(test_limit, int(limit_total * frac_test))

    train_limit = min(train_limit, n_train)
    test_limit = min(test_limit, n_test)

    # Build index arrays per split
    if limit_mode == "subject_balanced" and limit_train is not None and limit_train < n_train:
        train_indices = _subject_balanced_indices(data["subject_id"][train_mask], train_limit)
        # Remap to global indices
        global_train_mask = np.where(train_mask)[0]
        train_indices = global_train_mask[train_indices]
    else:
        train_indices = np.where(train_mask)[0][:train_limit]

    test_indices = np.where(test_mask)[0][:test_limit]
    val_indices = np.where(val_mask)[0]  # val gets all remaining

    # Combine and sort
    keep_indices = np.concatenate([train_indices, val_indices, test_indices])
    keep_indices.sort()

    # Slice all arrays
    return {k: (v[keep_indices] if v.dtype != object and v.ndim > 0
                else np.array([v[i] for i in keep_indices], dtype=v.dtype)
                if v.dtype == object
                else v)
            for k, v in data.items()}


def _apply_class_balanced_limit(
    data: Dict[str, np.ndarray],
    train_per_class: Optional[int] = None,
    test_per_class: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Sample up to train_per_class windows per class in train split,
    up to test_per_class per class in test split (if specified).

    Args:
        data: windowed data dict with split, y, etc.
        train_per_class: max windows per class in train (None = no limit)
        test_per_class: max windows per class in test (None = keep all test)

    Returns a new data dict with balanced class sampling.
    """
    split_arr = data["split"]
    y = data["y"]

    train_mask = split_arr == "train"
    test_mask = split_arr == "test"

    # Find number of classes
    n_classes = int(y.max()) + 1

    train_indices: List[int] = []
    test_indices: List[int] = []

    for cls in range(n_classes):
        cls_train_mask = train_mask & (y == cls)
        cls_test_mask = test_mask & (y == cls)

        cls_train_idx = np.where(cls_train_mask)[0]
        cls_test_idx = np.where(cls_test_mask)[0]

        # Sample up to train_per_class for train
        if train_per_class is not None:
            n_train = min(len(cls_train_idx), train_per_class)
            train_indices.extend(cls_train_idx[:n_train].tolist())
        else:
            train_indices.extend(cls_train_idx.tolist())

        # Sample for test if test_per_class specified
        if test_per_class is not None:
            n_test = min(len(cls_test_idx), test_per_class)
            test_indices.extend(cls_test_idx[:n_test].tolist())
        else:
            test_indices.extend(cls_test_idx.tolist())

    keep_indices = np.array(sorted(train_indices + test_indices), dtype=np.int64)

    # Slice all arrays
    return {k: (v[keep_indices] if v.dtype != object and v.ndim > 0
                else np.array([v[i] for i in keep_indices], dtype=v.dtype)
                if v.dtype == object
                else v)
            for k, v in data.items()}


def preprocess_dataset(
    dataset_id: str,
    out_dir: Path,
    seed: int = 42,
    input_path: Optional[Path] = None,
    synthetic_only: bool = True,  # deprecated but kept for backward compat with tests
    limit_train: Optional[int] = None,
    limit_test: Optional[int] = None,
    limit_total: Optional[int] = None,
    limit_mode: str = "first",
    class_balanced_train_per_class: Optional[int] = None,
    class_balanced_test_per_class: Optional[int] = None,
    test_balance_mode: str = "natural",
) -> Path:
    contract = _contract_for(dataset_id)
    contract.split.validate()

    limit_info: Dict[str, object] = {
        "limit_train": limit_train,
        "limit_test": limit_test,
        "limit_total": limit_total,
        "limit_mode": limit_mode,
        "class_balanced_train_per_class": class_balanced_train_per_class,
        "class_balanced_test_per_class": class_balanced_test_per_class,
        "test_balance_mode": test_balance_mode,
    }

    if dataset_id == "synthetic":
        n_channels = 6 if "gyro" in contract.sensor_names else 3
        n_samples = 96
        data = make_synthetic_windows(
            n_samples=n_samples,
            window_size=contract.window.window_size,
            n_channels=n_channels,
            n_classes=max(1, len(contract.label_map)),
            seed=seed,
        )
        metadata: Dict[str, object] = {
            "dataset": dataset_id,
            "seed": seed,
            "window_size": contract.window.window_size,
            "stride_size": contract.window.stride_size,
            "sample_rate_hz": contract.window.sample_rate_hz,
            "n_samples": int(data["X"].shape[0]),
            "n_channels": int(data["X"].shape[2]),
            "label_map": contract.label_map,
            "split_policy": get_dataset_config(dataset_id).split_policy,
            "source": "synthetic",
            "sample_limits": limit_info,
            "output_schema": {
                "X": "(N, W, C) float32",
                "y": "(N,) int64",
                "subject_id": "(N,) int64",
                "node_id": "(N,) int64",
                "sensor_name": "(N,) str",
                "timestamp": "(N,) int64",
                "window_id": "(N,) int64",
                "split": "(N,) str in {train,val,test}",
            },
        }
    else:
        if input_path is None:
            raise ValueError(
                f"--input is required for dataset '{dataset_id}'. "
                f"Use --input swarm_sense/datasets/fixtures/{dataset_id}_tiny "
                f"for the tiny fixture, or point to your manually downloaded dataset."
            )
        if not input_path.exists():
            raise FileNotFoundError(
                f"Input path '{input_path}' does not exist. "
                f"Use --input swarm_sense/datasets/fixtures/{dataset_id}_tiny "
                f"for the tiny fixture, or point to your manually downloaded dataset."
            )
        if dataset_id == "uci_har":
            from .parsers import parse_uci_har
            data = parse_uci_har(input_path)
        elif dataset_id == "wisdm":
            from .parsers import parse_wisdm
            data = parse_wisdm(input_path)
        elif dataset_id == "pamap2":
            from .parsers import parse_pamap2
            data = parse_pamap2(input_path)
        elif dataset_id == "mhealth":
            from .parsers import parse_mhealth
            data = parse_mhealth(input_path)
        else:
            raise ValueError(f"No parser available for dataset '{dataset_id}'.")

        # Apply sample limits after parsing
        data = _apply_sample_limits(
            data,
            limit_train,
            limit_test,
            limit_total,
            limit_mode,
            class_balanced_train_per_class,
            class_balanced_test_per_class,
            test_balance_mode,
        )

        # Collect subject distribution after limiting
        split_arr = data["split"]
        train_subjects = np.unique(data["subject_id"][split_arr == "train"])

        metadata = {
            "dataset": dataset_id,
            "seed": seed,
            "source": str(input_path.resolve()),
            "label_map": contract.label_map,
            "split_policy": get_dataset_config(dataset_id).split_policy,
            "n_samples": int(data["X"].shape[0]),
            "n_channels": int(data["X"].shape[2]),
            "sample_limits": {
                **limit_info,
                "limit_mode": limit_mode,
                "n_train_subjects": int(len(train_subjects)),
            },
            "output_schema": {
                "X": "(N, W, C) float32",
                "y": "(N,) int64",
                "subject_id": "(N,) int64",
                "node_id": "(N,) int64",
                "sensor_name": "(N,) str",
                "timestamp": "(N,) int64",
                "window_id": "(N,) int64",
                "split": "(N,) str in {train,val,test}",
            },
        }

    return write_windowed_npz(out_dir=out_dir, dataset_id=dataset_id, data=data, metadata=metadata)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwarmSense preprocessing CLI for Phase 1.")
    parser.add_argument("--dataset", required=True, choices=list_datasets())
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--input", type=Path, default=None,
                        help="Input directory for real datasets (e.g., fixtures/uci_har_tiny). "
                             "Required for uci_har/wisdm unless using synthetic.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", "--limit-train-samples", type=int, default=None,
                        dest="limit_train", action="store",
                        help="Limit number of train windows (real datasets only)")
    parser.add_argument("--limit-test", "--limit-test-samples", type=int, default=None,
                        dest="limit_test", action="store",
                        help="Limit number of test windows (real datasets only)")
    parser.add_argument("--limit-samples", type=int, default=None,
                        help="Limit total windows across all splits (real datasets only). "
                             "Distributed proportionally across splits.")
    parser.add_argument("--limit-mode", type=str, default="first",
                        choices=["first", "subject_balanced", "class_balanced"],
                        help="Sampling mode: 'first' (default) takes first N windows, "
                             "'subject_balanced' round-robins across train subjects, "
                             "'class_balanced' samples equally across classes.")
    parser.add_argument("--class-balanced-train-per-class", type=int, default=None,
                        help="Max windows per class in train split (class_balanced mode only)")
    parser.add_argument("--class-balanced-test-per-class", type=int, default=None,
                        help="Max windows per class in test split (class_balanced mode only)")
    parser.add_argument("--test-balance-mode", type=str, default="natural",
                        choices=["natural", "balanced"],
                        help="Test sampling mode: 'natural' keeps all test windows, "
                             "'balanced' limits per class (class_balanced mode only)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_path = preprocess_dataset(
        dataset_id=args.dataset,
        out_dir=Path(args.out),
        seed=args.seed,
        input_path=args.input,
        limit_train=args.limit_train,
        limit_test=args.limit_test,
        limit_total=args.limit_samples,
        limit_mode=args.limit_mode,
        class_balanced_train_per_class=args.class_balanced_train_per_class,
        class_balanced_test_per_class=args.class_balanced_test_per_class,
        test_balance_mode=args.test_balance_mode,
    )
    print(json.dumps({"dataset": args.dataset, "output": str(out_path.resolve())}, indent=2))


if __name__ == "__main__":
    main()
