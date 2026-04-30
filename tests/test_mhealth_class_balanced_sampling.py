"""Tests for class-balanced sampling logic.

Tests the _apply_class_balanced_limit function directly with
synthetic data to avoid expensive end-to-end preprocessing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.preprocess import _apply_class_balanced_limit


def make_data(split_arr: np.ndarray, y_arr: np.ndarray) -> dict:
    """Helper to build a minimal windowed data dict."""
    n = len(split_arr)
    return {
        "split": split_arr,
        "y": y_arr,
        "X": np.zeros((n, 10, 29), dtype=np.float32),
        "subject_id": np.zeros(n, dtype=np.int64),
        "node_id": np.zeros(n, dtype=np.int64),
    }


def test_class_balanced_represents_all_classes() -> None:
    """class_balanced mode should sample from every class in train set."""
    # 5 train samples across 3 classes (class 2 has 0 train samples)
    split = np.array(["train", "train", "train", "test", "test"])
    y = np.array([0, 0, 1, 1, 2])

    data = make_data(split, y)
    result = _apply_class_balanced_limit(data, train_per_class=10)

    train_mask = result["split"] == "train"
    train_y = result["y"][train_mask]
    unique = np.unique(train_y)

    # Classes 0 and 1 should appear in train; class 2 had no train samples
    assert len(unique) == 2
    assert 0 in unique
    assert 1 in unique


def test_class_balanced_respects_limit_per_class() -> None:
    """train_per_class should limit samples per class in train split."""
    # 15 train samples: 8 class-0, 4 class-1, 3 class-2
    split = np.array(["train"] * 15 + ["test"] * 5)
    y = np.array([0] * 8 + [1] * 4 + [2] * 3 + [0] * 2 + [1] * 3)

    data = make_data(split, y)
    result = _apply_class_balanced_limit(data, train_per_class=3)

    train_mask = result["split"] == "train"
    train_y = result["y"][train_mask]

    # Should have at most 3 samples per class
    for cls in [0, 1, 2]:
        count = int((train_y == cls).sum())
        assert count <= 3, f"Class {cls} has {count} train samples, expected <= 3"


def test_class_balanced_preserves_test_set() -> None:
    """Test set should be preserved in full when test_per_class is None."""
    split = np.array(["train", "train", "test", "test", "test"])
    y = np.array([0, 1, 0, 1, 2])

    data = make_data(split, y)
    result = _apply_class_balanced_limit(data, train_per_class=1)

    test_mask = result["split"] == "test"
    assert test_mask.sum() == 3, "All 3 test samples should be preserved"


def test_class_balanced_empty_class_handled() -> None:
    """Classes with zero samples should not cause errors."""
    split = np.array(["train", "train", "train"])
    y = np.array([0, 0, 0])  # Only class 0 present

    data = make_data(split, y)
    result = _apply_class_balanced_limit(data, train_per_class=1)

    train_mask = result["split"] == "train"
    train_y = result["y"][train_mask]
    unique = np.unique(train_y)

    assert len(unique) == 1
    assert unique[0] == 0


def test_class_balanced_sparse_classes() -> None:
    """Sparse classes (1 sample) should be included when limit is >= 1."""
    # Class 0: 1 train, Class 1: 50 train
    split = np.array(["train"] * 51 + ["test"] * 10)
    y = np.array([0] + [1] * 50 + [0] * 5 + [1] * 5)

    data = make_data(split, y)
    result = _apply_class_balanced_limit(data, train_per_class=5)

    train_mask = result["split"] == "train"
    train_y = result["y"][train_mask]

    # Both classes should be represented
    unique = np.unique(train_y)
    assert 0 in unique and 1 in unique
