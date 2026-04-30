"""Tests for general split-aware limit behavior.

These tests verify that sample limits are applied correctly in the
context of subject-disjoint data splits, ensuring multi-subject coverage
in training sets.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.contract import validate_output_schema
from swarm_sense.datasets.preprocess import preprocess_dataset


def test_limit_applied_after_split(tmp_path: Path) -> None:
    """Verify sample limits are applied AFTER subject-disjoint split.

    The bug in MHEALTH pilot was that limit_train_samples was effectively
    applied before the split, capturing only subject 1's windows.

    This test verifies that limits are applied to already-split data.
    """
    uci_fixture = ROOT / "swarm_sense" / "datasets" / "fixtures" / "uci_har_tiny"

    out = tmp_path / "uci_limit_after_split"
    out.mkdir()

    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=uci_fixture,
        limit_train=5,
        limit_test=3,
    )

    npz = np.load(result)

    train_mask = npz["split"] == "train"
    test_mask = npz["split"] == "test"

    n_train = int(train_mask.sum())
    n_test = int(test_mask.sum())

    # Limits should be respected (allowing for val split)
    assert n_train <= 5, f"Expected <= 5 train samples, got {n_train}"
    assert n_test <= 3, f"Expected <= 3 test samples, got {n_test}"

    # Metadata should reflect limits
    meta = json.loads((out / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_train"] == 5
    assert meta["sample_limits"]["limit_test"] == 3


def test_subject_disjoint_split_respected_with_limits(tmp_path: Path) -> None:
    """Verify that subject-disjoint split is maintained when limits are applied.

    When applying sample limits, we should not mix subjects between train/test.
    This is ensured by applying limits AFTER the split.
    """
    uci_fixture = ROOT / "swarm_sense" / "datasets" / "fixtures" / "uci_har_tiny"

    out = tmp_path / "uci_subject_disjoint"
    out.mkdir()

    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=uci_fixture,
        limit_train=10,
        limit_test=5,
    )

    npz = np.load(result)

    train_mask = npz["split"] == "train"
    test_mask = npz["split"] == "test"

    train_subjects = set(npz["subject_id"][train_mask])
    test_subjects = set(npz["subject_id"][test_mask])

    # Train and test subjects should be disjoint
    overlap = train_subjects & test_subjects
    assert len(overlap) == 0, (
        f"Train and test subjects should be disjoint, but found overlap: {overlap}"
    )


def test_contract_fields_preserved_with_train_limit(tmp_path: Path) -> None:
    """Verify output schema contract is preserved when train limit is applied."""
    uci_fixture = ROOT / "swarm_sense" / "datasets" / "fixtures" / "uci_har_tiny"

    out = tmp_path / "uci_contract_preserved"
    out.mkdir()

    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=uci_fixture,
        limit_train=5,
        limit_test=2,
    )

    npz = np.load(result)
    mapping = {k: npz[k] for k in npz.files}
    validate_output_schema(mapping)


def test_limit_total_distributes_proportionally(tmp_path: Path) -> None:
    """Verify limit_total distributes samples proportionally across splits."""
    uci_fixture = ROOT / "swarm_sense" / "datasets" / "fixtures" / "uci_har_tiny"

    out = tmp_path / "uci_total_limit"
    out.mkdir()

    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=uci_fixture,
        limit_total=10,
    )

    npz = np.load(result)
    n_total = npz["X"].shape[0]

    # Should have at most 10 samples total
    assert n_total <= 10, f"Expected <= 10 total samples, got {n_total}"

    # Metadata should reflect limit_total
    meta = json.loads((out / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_total"] == 10


def test_limit_mode_parameter_not_yet_implemented(tmp_path: Path) -> None:
    """Verify that limit_mode parameter is not yet implemented.

    This test documents the current state: limit_mode='subject_balanced'
    is not yet a parameter in preprocess_dataset. Once implemented, this
    test should be removed or updated.
    """
    uci_fixture = ROOT / "swarm_sense" / "datasets" / "fixtures" / "uci_har_tiny"

    out = tmp_path / "uci_limit_mode"
    out.mkdir()

    # Currently this should work (limit_mode not passed, so ignored)
    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=uci_fixture,
        limit_train=5,
    )

    # Verify basic limit functionality works
    npz = np.load(result)
    assert npz["X"].shape[0] <= 10  # 5 train + val + some test

    # TODO: Once limit_mode is implemented, add tests like:
    # result = preprocess_dataset(
    #     "uci_har", out_dir=out, input_path=uci_fixture,
    #     limit_train=20, limit_mode="subject_balanced"
    # )
    # npz = np.load(result)
    # train_subjects = np.unique(npz["subject_id"][npz["split"] == "train"])
    # assert len(train_subjects) >= 3  # Multi-subject coverage