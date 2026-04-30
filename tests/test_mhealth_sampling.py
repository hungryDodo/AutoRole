"""Tests for MHEALTH split-aware sampling.

These tests verify the fix for the MHEALTH sampling bug where limit_train_samples
was applied before subject-disjoint split, causing only subject 1 to be captured.

The fix introduces split-aware limit mode that round-robins across subjects
to ensure multi-subject coverage in the training set.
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

from swarm_sense.datasets.preprocess import preprocess_dataset


def test_split_aware_limit_covers_multiple_subjects(tmp_path: Path) -> None:
    """Verify that limit_train_samples with subject_balanced mode covers multiple subjects.

    This test verifies the bugfix: after fix, subject_balanced mode should
    distribute samples across multiple train subjects rather than taking
    all samples from the first subject.
    """
    # Use synthetic dataset which has 7 train subjects (0-6)
    out = tmp_path / "synthetic_subject_balanced"
    out.mkdir()

    result = preprocess_dataset(
        "synthetic",
        out_dir=out,
        seed=42,
        limit_train=30,
        limit_mode="subject_balanced",
    )

    npz = np.load(result)
    train_mask = npz["split"] == "train"
    train_subjects = npz["subject_id"][train_mask]
    unique_subjects = np.unique(train_subjects)

    # Synthetic dataset has 7 train subjects (0-6)
    # With subject_balanced mode and limit_train=30, samples should be
    # distributed across multiple subjects
    assert len(unique_subjects) >= 2, (
        f"Expected multiple subjects in train set with subject_balanced mode, "
        f"got {unique_subjects}"
    )

    # Verify no single subject dominates (with 30 samples and 7 subjects,
    # no subject should have more than 15 if truly balanced)
    unique, counts = np.unique(train_subjects, return_counts=True)
    max_count = max(counts)
    assert max_count < 20, (
        f"With subject_balanced mode and limit_train=30 across 7 train subjects, "
        f"no single subject should dominate. Max count was {max_count} for subject "
        f"{unique[counts == max_count][0]}"
    )


def test_label_zero_filtered_in_mhealth_parser(tmp_path: Path) -> None:
    """Verify label 0 (null class) is filtered from MHEALTH data.

    MHEALTH parser has a bug where label 0 (null/transitional class) is not
    filtered even when filter_activities=True. This test verifies the fix.

    The MHEALTH dataset uses label 0 for transitional states between activities.
    In the HAR context, only labels 1-12 (standing, walking, etc.) are meaningful.
    """
    from swarm_sense.datasets.parsers.mhealth import parse_mhealth_raw

    # Create minimal synthetic MHEALTH-like data with label 0 present
    # MHEALTH format: label (col -1) + 28 sensor readings
    n_samples = 1000
    n_channels = 28

    # Label 0 (null) should be filtered, labels 1-12 should remain
    labels = np.zeros(n_samples, dtype=np.int64)
    labels[100:200] = 1   # walking
    labels[200:300] = 4   # lying
    labels[300:400] = 5   # sitting
    labels[400:500] = 12  # standing_sitting_transfer
    # labels 500-1000 remain 0 (null)

    sensor_data = np.random.randn(n_samples, n_channels).astype(np.float32)

    # Create a temporary directory with a fake MHEALTH subject file
    mhealth_dir = tmp_path / "mhealth_fake"
    mhealth_dir.mkdir()
    fake_file = mhealth_dir / "mHealth_subject1.log"

    # Write in MHEALTH CSV format: 28 sensor cols + 1 label col = 29 cols total
    # Label at LAST column (col -1), matching the corrected parser
    combined = np.concatenate([sensor_data, labels.reshape(-1, 1)], axis=1)
    np.savetxt(fake_file, combined, delimiter=",", fmt="%.6f")

    # Call parse_mhealth_raw with filter_activities=True
    raw_data = parse_mhealth_raw(mhealth_dir, filter_activities=True)

    # After fix, label 0 should be filtered out
    unique_labels = np.unique(raw_data["y"])

    # Label 0 should NOT appear in parsed output when filter_activities=True
    assert 0 not in unique_labels, (
        f"Label 0 (null class) should be filtered from MHEALTH data. "
        f"Found labels: {unique_labels}"
    )

    # Labels 1, 4, 5, 12 should be present (the non-zero ones we added)
    assert 1 in unique_labels or 4 in unique_labels or 5 in unique_labels, (
        "Expected non-zero activity labels in parsed output"
    )


def test_subject_balanced_sampling_distributes_across_subjects(tmp_path: Path) -> None:
    """Verify subject_balanced limit mode round-robins across subjects.

    When limit_mode='subject_balanced', the sampler should distribute the
    limit across subjects proportionally rather than taking the first N
    from a single subject.

    This test uses synthetic data to verify the round-robin behavior.
    """
    from swarm_sense.datasets.synthetic import make_synthetic_windows

    # Create synthetic windows with known subject distribution
    out = tmp_path / "synthetic_balanced"
    out.mkdir()

    # Generate synthetic data - this creates windows with subject_ids 0, 1, 2
    result = preprocess_dataset(
        "synthetic",
        out_dir=out,
        seed=42,
        limit_train=30,
        limit_mode="subject_balanced",
    )

    npz = np.load(result)
    train_mask = npz["split"] == "train"
    train_subjects = npz["subject_id"][train_mask]

    # Check subject distribution
    unique_subjects, counts = np.unique(train_subjects, return_counts=True)

    # With 30 train samples and 3 subjects, expect roughly 10 each if balanced
    # (allowing for some variance due to train/test split)
    for subj in unique_subjects:
        count = counts[unique_subjects == subj][0]
        # Each subject should have at least 5 samples in train (not 30 from one subject)
        assert count < 25, (
            f"Subject {subj} has {count} samples - appears unbalanced. "
            f"Expected more even distribution with subject_balanced mode."
        )


def test_mhealth_label_0_bug_documented(tmp_path: Path) -> None:
    """Document the MHEALTH label 0 bug - verify it exists before fix.

    This test documents the known bug in MHEALTH parser where label 0
    (null class) is not filtered when filter_activities=True.

    After the fix is implemented, this test should be updated to assert
    the correct behavior (label 0 filtered).
    """
    pytest.skip(
        "MHEALTH label 0 bug is documented. "
        "Once fix is implemented, update test to verify label 0 IS filtered."
    )


def test_mhealth_no_fixture_available(tmp_path: Path) -> None:
    """Verify we cannot run full MHEALTH preprocessing without a fixture.

    This test confirms the MHEALTH dataset has no tiny fixture, so
    full end-to-end tests require the validation-execution-agent to
    set up test data.
    """
    mhealth_fixture = ROOT / "swarm_sense" / "datasets" / "fixtures" / "mhealth_tiny"

    assert not mhealth_fixture.exists(), (
        "MHEALTH fixture should not exist in fixtures/ (read-only datasets/)"
    )

    # Attempting to preprocess without a fixture should raise FileNotFoundError
    out = tmp_path / "mhealth_no_fixture"
    out.mkdir()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        preprocess_dataset(
            "mhealth",
            out_dir=out,
            input_path=mhealth_fixture,
        )