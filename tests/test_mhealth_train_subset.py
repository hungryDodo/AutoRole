from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from autorole.data import mhealth_train_subset as mh


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path.home() / "projects/datasets/mhealth/_downloads/mhealth+dataset.zip"


def test_labeled_segments_reset_on_null_gap_and_label_change():
    selected = np.zeros((8, 10), dtype=np.float64)
    selected[:, -1] = np.asarray([0, 1, 1, 0, 1, 2, 2, 0])
    selected[:, :-1] = np.arange(72).reshape(8, 9)
    values, labels, segments, steps = mh._labeled_segments(selected, subject=3)
    assert values.shape == (5, 3, 3)
    assert labels.tolist() == [1, 1, 1, 2, 2]
    assert segments.tolist() == [3000, 3000, 3001, 3002, 3002]
    assert steps.tolist() == [0, 1, 0, 0, 1]


def test_official_archive_roster_and_identity_are_frozen():
    assert mh.ARCHIVE_SHA256 == (
        "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
    )
    assert mh.ARCHIVE_SIZE_BYTES == 75_567_983
    assert mh.TRAIN_ONLY_SUBJECTS == (1, 2, 3, 4, 5, 6)
    assert mh.OUTCOME_CLOSED_SUBJECTS == (7, 8, 9, 10)
    assert set(mh.official_members()) == {
        "MHEALTHDATASET/", "MHEALTHDATASET/README.txt",
        *(mh.subject_member(subject) for subject in range(1, 11)),
    }


def test_real_limited_load_opens_only_six_design_members(monkeypatch):
    opened: list[str] = []
    original = zipfile.ZipFile.open

    def recording_open(self, name, *args, **kwargs):
        opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else str(name))
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", recording_open)
    data = mh.load_mhealth_train_subset(ARCHIVE, max_rows_per_subject=20_000)
    assert data.values.shape[1:] == (3, 3)
    assert data.metadata["opened_subjects"] == [1, 2, 3, 4, 5, 6]
    assert opened == [mh.subject_member(subject) for subject in mh.TRAIN_ONLY_SUBJECTS]
    assert not set(opened).intersection(
        mh.subject_member(subject) for subject in mh.OUTCOME_CLOSED_SUBJECTS)
    assert not data.metadata["outcome_closed_members_opened"]


def test_held_loader_requires_marker_before_opening_archive(monkeypatch):
    opened = []
    monkeypatch.setattr(mh, "verified_archive", lambda *_args, **_kwargs: opened.append(True))
    with pytest.raises(ValueError, match="once-only access marker"):
        mh.load_mhealth_held_subset(ARCHIVE, access_marker_sha256="invalid")
    assert opened == []


def test_probe_dry_run_is_write_free_and_keeps_payload_closed():
    completed = subprocess.run([
        sys.executable, "scripts/probe_mhealth_train_subset.py", "--dry-run",
    ], cwd=ROOT, check=True, capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    assert payload["ready"] and not payload["actual_payload_opened"]
    assert payload["design_subjects"] == [1, 2, 3, 4, 5, 6]
    assert payload["outcome_closed_subjects"] == [7, 8, 9, 10]
    assert not payload["hardware"]
