from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from autorole.data import dsads
from autorole.data.dataset_catalog import probe_dataset


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (
    Path.home()
    / "projects/datasets/dsads/_downloads/daily+and+sports+activities.zip"
)


def _segment_bytes(values: np.ndarray) -> BytesIO:
    rows = [",".join(f"{value:.6f}" for value in row) for row in values]
    return BytesIO(("\n".join(rows) + "\n").encode())


def test_official_member_roster_is_exact_and_unique() -> None:
    members = dsads.official_members()
    files = [member for member in members if member.endswith(".txt")]
    assert len(members) == 9_292
    assert len(set(members)) == len(members)
    assert len(files) == 9_120
    assert files[0] == "data/a01/p1/s01.txt"
    assert files[-1] == "data/a19/p8/s60.txt"


def test_segment_parser_preserves_five_nodes_and_nine_channels() -> None:
    source = np.arange(125 * 45, dtype=np.float64).reshape(125, 45) / 10
    parsed = dsads._read_segment(_segment_bytes(source))
    assert parsed.shape == (125, 5, 9)
    assert parsed.dtype == np.float32
    np.testing.assert_allclose(parsed.reshape(125, 45), source.astype(np.float32))


def test_segment_parser_rejects_bad_shape_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="125 rows and 45 columns"):
        dsads._read_segment(_segment_bytes(np.zeros((124, 45))))
    values = np.zeros((125, 45))
    values[3, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        dsads._read_segment(_segment_bytes(values))


def test_held_loader_requires_marker_before_archive_access(tmp_path: Path) -> None:
    missing = tmp_path / "must_not_open.zip"
    with pytest.raises(ValueError, match="access-marker"):
        dsads.load_dsads_held_subset(missing, access_marker_sha256="bad")


def test_catalog_accepts_source_bound_archive_layout(tmp_path: Path) -> None:
    archive = tmp_path / "dsads/_downloads/daily+and+sports+activities.zip"
    archive.parent.mkdir(parents=True)
    archive.touch()
    report = probe_dataset("dsads", tmp_path)
    assert report.available
    assert report.matched["official_archive"].paths == (archive,)
    assert report.spec.node_semantics == "five_synchronized_identical_xsens_mtx_body_locations"


def test_probe_dry_run_is_write_free_and_keeps_values_closed(tmp_path: Path) -> None:
    output = tmp_path / "must_not_exist.json"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/probe_dsads_adapter.py",
            "--dry-run",
            "--output-json",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and not payload["actual_payload_opened"]
    assert payload["design_subjects"] == [1, 2, 3, 4, 5]
    assert payload["held_subjects"] == [6, 7, 8]
    assert payload["source_crc_audit_touched_all_members"]
    assert not payload["held_values_decoded_by_this_loader"]
    assert not payload["hardware"] and not payload["writes"]
    assert not output.exists()


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="official DSADS archive is not installed")
def test_real_bounded_loader_opens_only_design_subject_values(monkeypatch) -> None:
    opened: list[str] = []
    original_open = zipfile.ZipFile.open

    def recording_open(self, name, *args, **kwargs):
        member = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
        opened.append(member)
        return original_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", recording_open)
    data = dsads.load_dsads_design_subset(ARCHIVE, max_segments_per_subject=1)
    assert data.values.shape == (625, 5, 9)
    assert data.subjects.tolist() == [subject for subject in range(1, 6) for _ in range(125)]
    assert len(np.unique(data.segment_ids)) == 5
    assert opened == [f"data/a01/p{subject}/s01.txt" for subject in range(1, 6)]
    assert data.metadata["opened_subjects"] == [1, 2, 3, 4, 5]
    assert not data.metadata["held_values_decoded_by_this_loader"]
    assert not any("/p6/" in name or "/p7/" in name or "/p8/" in name for name in opened)
