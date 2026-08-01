from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autorole.hardware.ppk2_retention import prune_analyzed_raw


def _capture(tmp_path: Path, *, status: str = "complete", sha: str | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    raw = run / "samples.raw32le"
    raw.write_bytes(b"accepted-raw-words")
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "autorole.ppk2-source-capture",
                "status": status,
                "raw_bytes": raw.stat().st_size,
                "raw_integrity": {"valid": True},
            }
        ),
        encoding="utf-8",
    )
    (run / "role_energy.json").write_text(
        json.dumps(
            {
                "schema": "autorole.ppk2-role-energy",
                "capture_status": status,
                "raw_sha256": digest if sha is None else sha,
                "raw_integrity": {"valid": True},
                "markers": {"valid": True},
            }
        ),
        encoding="utf-8",
    )
    return run


def test_raw_prune_is_read_only_without_explicit_delete(tmp_path):
    run = _capture(tmp_path)

    result = prune_analyzed_raw([run])

    assert result["dry_run"] is True
    assert result["candidate_count"] == 1
    assert result["deleted_count"] == 0
    assert (run / "samples.raw32le").is_file()
    assert not (run / "raw_retention.json").exists()


def test_raw_prune_deletes_only_raw_and_leaves_a_tombstone(tmp_path):
    run = _capture(tmp_path)

    result = prune_analyzed_raw([run], delete=True)

    assert result["deleted_count"] == 1
    assert not (run / "samples.raw32le").exists()
    assert (run / "manifest.json").is_file()
    assert (run / "role_energy.json").is_file()
    tombstone = json.loads((run / "raw_retention.json").read_text(encoding="utf-8"))
    assert tombstone["status"] == "verified_analysis_retained_raw_deleted"
    assert tombstone["raw_sha256"] == result["candidates"][0]["raw_sha256"]


@pytest.mark.parametrize(
    ("status", "sha", "message"),
    [
        ("aborted", None, "not complete"),
        ("complete", "0" * 64, "SHA-256"),
    ],
)
def test_raw_prune_fails_closed(status, sha, message, tmp_path):
    run = _capture(tmp_path, status=status, sha=sha)

    with pytest.raises(ValueError, match=message):
        prune_analyzed_raw([run], delete=True)

    assert (run / "samples.raw32le").is_file()


def test_raw_prune_rejects_missing_analysis(tmp_path):
    run = _capture(tmp_path)
    (run / "role_energy.json").unlink()

    with pytest.raises(ValueError, match="exactly one"):
        prune_analyzed_raw([run], delete=True)

    assert (run / "samples.raw32le").is_file()
