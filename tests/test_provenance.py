from __future__ import annotations

from pathlib import Path

import pytest

from autorole.utils.provenance import (
    file_evidence,
    source_snapshot,
    verify_file_evidence,
)


def test_file_evidence_detects_content_changes(tmp_path: Path) -> None:
    artifact = tmp_path / "image.hex"
    artifact.write_bytes(b"first")
    evidence = file_evidence(
        artifact, purpose="flashable_intel_hex", reproducible=True
    )

    assert verify_file_evidence(evidence) == artifact.resolve()
    artifact.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256 changed"):
        verify_file_evidence(evidence)


def test_source_snapshot_binds_names_and_contents(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    source = root / "source"
    source.mkdir(parents=True)
    (source / "one.cpp").write_text("one\n", encoding="utf-8")
    first = source_snapshot(root, ["source"])

    (source / "one.cpp").write_text("two\n", encoding="utf-8")
    second = source_snapshot(root, ["source"])

    assert first["file_count"] == 1
    assert first["sha256"] != second["sha256"]
