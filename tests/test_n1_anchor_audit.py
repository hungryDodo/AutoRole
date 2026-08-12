"""Read-only N1 audit accepts only canonical roots and reports both rosters."""

from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _audit_namespace() -> dict[str, object]:
    return runpy.run_path(str(ROOT / "scripts" / "audit_n1_anchor_data.py"))


def test_dry_audit_reports_prepared_and_raw_rosters_but_keeps_provenance_gaps() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/audit_n1_anchor_data.py"], cwd=ROOT,
        check=True, capture_output=True, text=True,
    )
    report = json.loads(completed.stdout)
    assert report["schema"] == "autorole.n1.read-only-audit.v2"
    assert [item["status"] for item in report["anchors"]] == ["NOT_READY"] * 3
    assert all(item["prepared"]["all_expected_files_match"] for item in report["anchors"])
    assert all(item["raw"]["all_expected_files_match"] for item in report["anchors"])
    assert "groups_by_time" in report["anchors"][1]["missing_evidence"]
    assert "group_reset" in report["anchors"][2]["missing_evidence"]


def test_audit_rejects_arbitrary_project_or_external_root(tmp_path: Path) -> None:
    build_report = _audit_namespace()["build_report"]
    with pytest.raises(ValueError, match="canonical project"):
        build_report(tmp_path)
    completed = subprocess.run(
        [sys.executable, "scripts/audit_n1_anchor_data.py", "--external-raw-root", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "configured read-only" in completed.stderr


def test_audit_rejects_symlink_candidate_without_following(tmp_path: Path) -> None:
    record = _audit_namespace()["_record"]

    target = tmp_path / "target.txt"
    target.write_text("fixture", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    row = record(tmp_path, "link.txt", "0" * 64)
    assert row["found"] is False
    assert row["actual_sha256"] is None

    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    (outside / "nested.txt").write_text("fixture", encoding="utf-8")
    (tmp_path / "nested").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        record(tmp_path, "nested/nested.txt", "0" * 64)
