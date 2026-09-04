from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autorole.data.room_climate_source import (
    acquire_development,
    development_plan,
    git_blob_sha1,
    load_boundary,
    parse_tree,
    select_development,
)


def _blob(path: str, data: bytes) -> dict:
    return {"path": path, "type": "blob", "size": len(data), "sha": git_blob_sha1(data)}


def _fixture_boundary() -> dict:
    boundary = load_boundary()
    boundary["source"]["blobs"] = 148
    boundary["source"]["blob_bytes"] = 148
    return boundary


def _fixture_tree(boundary: dict) -> tuple[dict, dict[str, bytes]]:
    contents: dict[str, bytes] = {}
    rows = []
    for prefix, count in (("A", 60), ("B", 44), ("C", 40)):
        for index in range(1, count + 1):
            path = f"datasets-location_{prefix}/room_climate-location_{prefix}-measurement{index:02d}.csv"
            contents[path] = bytes([index % 251])
            rows.append(_blob(path, contents[path]))
    for path in ("README.md", "floor-plan-location_A.pdf", "floor-plan-location_B.pdf", "floor-plan-location_C.pdf"):
        contents[path] = b"x"
        rows.append(_blob(path, contents[path]))
    return {"sha": boundary["source"]["tree"], "truncated": False, "tree": rows}, contents


def test_frozen_boundary_has_unopened_location_c() -> None:
    boundary = load_boundary()
    assert boundary["source"]["commit"] == "f26ea405fbaa7e72c71bcb356ce598b16e6a8ea3"
    assert boundary["source"]["tree"] == "f621280ffeec53a79b56fb16769546adeba19c3e"
    prior = boundary["source"]["project_prior_use"]
    assert prior["values_or_labels_opened_by_autorole_before_metadata_freeze"] is False
    assert prior["development_locations_opened_after_metadata_freeze"] == ["A", "B"]
    assert prior["held_location_C_opened"] is False
    assert json.loads(json.dumps(boundary))["date"] == "2026-09-04"
    assert boundary["acquisition_boundary"]["development_open"]["forbidden"] == [
        "location_C_CSVs",
        "floorplan_C",
    ]


def test_git_blob_identity_matches_git_object_format() -> None:
    data = b"abc\n"
    expected = hashlib.sha1(b"blob 4\0abc\n", usedforsecurity=False).hexdigest()
    assert git_blob_sha1(data) == expected


def test_development_selection_excludes_location_c() -> None:
    boundary = _fixture_boundary()
    tree, _ = _fixture_tree(boundary)
    blobs = parse_tree(tree, boundary)
    selected = select_development(blobs)
    assert len(selected) == 107
    assert sum(row.path.startswith("datasets-location_A/") for row in selected) == 60
    assert sum(row.path.startswith("datasets-location_B/") for row in selected) == 44
    assert not any("location_C" in row.path for row in selected)
    plan = development_plan(boundary, tree)
    assert plan["held_location_C_opened"] is False


def test_truncated_or_changed_tree_is_rejected() -> None:
    boundary = _fixture_boundary()
    tree, _ = _fixture_tree(boundary)
    with pytest.raises(ValueError, match="complete tree"):
        parse_tree({**tree, "truncated": True}, boundary)
    with pytest.raises(ValueError, match="complete tree"):
        parse_tree({**tree, "sha": "0" * 40}, boundary)


def test_acquisition_verifies_every_blob_and_writes_only_development(tmp_path: Path) -> None:
    boundary = _fixture_boundary()
    tree, contents = _fixture_tree(boundary)

    def fetch(url: str) -> bytes:
        path = url.split(f"/{boundary['source']['commit']}/", 1)[1]
        return contents[path]

    manifest = acquire_development(boundary, tree, root=tmp_path, fetch_bytes=fetch, workers=4)
    assert manifest["file_count"] == 107
    assert manifest["held_location_C_opened"] is False
    assert not (tmp_path / "datasets-location_C").exists()
    assert (tmp_path / "datasets-location_A/room_climate-location_A-measurement01.csv").is_file()
    assert all(len(row["sha256"]) == 64 for row in manifest["files"])
    assert (tmp_path / "development_manifest.json").is_file()


def test_bad_download_never_materializes(tmp_path: Path) -> None:
    boundary = _fixture_boundary()
    tree, _ = _fixture_tree(boundary)
    with pytest.raises(ValueError, match="identity mismatch"):
        acquire_development(boundary, tree, root=tmp_path, fetch_bytes=lambda _: b"bad", workers=1)
    assert not any(tmp_path.rglob("*.csv"))
