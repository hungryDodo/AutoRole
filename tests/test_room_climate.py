from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.room_climate import (
    LOCATION_NODES,
    load_development_measurements,
    parse_measurement,
    profile_development,
)
from autorole.data.room_climate_source import git_blob_sha1


ROOT = Path(__file__).resolve().parents[1]
REAL_ROOT = Path.home() / "projects/datasets/room_climate"


def _write_measurement(
    path: Path, location: str, *, bad_time: bool = False, duplicate: bool = False
) -> dict:
    nodes = LOCATION_NODES[location]
    lines = []
    event_id = 1
    for second in range(12):
        node = nodes[second % len(nodes)]
        occupancy = int(3 <= second < 9)
        absolute = 1_000_000 + second * 1_000
        if bad_time and second == 7:
            absolute -= 2_000
        lines.append(
            f"{event_id}, {absolute}, {second}, {node}, {20 + second / 10:.2f}, "
            f"{40 + second / 10:.3f}, 100, 200, {occupancy}, {occupancy}, 0, 0\n"
        )
        event_id += 1
        if duplicate and second == 6:
            lines.append(
                f"{event_id}, {absolute}, {second}, {node}, {20 + second / 10:.2f}, "
                f"{40 + second / 10:.3f}, 100, 200, {occupancy}, {occupancy}, 0, 0\n"
            )
            event_id += 1
    raw = "".join(lines).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {
        "path": path.as_posix(),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "git_blob_sha1": git_blob_sha1(raw),
    }


def test_parser_preserves_native_asynchronous_rows(tmp_path: Path) -> None:
    path = tmp_path / "room_climate-location_A-measurement01.csv"
    source = _write_measurement(path, "A")
    item = parse_measurement(path, source_row=source)

    assert item.location == "A"
    assert item.measurement_id == 1
    assert item.climate.shape == (12, 2)
    assert tuple(item.node_id[:5]) == (1, 2, 3, 4, 1)
    assert item.occupancy.tolist() == [False] * 3 + [True] * 6 + [False] * 3
    assert not item.climate.flags.writeable


def test_parser_collapses_only_exact_physical_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "room_climate-location_A-measurement01.csv"
    source = _write_measurement(path, "A", duplicate=True)
    item = parse_measurement(path, source_row=source)
    assert item.source_row_count == 13
    assert len(item.event_id) == 12
    assert item.exact_duplicate_rows_collapsed == 1


def test_parser_rejects_time_reversal_before_task_use(tmp_path: Path) -> None:
    path = tmp_path / "room_climate-location_B-measurement01.csv"
    source = _write_measurement(path, "B", bad_time=True)
    with pytest.raises(ValueError, match="timestamps"):
        parse_measurement(path, source_row=source)


def test_profile_rejects_incomplete_case_roster(tmp_path: Path) -> None:
    path = tmp_path / "room_climate-location_A-measurement01.csv"
    item = parse_measurement(path, source_row=_write_measurement(path, "A"))
    with pytest.raises(ValueError, match="case roster"):
        profile_development([item])


def test_real_development_source_semantics_when_available() -> None:
    if not (REAL_ROOT / "development_manifest.json").is_file():
        pytest.skip("Room Climate A/B source is unavailable")
    items = load_development_measurements(REAL_ROOT)
    result = profile_development(items)

    assert len(items) == 104
    assert result["decision"] == "NATIVE_ASYNCHRONOUS_REPORTING_READY"
    assert result["locations"]["A"]["nodes"] == [1, 2, 3, 4]
    assert result["locations"]["B"]["nodes"] == [1, 2, 3]
    assert result["semantic_findings"]["simultaneous_all_node_selection_supported"] is False
    assert result["semantic_findings"]["held_location_C_opened"] is False


def test_readiness_cli_is_nonwriting() -> None:
    output = ROOT / "outputs/p1r_room_climate/room_climate_source_readiness_v1.json"
    existed = output.exists()
    result = subprocess.run(
        [sys.executable, "scripts/data/run_room_climate_readiness.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"scientific_run": false' in result.stdout
    assert '"held_location_C_opened": false' in result.stdout
    assert output.exists() is existed
