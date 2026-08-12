from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from autorole.data.n1_real_timebase_v3 import (
    _intel_grid_summary,
    audit_real_timebase_v3,
    parse_indoor_utc_us,
    parse_intel_utc_us,
)
from autorole.data.paths import resolve_data_root


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_timestamp_parsers_freeze_utc_and_optional_intel_fraction() -> None:
    assert parse_indoor_utc_us("2022-07-04 14:10:50+00:00") == 1_656_943_850_000_000
    assert parse_intel_utc_us("2004-03-09", "07:46:05") == 1_078_818_365_000_000
    assert parse_intel_utc_us("2004-03-09", "07:46:05.25") == 1_078_818_365_250_000
    for value in ("2022-07-04 14:10:50", "2022-07-04 14:10:50+01:00", "not-time"):
        with pytest.raises(ValueError):
            parse_indoor_utc_us(value)
    for date, time in (("2004-03-09", "bad"), ("2004/03/09", "07:46:05")):
        with pytest.raises(ValueError):
            parse_intel_utc_us(date, time)


def test_grid_summary_uses_contiguous_bins_and_complete_blocks() -> None:
    occupied = [*range(0, 512), *range(514, 1026), 2000]
    counts = {index: 2 for index in occupied}
    summary = _intel_grid_summary(occupied, counts)
    assert summary == {
        "occupied_bin_count": 1025,
        "contiguous_segment_count": 3,
        "segment_bin_counts": [512, 512, 1],
        "complete_block_count": 2,
        "retained_bin_count": 1024,
        "retained_cell_count": 2048,
        "dropped_tail_bin_count": 1,
        "window_count": 58,
    }


def test_read_only_cli_rejects_execute_before_audit(monkeypatch, capsys) -> None:
    path = PROJECT_ROOT / "scripts/audit_n1_real_timebase_v3.py"
    spec = importlib.util.spec_from_file_location("audit_n1_real_timebase_v3", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    called = False

    def explode(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("audit must not run")

    monkeypatch.setattr(module, "audit_real_timebase_v3", explode)
    with pytest.raises(PermissionError):
        module.main(["--dataset", "intel_lab", "--execute"])
    assert called is False
    assert capsys.readouterr().out == ""


def test_real_sources_match_the_frozen_metadata_counts_when_available() -> None:
    root = resolve_data_root()
    indoor = root / (
        "indoor_fire/Indoor Fire Dataset with Distributed Multi-Sensor/"
        "indoor_fire_detection_multisensornodes_dataset.csv"
    )
    intel = root / "intel_lab_data/data.txt"
    if not indoor.is_file() or not intel.is_file():
        pytest.skip("canonical N1 raw sources are not installed")
    indoor_report = audit_real_timebase_v3("indoor_fire")
    intel_report = audit_real_timebase_v3("intel_lab")
    assert indoor_report["source_audit"]["window_count"] == 4098
    assert indoor_report["evidence_class"] == "canonical_descriptor_bound_real_source_metadata_audit"
    assert indoor_report["real_source_bound"] is True
    assert indoor_report["preparation_plan_emitted"] is False
    assert indoor_report["materialization_authorized"] is False
    assert indoor_report["training_authorized"] is False
    assert indoor_report["payload_values_parsed"] is False
    assert intel_report["source_audit"]["complete_block_count"] == 177
    assert intel_report["source_audit"]["split_complete_block_counts"] == {
        "train": 125, "val": 26, "test": 26,
    }
    assert intel_report["temporary_grid_spools_deleted_before_return"] is True
    assert intel_report["persistent_writes_performed"] is False
