from __future__ import annotations

from pathlib import Path

import pytest

from autorole.data.epa_aqs_pm25_source import (
    DEFAULT_DATA_ROOT,
    load_boundary,
    validate_metadata_root,
)


def test_installed_official_metadata_reproduces_frozen_rosters() -> None:
    if not (Path(DEFAULT_DATA_ROOT) / "_metadata/aqs_monitors.zip").exists():
        pytest.skip("optional EPA AQS metadata files are not installed")
    result = validate_metadata_root(load_boundary())
    assert result["deployment_counts"] == {
        "chicago": 9,
        "philadelphia": 11,
        "minneapolis": 8,
        "detroit": 8,
    }
    assert result["monitor_count"] == 36
    assert result["hourly_outcomes_opened"] is False
