from __future__ import annotations

from pathlib import Path

import pytest

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    load_boundary,
    load_development_fields,
)


def test_installed_development_archives_match_adjusted_t640_readiness() -> None:
    if not (Path(DEFAULT_DATA_ROOT) / "_development_raw/hourly_88101_2021.zip").exists():
        pytest.skip("optional EPA AQS development archives are not installed")
    traces = load_development_fields(load_boundary())
    expected = {
        ("chicago", 2021): 39_324,
        ("chicago", 2022): 68_988,
        ("chicago", 2023): 69_243,
        ("philadelphia", 2021): 85_252,
        ("philadelphia", 2022): 89_579,
        ("philadelphia", 2023): 92_269,
        ("minneapolis", 2022): 23_315,
        ("minneapolis", 2023): 58_931,
    }
    assert set(traces) == set(expected)
    assert {key: row.audit["observed_cells"] for key, row in traces.items()} == expected
    assert all(row.audit["held_values_opened"] is False for row in traces.values())
    assert all(row.audit["original_236_excluded"] is True for row in traces.values())
    assert traces[("chicago", 2023)].audit["method_counts"]["636"] > 0
    assert traces[("chicago", 2023)].audit["method_counts"]["736"] > 0
    assert traces[("minneapolis", 2023)].audit["observed_fraction"] > 0.96
    assert traces[("minneapolis", 2022)].audit["observed_fraction"] < 0.40
