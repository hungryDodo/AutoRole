from __future__ import annotations

import numpy as np
import pytest

from autorole.data.batadal import (
    EXPECTED_ATTACK_DURATIONS_HOURS,
    PRESSURE_COLUMNS,
    official_attack_intervals,
    parse_batadal_table,
)


def _table(*, spaced_header: bool = False, second_hour: int = 1) -> str:
    header = ["DATETIME", *PRESSURE_COLUMNS, "ATT_FLAG"]
    if spaced_header:
        header = [header[0], *(f" {value}" for value in header[1:])]
    rows = [
        ["04/07/16 00", *(str(10.0 + i) for i in range(12)), "-999"],
        [
            f"04/07/16 {second_hour:02d}",
            *(str(11.0 + i) for i in range(12)),
            "1",
        ],
    ]
    return "\n".join([",".join(header), *(" , ".join(row) for row in rows)])


def test_parser_normalizes_dataset04_header_whitespace_without_relabeling_flags() -> None:
    table = parse_batadal_table(_table(spaced_header=True))

    assert table.pressure_columns == PRESSURE_COLUMNS
    assert table.pressure_m.shape == (2, 12)
    assert table.pressure_m.dtype == np.float32
    assert table.attack_flag.tolist() == [-999, 1]
    assert np.diff(table.timestamps)[0] == np.timedelta64(1, "h")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_table().replace("P_J280", "P_MISSING", 1), "pressure roster"),
        (_table(second_hour=2), "strictly regular hourly"),
        (_table().replace("10.0", "nan", 1), "invalid pressure"),
        (_table().rsplit("1", 1)[0] + "2", "invalid pressure or flag"),
    ],
)
def test_parser_rejects_semantic_or_value_drift(payload: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_batadal_table(payload)


def test_parser_rejects_duplicate_columns_after_whitespace_normalization() -> None:
    payload = _table().replace("P_J269", " P_J280", 1)

    with pytest.raises(ValueError, match="header is unsupported"):
        parse_batadal_table(payload)


def test_official_intervals_bind_exact_inclusive_hours_and_build_truth_mask() -> None:
    timestamps = np.arange(
        np.datetime64("2016-07-04T00:00:00", "s"),
        np.datetime64("2016-12-25T01:00:00", "s"),
        np.timedelta64(1, "h"),
    )

    intervals, mask = official_attack_intervals(timestamps)

    assert tuple(value.duration_hours for value in intervals) == (
        EXPECTED_ATTACK_DURATIONS_HOURS
    )
    assert int(np.sum(mask)) == sum(EXPECTED_ATTACK_DURATIONS_HOURS) == 492
    assert intervals[0].start_time == np.datetime64("2016-09-13T23:00:00", "s")
    assert intervals[-1].end_time_inclusive == np.datetime64(
        "2016-12-19T04:00:00", "s"
    )


def test_official_intervals_reject_a_roster_missing_a_frozen_endpoint() -> None:
    timestamps = np.arange(
        np.datetime64("2016-09-14T00:00:00", "s"),
        np.datetime64("2016-12-25T01:00:00", "s"),
        np.timedelta64(1, "h"),
    )

    with pytest.raises(ValueError, match="outside the roster"):
        official_attack_intervals(timestamps)
