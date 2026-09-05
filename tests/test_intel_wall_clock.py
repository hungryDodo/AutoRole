from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autorole.data.intel import parse_readings, parse_readings_before
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


def _readings() -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            ("2004-02-28 00:00:05", 7, 1, 20.0, 40.0, 100.0, 2.8),
            ("2004-02-28 00:00:35", 8, 1, 22.0, 42.0, 120.0, 2.8),
            ("2004-02-28 00:00:10", 999, 2, 24.0, 44.0, 140.0, 2.7),
            ("2004-02-28 00:02:01", 7, 2, 500.0, 200.0, 160.0, 1.0),
        ],
        columns=[
            "timestamp",
            "epoch",
            "moteid",
            "temperature",
            "humidity",
            "light",
            "voltage",
        ],
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def test_wall_clock_not_epoch_defines_contemporaneous_rows() -> None:
    values, mask, timestamps, nodes, channels, metadata = build_wall_clock_node_tensor(
        _readings(), channels=("temperature", "humidity", "light", "voltage")
    )

    assert nodes == ["1", "2"]
    assert channels == ["temperature", "humidity", "light", "voltage"]
    np.testing.assert_array_equal(
        timestamps,
        np.asarray(
            [
                "2004-02-28T00:00:00",
                "2004-02-28T00:01:00",
                "2004-02-28T00:02:00",
            ],
            dtype="datetime64[ns]",
        ),
    )
    assert values[0, 0, 0] == pytest.approx(21.0)
    assert values[0, 1, 0] == pytest.approx(24.0)
    assert mask[1].sum() == 0
    assert metadata["epoch_used_for_alignment"] is False
    assert metadata["rows_collapsed_within_node_bins"] == 1
    assert metadata["all_missing_time_bins"] == 1


def test_physical_plausibility_is_masked_not_clipped() -> None:
    values, mask, _, _, channels, metadata = build_wall_clock_node_tensor(
        _readings(), channels=("temperature", "humidity", "light", "voltage")
    )
    offset = {name: index for index, name in enumerate(channels)}

    assert mask[2, 1, offset["temperature"]] == 0
    assert mask[2, 1, offset["humidity"]] == 0
    assert mask[2, 1, offset["voltage"]] == 0
    assert values[2, 1, offset["temperature"]] == 0
    assert metadata["invalid_value_counts"] == {
        "temperature": 1,
        "humidity": 1,
        "light": 0,
        "voltage": 1,
    }


def test_wall_clock_contract_rejects_ambiguous_inputs() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        build_wall_clock_node_tensor(_readings(), bin_minutes=0)
    with pytest.raises(ValueError, match="must match"):
        build_wall_clock_node_tensor(
            _readings(), channels=("temperature",), plausibility_bounds={}
        )


def test_bounded_parser_skips_out_of_order_later_payloads(tmp_path) -> None:
    source = tmp_path / "data.txt"
    source.write_text(
        "2004-03-31 00:00:00.0 9 1 999 999 999 9\n"
        "2004-02-xx 00:00:00.0 8 1 888 888 888 8\n"
        "2004-03-01 00:00:00.0 1 1 20 40 10 2.8\n"
        "2004-03-02 00:00:00.0 2 2 21 41 11\n"
        "2004-03-03 00:00:00.0 3 1 22 42 12 2.7\n",
        encoding="utf-8",
    )

    bounded = parse_readings_before(source, "2004-03-03T00:00:00")
    expected = parse_readings(source)
    expected = expected[
        expected["timestamp"].notna()
        & (expected["timestamp"] < pd.Timestamp("2004-03-03"))
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(bounded.reset_index(drop=True), expected)
    assert list(bounded["temperature"]) == [20.0, 21.0]
