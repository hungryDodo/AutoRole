from __future__ import annotations

from pathlib import Path
import io

import numpy as np
import pytest

from autorole.data.freiburg_forecast import read_metadata, read_period


@pytest.mark.parametrize(('start','stop'),[
    ('2023-01-01T00:00:00Z','2023-01-02T00:00:00Z'),
    ('2022-08-31T00:00:00Z','2022-09-01T00:00:00Z'),
    ('2022-09-01T00:01:00Z','2022-09-01T01:00:00Z'),
])
def test_reference_has_its_own_immutable_fence_before_reading(start,stop):
    from scripts.experiments.freiburg_forecast_reference import read_period as reference_read
    with pytest.raises(ValueError,match='September|exact UTC hour'):
        reference_read(io.BytesIO(b''),['A'],start,stop)


HEADER = b'datetime_UTC,station_id,"variable,value",data_type\n'
START = "2022-09-01T00:00:00Z"
STOP = "2022-09-01T02:00:00Z"


def _metadata(path: Path, *, tie: bool = False) -> list[str]:
    ids = ["A", "B", "C"] + [f"S{index:02d}" for index in range(38)] + ["FRTECH"]
    rows = ["station_id,station_lat,station_lon,station_elevation"]
    for index, station_id in enumerate(ids):
        lat, lon = (0.0, float(index))
        if tie and station_id == "A":
            lat, lon = 0.0, 0.0
        elif tie and station_id == "B":
            lat, lon = -1.0, 0.0
        elif tie and station_id == "C":
            lat, lon = 1.0, 0.0
        rows.append(f"{station_id},{lat},{lon},10")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return ids[:-1]


def _data(path: Path, rows: list[bytes], *, closed: bytes = b"") -> None:
    path.write_bytes(HEADER + b"".join(rows) + closed)


def _row(timestamp: str, station: str, value: str, kind: str = "observed", variable: str = "Ta_deg_C") -> bytes:
    return f"{timestamp},{station},{variable},{value},{kind}\n".encode("ascii")


def test_metadata_has_exact_active_roster_order_and_tie_break_route(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.csv"
    expected = _metadata(metadata, tie=True)
    node_ids, coordinates, route = read_metadata(metadata)

    assert node_ids == expected
    assert coordinates.dtype == np.float64 and coordinates.shape == (41, 2)
    assert route.dtype == np.int64
    assert node_ids[route[0]] == "B"  # B and C are equally near A; station ID wins.


def test_period_byte_fences_closed_poison_and_never_parses_rh_or_imputed(tmp_path: Path) -> None:
    data = tmp_path / "data.csv"
    _data(
        data,
        [
            _row(START, "A", "1.25"),
            _row(START, "A", "not-a-number", "observed", "RH_percent"),
            _row(START, "B", "not-a-number", "imputed"),
            _row(START, "FRTECH", "poison", "not-a-kind"),
            _row("2022-09-01T01:00:00Z", "A", "2.5"),
            _row("2022-09-01T01:00:00Z", "B", "3.5"),
        ],
        closed=b"2023-01-01T00:00:00Z,\xff,Ta_deg_C,poison,observed\n",
    )

    values, observed, stats = read_period(data, ["A", "B"], START, STOP)

    assert values.dtype == np.float64 and observed.dtype == bool
    assert values[0, 0] == 1.25 and observed[0, 0]
    assert np.isnan(values[0, 1]) and not observed[0, 1]
    assert stats == {"hours": 2, "nodes": 2, "ta_cells": 4, "observed_cells": 3, "imputed_cells": 1}


@pytest.mark.parametrize(
    ("rows", "start", "stop", "message"),
    [
        ([_row(START, "A", "1"), _row(START, "A", "2")], START, "2022-09-01T01:00:00Z", "duplicate"),
        ([_row("2022-09-01T00:30:00Z", "A", "1")], START, "2022-09-01T01:00:00Z", "exact requested hour"),
        ([_row(START, "A", "1")], "2022-08-31T23:00:00Z", START, "allowed"),
        ([_row(START, "A", "1")], START, "2022-09-01T00:01:00Z", "exact ISO UTC hour"),
    ],
)
def test_period_rejects_duplicates_bounds_and_unaligned_or_missing_hours(
    tmp_path: Path, rows: list[bytes], start: str, stop: str, message: str
) -> None:
    data = tmp_path / "data.csv"
    _data(data, rows)
    with pytest.raises(ValueError, match=message):
        read_period(data, ["A"], start, stop)
