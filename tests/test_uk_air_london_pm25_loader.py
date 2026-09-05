from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from autorole.data.uk_air_london_pm25 import (
    CANONICAL_UNIT,
    PM25_FIELD,
    load_uk_air_london_pm25,
    parse_annual_bytes,
)
from autorole.data.uk_air_london_pm25_source import (
    DEFAULT_DATA_ROOT,
    DevelopmentFile,
    load_boundary,
)


def _annual_fixture(*, missing_every: int = 1000) -> tuple[bytes, DevelopmentFile]:
    stream = io.StringIO(newline="")
    stream.write("Data supplied by UK-AIR on 31/3/2022\r\n")
    stream.write("All Data GMT hour ending \r\n")
    stream.write("Status: R =Ratified P=Provisional,P*=As supplied\r\n")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(["", "", "London Bexley", "", "", "", "", ""])
    writer.writerow(["Date", "time", PM25_FIELD, "status", "unit", "Nitrogen dioxide", "status", "unit"])
    writer.writerow([" "])
    start = datetime(2021, 1, 1)
    for offset in range(8760):
        day = start + timedelta(days=offset // 24)
        hour = offset % 24 + 1
        if offset % missing_every == 0:
            value = status = unit = ""
        else:
            value, status, unit = f"{5 + offset / 1000:.3f}", "R", CANONICAL_UNIT
        writer.writerow([day.strftime("%d-%m-%Y"), f"{hour:02d}:00", value, status, unit, "2.0", "R", "ugm-3"])
    raw = stream.getvalue().encode()
    identity = DevelopmentFile(
        site="BEX",
        year=2021,
        size=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        supplied=date(2022, 3, 31),
    )
    return raw, identity


def test_parser_preserves_hour_ending_clock_missingness_and_ratified_values() -> None:
    raw, identity = _annual_fixture()
    timestamps, values, observed, audit = parse_annual_bytes(
        raw, identity=identity, station_name="London Bexley"
    )

    assert len(timestamps) == 8760
    assert timestamps[0] == datetime(2021, 1, 1, 1, tzinfo=timezone.utc)
    assert timestamps[-1] == datetime(2022, 1, 1, tzinfo=timezone.utc)
    assert int(observed.sum()) == 8751
    assert np.isnan(values[0])
    assert values[1] == 5.001
    assert audit["missing"] == 9
    assert audit["status"] == "ratified_only"
    assert not values.flags.writeable
    assert not observed.flags.writeable


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (b"01-01-2021,02:00", b"01-01-2021,03:00", "hourly sequence"),
        (b",R,ugm-3 (Ref.eq)", b",P,ugm-3 (Ref.eq)", "non-ratified"),
        (b"PM<sub>2.5</sub>", b"PM<sub>1.0</sub>", "pollutant triples"),
    ],
)
def test_parser_rejects_time_status_or_schema_drift(old: bytes, new: bytes, match: str) -> None:
    raw, identity = _annual_fixture()
    changed = raw.replace(old, new, 1)
    with pytest.raises(ValueError, match=match):
        parse_annual_bytes(changed, identity=identity, station_name="London Bexley")


def test_loader_verifies_local_development_and_keeps_held_unopened() -> None:
    if not (DEFAULT_DATA_ROOT / "_downloads/BEX_2021.csv").exists():
        pytest.skip("optional UK-AIR development files are not installed")
    trace = load_uk_air_london_pm25(load_boundary(), root=DEFAULT_DATA_ROOT)

    assert trace.values.shape == (26_280, 5)
    assert trace.station_ids == ("BEX", "HRL", "KC1", "TED2", "HP1")
    assert int(trace.observed.sum()) == 128_146
    assert trace.audit["complete_rows"] == 23_080
    assert trace.audit["at_least_three_rows"] == 26_279
    assert trace.audit["held_values_opened"] is False
    np.testing.assert_allclose(trace.coordinates_lat_lon[0], [51.466030, 0.184806])
    assert trace.year_slices[2021] == slice(0, 8760)
    assert trace.year_slices[2023] == slice(17_520, 26_280)
    assert not trace.values.flags.writeable
    assert not trace.coordinates_lat_lon.flags.writeable


def test_loader_rejects_held_file_before_reading_development(tmp_path: Path) -> None:
    held = tmp_path / "_downloads/BEX_2024.csv"
    held.parent.mkdir(parents=True)
    held.write_bytes(b"poison")
    with pytest.raises(ValueError, match="held year"):
        load_uk_air_london_pm25(load_boundary(), root=tmp_path)
