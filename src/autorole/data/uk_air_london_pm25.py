"""Strict loader for the development years of UK-AIR London PM2.5."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from autorole.data.uk_air_london_pm25_source import (
    DEFAULT_DATA_ROOT,
    DEVELOPMENT_YEARS,
    SITE_IDS,
    DevelopmentFile,
    assert_held_unopened,
    parse_development_files,
    parse_stations,
    read_verified_file,
)


PM25_FIELD = "PM<sub>2.5</sub> particulate matter (Hourly measured)"
STATUS_LEGEND = "Status: R =Ratified P=Provisional,P*=As supplied"
CANONICAL_UNIT = "ugm-3 (Ref.eq)"


@dataclass(frozen=True)
class UKAirPM25Trace:
    timestamps: tuple[datetime, ...]
    station_ids: tuple[str, ...]
    coordinates_lat_lon: np.ndarray
    values: np.ndarray
    observed: np.ndarray
    year_slices: Mapping[int, slice]
    audit: Mapping[str, object]


def _hours_in_year(year: int) -> int:
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    stop = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    return int((stop - start).total_seconds() // 3600)


def _expected_stamp(year: int, offset: int) -> tuple[str, str, datetime]:
    day = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=offset // 24)
    hour = offset % 24 + 1
    instant = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=offset + 1)
    return day.strftime("%d-%m-%Y"), f"{hour:02d}:00", instant


def _read_metadata_line(stream: io.StringIO, label: str) -> str:
    line = stream.readline()
    if line == "":
        raise ValueError(f"UK-AIR file ended before {label}")
    return line.rstrip("\r\n")


def parse_annual_bytes(
    raw: bytes,
    *,
    identity: DevelopmentFile,
    station_name: str,
) -> tuple[tuple[datetime, ...], np.ndarray, np.ndarray, dict[str, object]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"UK-AIR CSV is not UTF-8: {identity.filename}") from error
    stream = io.StringIO(text, newline="")
    supplied = identity.supplied
    expected_supply = f"Data supplied by UK-AIR on {supplied.day}/{supplied.month}/{supplied.year}"
    if _read_metadata_line(stream, "supply metadata") != expected_supply:
        raise ValueError(f"UK-AIR supply metadata changed: {identity.filename}")
    if not _read_metadata_line(stream, "clock metadata").startswith("All Data GMT hour ending"):
        raise ValueError(f"UK-AIR clock metadata changed: {identity.filename}")
    if _read_metadata_line(stream, "status metadata") != STATUS_LEGEND:
        raise ValueError(f"UK-AIR status legend changed: {identity.filename}")

    site_row = next(csv.reader([_read_metadata_line(stream, "site metadata")]))
    header = next(csv.reader([_read_metadata_line(stream, "header")]))
    if (
        len(header) < 5
        or header[:2] != ["Date", "time"]
        or (len(header) - 2) % 3
        or len(site_row) < 3
        or site_row[:3] != ["", "", station_name]
        or any(cell for cell in site_row[3:])
    ):
        raise ValueError(f"UK-AIR CSV structure changed: {identity.filename}")
    pollutant_fields = header[2::3]
    if (
        len(pollutant_fields) != len(set(pollutant_fields))
        or pollutant_fields.count(PM25_FIELD) != 1
        or any(header[index + 1 : index + 3] != ["status", "unit"] for index in range(2, len(header), 3))
    ):
        raise ValueError(f"UK-AIR pollutant triples changed: {identity.filename}")
    pm_index = header.index(PM25_FIELD)
    blank = next(csv.reader([_read_metadata_line(stream, "header separator")]))
    if any(cell.strip() for cell in blank):
        raise ValueError(f"UK-AIR header separator changed: {identity.filename}")

    expected_rows = _hours_in_year(identity.year)
    timestamps: list[datetime] = []
    values: list[float] = []
    observed: list[bool] = []
    for offset, row in enumerate(csv.reader(stream)):
        if not row or not any(cell.strip() for cell in row):
            raise ValueError(f"unexpected blank UK-AIR data row: {identity.filename}")
        if len(row) != len(header) or offset >= expected_rows:
            raise ValueError(f"UK-AIR row width/count changed: {identity.filename}")
        expected_date, expected_time, instant = _expected_stamp(identity.year, offset)
        if row[0] != expected_date or row[1] != expected_time:
            raise ValueError(f"UK-AIR hourly sequence changed at row {offset + 1}: {identity.filename}")
        cell, status, unit = (row[pm_index + index].strip() for index in range(3))
        if cell == "":
            if status or unit:
                raise ValueError(f"UK-AIR missing-value metadata changed: {identity.filename}")
            value = np.nan
            is_observed = False
        else:
            try:
                value = float(cell)
            except ValueError as error:
                raise ValueError(f"invalid UK-AIR PM2.5 value: {identity.filename}") from error
            if not np.isfinite(value) or not 0 <= value <= 1000:
                raise ValueError(f"out-of-range UK-AIR PM2.5 value: {identity.filename}")
            if status != "R" or unit != CANONICAL_UNIT:
                raise ValueError(f"non-ratified or method-mismatched PM2.5: {identity.filename}")
            is_observed = True
        timestamps.append(instant)
        values.append(value)
        observed.append(is_observed)
    if len(timestamps) != expected_rows:
        raise ValueError(f"UK-AIR annual row count changed: {identity.filename}")
    value_array = np.asarray(values, dtype=np.float64)
    observed_array = np.asarray(observed, dtype=np.bool_)
    value_array.setflags(write=False)
    observed_array.setflags(write=False)
    return tuple(timestamps), value_array, observed_array, {
        "site": identity.site,
        "year": identity.year,
        "rows": expected_rows,
        "observed": int(observed_array.sum()),
        "missing": int((~observed_array).sum()),
        "supplied": identity.supplied.isoformat(),
        "sha256": identity.sha256,
        "bytes": identity.size,
        "unit": CANONICAL_UNIT,
        "status": "ratified_only",
    }


def load_uk_air_london_pm25(
    boundary: Mapping[str, object],
    *,
    root: str | Path = DEFAULT_DATA_ROOT,
    years: Sequence[int] = DEVELOPMENT_YEARS,
) -> UKAirPM25Trace:
    selected_years = tuple(int(year) for year in years)
    if not selected_years or tuple(year for year in DEVELOPMENT_YEARS if year in selected_years) != selected_years:
        raise ValueError("UK-AIR years must be an ordered nonempty development subset")
    stations = parse_stations(boundary)
    identities = {(row.year, row.site): row for row in parse_development_files(boundary)}
    assert_held_unopened(boundary, root)
    timestamps: list[datetime] = []
    year_slices: dict[int, slice] = {}
    matrices: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    file_audits: list[dict[str, object]] = []
    cursor = 0
    for year in selected_years:
        common: tuple[datetime, ...] | None = None
        columns: list[np.ndarray] = []
        observed_columns: list[np.ndarray] = []
        for station in stations:
            identity = identities[(year, station.id)]
            raw = read_verified_file(identity, root)
            times, values, observed, audit = parse_annual_bytes(
                raw, identity=identity, station_name=station.name
            )
            if common is None:
                common = times
            elif times != common:
                raise ValueError(f"UK-AIR station clocks differ in {year}")
            columns.append(values)
            observed_columns.append(observed)
            file_audits.append(audit)
        matrix = np.stack(columns, axis=1)
        mask = np.stack(observed_columns, axis=1)
        matrices.append(matrix)
        masks.append(mask)
        timestamps.extend(common or ())
        year_slices[year] = slice(cursor, cursor + len(matrix))
        cursor += len(matrix)
    assert_held_unopened(boundary, root)
    values = np.concatenate(matrices, axis=0)
    observed = np.concatenate(masks, axis=0)
    coordinates = np.asarray(
        [(station.latitude, station.longitude) for station in stations], dtype=np.float64
    )
    values.setflags(write=False)
    observed.setflags(write=False)
    coordinates.setflags(write=False)
    return UKAirPM25Trace(
        timestamps=tuple(timestamps),
        station_ids=SITE_IDS,
        coordinates_lat_lon=coordinates,
        values=values,
        observed=observed,
        year_slices=year_slices,
        audit={
            "source": "UK-AIR Automatic London Network",
            "years": list(selected_years),
            "stations": list(SITE_IDS),
            "files": file_audits,
            "rows": len(values),
            "observed_cells": int(observed.sum()),
            "missing_cells": int((~observed).sum()),
            "complete_rows": int(np.all(observed, axis=1).sum()),
            "at_least_three_rows": int((observed.sum(axis=1) >= 3).sum()),
            "held_year": 2024,
            "held_values_opened": False,
            "radio_topology_available": False,
        },
    )


__all__ = [
    "CANONICAL_UNIT",
    "PM25_FIELD",
    "UKAirPM25Trace",
    "load_uk_air_london_pm25",
    "parse_annual_bytes",
]
