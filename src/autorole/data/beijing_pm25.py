"""Range-bounded loader for the official UCI Beijing multi-site PM2.5 archive."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Mapping
import zipfile

import numpy as np


ARCHIVE_SHA256 = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
ARCHIVE_BYTES = 8_192_212
INNER_MEMBER = "PRSA2017_Data_20130301-20170228.zip"
INNER_SHA256 = "d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8"
OUTER_MEMBERS = {
    INNER_MEMBER: 7_959_991,
    "2A2478DC-8517-4490-9FA7-36F9A7A542BE.JPG": 158_758,
    "data.csv": 37_769,
    "test.csv": 35_186,
}
STATIONS = (
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
)
PREFIX = "PRSA_Data_20130301-20170228/"
INNER_SIZES = (
    2_835_916,
    2_722_295,
    2_675_856,
    2_636_684,
    2_695_860,
    2_654_625,
    2_641_027,
    2_839_705,
    2_620_654,
    2_655_061,
    2_659_544,
    2_871_076,
)
INNER_MEMBERS = {
    PREFIX: 0,
    **{
        f"{PREFIX}PRSA_Data_{station}_20130301-20170228.csv": size
        for station, size in zip(STATIONS, INNER_SIZES, strict=True)
    },
}
CSV_FIELDS = (
    "No", "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2",
    "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM", "station",
)
SOURCE_START = datetime(2013, 3, 1)
SOURCE_STOP = datetime(2017, 3, 1)


@dataclass(frozen=True)
class BeijingPM25Trace:
    timestamps: tuple[datetime, ...]
    station_ids: tuple[str, ...]
    values: np.ndarray
    observed: np.ndarray
    audit: Mapping[str, object]


def _audit_members(archive: zipfile.ZipFile, expected: Mapping[str, int]) -> None:
    members = archive.infolist()
    if len(members) != len(expected) or {row.filename for row in members} != set(expected):
        raise ValueError("Beijing archive member roster mismatch")
    for member in members:
        path = PurePosixPath(member.filename)
        mode = member.external_attr >> 16
        if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(mode):
            raise ValueError(f"unsafe Beijing archive member: {member.filename}")
        if member.file_size != expected[member.filename]:
            raise ValueError(f"Beijing archive member size mismatch: {member.filename}")


def _read_outer(path: Path) -> tuple[bytes, str]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != ARCHIVE_BYTES:
            raise ValueError("Beijing source is not the expected regular archive")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            raw = stream.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("Beijing outer archive SHA256 mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        _audit_members(outer, OUTER_MEMBERS)
        inner = outer.read(INNER_MEMBER)
    if hashlib.sha256(inner).hexdigest() != INNER_SHA256:
        raise ValueError("Beijing inner archive SHA256 mismatch")
    return inner, digest


def _timestamp(row: Mapping[str, str | None], line: int) -> datetime:
    try:
        return datetime(*(int(str(row[key])) for key in ("year", "month", "day", "hour")))
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid Beijing timestamp on line {line}") from error


def _load_station(
    archive: zipfile.ZipFile, station: str, start: datetime, stop: datetime
) -> tuple[tuple[datetime, ...], np.ndarray]:
    member = f"{PREFIX}PRSA_Data_{station}_20130301-20170228.csv"
    times: list[datetime] = []
    values: list[float] = []
    expected = SOURCE_START
    with archive.open(member) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Beijing CSV header mismatch: {station}")
        for line, row in enumerate(reader, start=2):
            if None in row or row.get("station") != station:
                raise ValueError(f"Beijing station/column mismatch on line {line}")
            stamp = _timestamp(row, line)
            if stamp != expected or int(str(row["No"])) != line - 1:
                raise ValueError(f"Beijing hourly sequence mismatch: {station}")
            expected += timedelta(hours=1)
            if stamp >= stop:
                break
            if stamp < start:
                continue
            cell = str(row["PM2.5"])
            value = np.nan if cell in ("", "NA") else float(cell)
            if cell not in ("", "NA") and (not np.isfinite(value) or value < 0):
                raise ValueError(f"invalid Beijing PM2.5 on line {line}")
            times.append(stamp)
            values.append(value)
    expected_rows = int((stop - start).total_seconds() // 3600)
    if len(times) != expected_rows:
        raise ValueError(f"Beijing range length mismatch: {station}")
    return tuple(times), np.asarray(values, dtype=np.float64)


def load_beijing_pm25(path: str | Path, *, start: datetime, stop: datetime) -> BeijingPM25Trace:
    """Decode only ``[start, stop)`` PM2.5 values; later source rows remain unopened."""

    if not SOURCE_START <= start < stop <= SOURCE_STOP:
        raise ValueError("Beijing requested range is outside the source interval")
    inner, archive_sha = _read_outer(Path(path))
    common: tuple[datetime, ...] | None = None
    columns: list[np.ndarray] = []
    with zipfile.ZipFile(io.BytesIO(inner)) as archive:
        _audit_members(archive, INNER_MEMBERS)
        for station in STATIONS:
            times, values = _load_station(archive, station, start, stop)
            if common is None:
                common = times
            elif times != common:
                raise ValueError("Beijing station timestamp grids differ")
            columns.append(values)
    matrix = np.stack(columns, axis=1)
    observed = np.isfinite(matrix)
    matrix.setflags(write=False)
    observed.setflags(write=False)
    audit = {
        "archive_sha256": archive_sha,
        "archive_bytes": ARCHIVE_BYTES,
        "inner_sha256": INNER_SHA256,
        "station_ids": list(STATIONS),
        "start": start.isoformat(),
        "stop_exclusive": stop.isoformat(),
        "hours": len(matrix),
        "observed_cells": int(observed.sum()),
        "missing_cells": int((~observed).sum()),
        "missing_by_station": {
            station: int((~observed[:, index]).sum())
            for index, station in enumerate(STATIONS)
        },
        "opened_station_members": len(STATIONS),
        "unopened_outer_members": sorted(set(OUTER_MEMBERS) - {INNER_MEMBER}),
        "rows_at_or_after_stop_decoded": False,
        "physical_station_coordinates_available": False,
    }
    return BeijingPM25Trace(common or (), STATIONS, matrix, observed, audit)


__all__ = [
    "ARCHIVE_BYTES",
    "ARCHIVE_SHA256",
    "BeijingPM25Trace",
    "SOURCE_START",
    "SOURCE_STOP",
    "STATIONS",
    "load_beijing_pm25",
]
