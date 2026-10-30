"""Byte-fenced Freiburg Ta reader for the frozen forecast task.

This module intentionally does not use the historical Freiburg adapter: forecast
inputs are limited to reported temperature and to September--December 2022.
"""

from __future__ import annotations

import csv
import io
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence

import numpy as np


_SOURCE_START = "2022-09-01T00:00:00Z"
_SOURCE_STOP = "2023-01-01T00:00:00Z"
_HEADER = ["datetime_UTC", "station_id", "variable,value", "data_type"]
_METADATA_FIELDS = {"station_id", "station_lat", "station_lon", "station_elevation"}
_EXCLUDED_STATION = "FRTECH"


@contextmanager
def _binary_source(path_or_stream: str | Path | BinaryIO) -> Iterator[BinaryIO]:
    """Yield a binary source without taking ownership of a supplied stream."""

    if hasattr(path_or_stream, "read"):
        yield path_or_stream  # type: ignore[misc]
        return
    with Path(path_or_stream).open("rb") as source:
        yield source


def _hour(value: str, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"Freiburg {label} must be an ISO UTC hour")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"Freiburg {label} must be an exact ISO UTC hour") from exc
    if (
        len(value) != 20
        or parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != value
        or parsed.minute != 0
        or parsed.second != 0
    ):
        raise ValueError(f"Freiburg {label} must be an exact ISO UTC hour")
    return parsed.replace(tzinfo=timezone.utc)


def _hour_names(start: str, stop: str) -> list[str]:
    start_time = _hour(start, "start")
    stop_time = _hour(stop, "stop")
    source_start = _hour(_SOURCE_START, "source start")
    source_stop = _hour(_SOURCE_STOP, "source stop")
    if not (source_start <= start_time < stop_time <= source_stop):
        raise ValueError("Freiburg period must be inside the allowed September--December interval")
    names: list[str] = []
    current = start_time
    while current < stop_time:
        names.append(current.strftime("%Y-%m-%dT%H:%M:%SZ"))
        current += timedelta(hours=1)
    return names


def read_metadata(path: str | Path | BinaryIO) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read the active metadata roster, local horizontal coordinates, and route.

    The route is each node's nearest different node, breaking equal distances by
    station ID rather than metadata position.
    """

    with _binary_source(path) as source:
        payload = source.read().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(payload))
    if reader.fieldnames is None or not _METADATA_FIELDS <= set(reader.fieldnames):
        raise ValueError("Freiburg metadata columns are unsupported")
    rows = list(reader)
    if len(rows) != 42 or len({row["station_id"] for row in rows}) != 42:
        raise ValueError("Freiburg metadata station roster is unsupported")
    active = [row for row in rows if row["station_id"] != _EXCLUDED_STATION]
    if len(active) != 41:
        raise ValueError("Freiburg active station roster is unsupported")

    node_ids = [row["station_id"] for row in active]
    try:
        lat = np.asarray([float(row["station_lat"]) for row in active], dtype=np.float64)
        lon = np.asarray([float(row["station_lon"]) for row in active], dtype=np.float64)
        elevation = np.asarray(
            [float(row["station_elevation"]) for row in active], dtype=np.float64
        )
    except ValueError as exc:
        raise ValueError("Freiburg metadata coordinates are unsupported") from exc
    if not np.all(np.isfinite(np.column_stack((lat, lon, elevation)))):
        raise ValueError("Freiburg metadata coordinates must be finite")

    lat0 = float(np.mean(lat))
    coordinates = np.column_stack(
        ((lon - float(np.mean(lon))) * (111_320.0 * np.cos(np.deg2rad(lat0))),
         (lat - lat0) * 110_540.0)
    ).astype(np.float64)
    route = np.empty(len(node_ids), dtype=np.int64)
    for index, coordinate in enumerate(coordinates):
        distances = np.sum((coordinates - coordinate) ** 2, axis=1)
        candidates = [
            candidate for candidate in range(len(node_ids)) if candidate != index
        ]
        route[index] = min(candidates, key=lambda candidate: (distances[candidate], node_ids[candidate]))
    return node_ids, coordinates, route


def read_period(
    path: str | Path | BinaryIO,
    node_ids: Sequence[str],
    start: str,
    stop: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Read reported Ta in ``[start, stop)`` without decoding closed rows.

    Imputed Ta is deliberately represented as unavailable (``NaN``, ``False``)
    and its text is never parsed as a number.
    """

    hour_names = _hour_names(start, stop)
    nodes = list(node_ids)
    if not nodes or len(nodes) != len(set(nodes)) or _EXCLUDED_STATION in nodes:
        raise ValueError("Freiburg requested node roster is unsupported")
    lookup = {node_id: index for index, node_id in enumerate(nodes)}
    hour_lookup = {name: index for index, name in enumerate(hour_names)}
    values = np.full((len(hour_names), len(nodes)), np.nan, dtype=np.float64)
    observed = np.zeros(values.shape, dtype=bool)
    seen = np.zeros(values.shape, dtype=bool)
    observed_cells = 0
    imputed_cells = 0
    start_bytes = start.encode("ascii")
    stop_bytes = stop.encode("ascii")

    with _binary_source(path) as source:
        try:
            header = next(csv.reader([source.readline().decode("utf-8-sig").rstrip("\r\n")]))
        except UnicodeDecodeError as exc:
            raise ValueError("Freiburg source header is not UTF-8") from exc
        if header != _HEADER:
            raise ValueError("Freiburg source header no longer has the documented split-field defect")
        for raw_line in source:
            raw_timestamp = raw_line[:20]
            if not (start_bytes <= raw_timestamp < stop_bytes):
                continue
            try:
                row = next(csv.reader([raw_line.decode("utf-8").rstrip("\r\n")]))
            except UnicodeDecodeError as exc:
                raise ValueError("Freiburg selected data row is not UTF-8") from exc
            if len(row) != 5:
                raise ValueError("Freiburg data row does not match five physical columns")
            timestamp, station_id, variable, raw_value, data_type = row
            if timestamp not in hour_lookup:
                raise ValueError("Freiburg data timestamp is not an exact requested hour")
            if station_id == _EXCLUDED_STATION:
                continue
            if station_id not in lookup:
                raise ValueError("Freiburg data station roster is unsupported")
            if variable != "Ta_deg_C":
                continue
            cell = (hour_lookup[timestamp], lookup[station_id])
            if seen[cell]:
                raise ValueError("Freiburg data contains a duplicate Ta station/hour cell")
            if data_type not in {"observed", "imputed"}:
                raise ValueError("Freiburg Ta data_type is unsupported")
            seen[cell] = True
            if data_type == "imputed":
                imputed_cells += 1
                continue
            try:
                value = float(raw_value)
            except ValueError as exc:
                raise ValueError("Freiburg observed Ta is not numeric") from exc
            if not np.isfinite(value):
                raise ValueError("Freiburg observed Ta must be finite")
            values[cell] = value
            observed[cell] = True
            observed_cells += 1
    missing = int(seen.size - seen.sum())
    if missing:
        raise ValueError(f"Freiburg requested Ta period is incomplete: {missing} cells")
    return values, observed, {
        "hours": len(hour_names),
        "nodes": len(nodes),
        "ta_cells": int(seen.size),
        "observed_cells": observed_cells,
        "imputed_cells": imputed_cells,
    }


__all__ = ["read_metadata", "read_period"]
