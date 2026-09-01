"""Leakage-safe adapter for the Freiburg street-level weather network."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file
from autorole.data.types import SensorGraphData, SplitInfo


DATA_NAME = "Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv"
DATA_SHA256 = "75041f47a24327a6742fbbfa4d117d8b17fad6447d63cb997f18c7380da60c78"
DATA_SIZE_BYTES = 38_521_975
METADATA_NAME = "Freiburg-Street-Level-Weather-Station-Network-MetaData-V1-0.csv"
METADATA_SHA256 = "57c29aab2ab66ef91cd426f631a58e2ec80d8a49150822d53835e2fb019883f2"
METADATA_SIZE_BYTES = 9_135
START = "2022-09-01T00:00:00Z"
CUTOFF = "2023-05-01T00:00:00Z"
CHANNEL_NAMES = ("Ta_deg_C", "RH_percent")
EXPECTED_STATIONS = 41
SENSING_NEIGHBORS = 4


def freiburg_weather_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "freiburg_weather")


def _metadata_rows(path: Path) -> list[dict[str, str]]:
    with verified_regular_file(
        path,
        expected_sha256=METADATA_SHA256,
        expected_size_bytes=METADATA_SIZE_BYTES,
        label="Freiburg station metadata",
    ) as (source, _):
        payload = source.read().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(payload))
    required = {"station_id", "station_lat", "station_lon", "station_elevation"}
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise ValueError("Freiburg metadata columns are unsupported")
    rows = list(reader)
    if len(rows) != 42 or len({row["station_id"] for row in rows}) != 42:
        raise ValueError("Freiburg metadata station roster is unsupported")
    return rows


def _local_coordinates(rows: list[dict[str, str]]) -> np.ndarray:
    lat = np.asarray([float(row["station_lat"]) for row in rows], dtype=np.float64)
    lon = np.asarray([float(row["station_lon"]) for row in rows], dtype=np.float64)
    elevation = np.asarray(
        [float(row["station_elevation"]) for row in rows], dtype=np.float64
    )
    if not np.all(np.isfinite(np.column_stack((lat, lon, elevation)))):
        raise ValueError("Freiburg coordinates must be finite")
    lat0, lon0 = float(np.mean(lat)), float(np.mean(lon))
    east = (lon - lon0) * (111_320.0 * np.cos(np.deg2rad(lat0)))
    north = (lat - lat0) * 110_540.0
    return np.column_stack((east, north, elevation)).astype(np.float32)


def _sensing_graph(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    horizontal = coords[:, :2].astype(np.float64)
    distance = np.linalg.norm(horizontal[:, None, :] - horizontal[None, :, :], axis=-1)
    edges: set[tuple[int, int]] = set()
    for node in range(len(coords)):
        neighbors = np.argsort(distance[node])[1 : SENSING_NEIGHBORS + 1]
        for neighbor in neighbors.tolist():
            edges.add((node, int(neighbor)))
            edges.add((int(neighbor), node))
    ordered = sorted(edges)
    edge_index = np.asarray(ordered, dtype=np.int64).T
    edge_weight = np.asarray(
        [1.0 / max(float(distance[src, dst]), 1e-6) for src, dst in ordered],
        dtype=np.float32,
    )
    return edge_index, edge_weight


def _hour_roster() -> tuple[np.ndarray, list[str], dict[str, int]]:
    start = np.datetime64("2022-09-01T00", "h")
    stop = np.datetime64("2023-05-01T00", "h")
    hours = np.arange(start, stop, np.timedelta64(1, "h"))
    names = [str(value.astype("datetime64[s]")) + "Z" for value in hours]
    timestamps = hours.astype("datetime64[s]").astype(np.int64).astype(np.float64)
    return timestamps, names, {name: index for index, name in enumerate(names)}


def load_freiburg_weather_dataset(
    data_root: str | Path | None = None,
) -> SensorGraphData:
    """Load only 2022-09 through 2023-04; later rows are byte-skipped, not decoded."""

    root = freiburg_weather_root(data_root)
    metadata = _metadata_rows(root / "_downloads" / METADATA_NAME)
    station_rows = [row for row in metadata if row["station_id"] != "FRTECH"]
    if len(station_rows) != EXPECTED_STATIONS:
        raise ValueError("Freiburg active station roster is unsupported")
    node_ids = [row["station_id"] for row in station_rows]
    node_lookup = {name: index for index, name in enumerate(node_ids)}
    channel_lookup = {name: index for index, name in enumerate(CHANNEL_NAMES)}
    timestamps, hour_names, hour_lookup = _hour_roster()
    shape = (len(timestamps), len(node_ids), len(CHANNEL_NAMES))
    values = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.float32)
    seen = np.zeros(shape, dtype=bool)
    observed_rows = 0
    imputed_rows = 0
    first_sealed_prefix: str | None = None

    path = root / "_downloads" / DATA_NAME
    with verified_regular_file(
        path,
        expected_sha256=DATA_SHA256,
        expected_size_bytes=DATA_SIZE_BYTES,
        label="Freiburg hourly data",
    ) as (source, _):
        header = next(csv.reader([source.readline().decode("utf-8-sig")]))
        if header != ["datetime_UTC", "station_id", "variable,value", "data_type"]:
            raise ValueError("Freiburg source header no longer has the documented split-field defect")
        for raw_line in source:
            raw_timestamp = raw_line[:20]
            if not (START.encode("ascii") <= raw_timestamp < CUTOFF.encode("ascii")):
                if raw_timestamp >= CUTOFF.encode("ascii") and first_sealed_prefix is None:
                    first_sealed_prefix = raw_timestamp.decode("ascii")
                continue
            row = next(csv.reader([raw_line.decode("utf-8")]))
            if len(row) != 5:
                raise ValueError("Freiburg data row does not match five physical columns")
            time_name, station, variable, raw_value, data_type = row
            if time_name not in hour_lookup or station not in node_lookup or variable not in channel_lookup:
                raise ValueError("Freiburg allowed-period identity is unsupported")
            index = (hour_lookup[time_name], node_lookup[station], channel_lookup[variable])
            if seen[index]:
                raise ValueError("Freiburg data contains a duplicate station/hour/channel cell")
            value = float(raw_value)
            if not np.isfinite(value) or data_type not in {"observed", "imputed"}:
                raise ValueError("Freiburg value or data_type is unsupported")
            values[index] = value
            mask[index] = float(data_type == "observed")
            seen[index] = True
            observed_rows += int(data_type == "observed")
            imputed_rows += int(data_type == "imputed")
    if not np.all(seen):
        raise ValueError(f"Freiburg allowed period is incomplete: {int(np.size(seen)-seen.sum())} cells")

    coords = _local_coordinates(station_rows)
    edge_index, edge_weight = _sensing_graph(coords)
    hour_values = np.asarray(hour_names)
    split = SplitInfo(
        train=np.flatnonzero(hour_values < "2023-01-01T00:00:00Z").astype(np.int64),
        val=np.flatnonzero(
            (hour_values >= "2023-01-01T00:00:00Z")
            & (hour_values < "2023-03-01T00:00:00Z")
        ).astype(np.int64),
        test=np.flatnonzero(hour_values >= "2023-03-01T00:00:00Z").astype(np.int64),
    )
    data = SensorGraphData(
        x=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=node_ids,
        channel_names=list(CHANNEL_NAMES),
        coords=coords,
        edge_index=edge_index,
        edge_weight=edge_weight,
        metadata={
            "dataset": "freiburg_weather",
            "evidence_scope": "official_hash_bound_2022_09_through_2023_04_only",
            "source": {
                "data_sha256": DATA_SHA256,
                "metadata_sha256": METADATA_SHA256,
                "rights": "CC BY 4.0",
            },
            "native_coordinate_columns": ["station_lat", "station_lon", "station_elevation"],
            "coordinate_transform": "local_east_north_meters_plus_native_elevation",
            "graph_provenance": "registered_coordinate_derived:symmetric_4nn",
            "topology_claim": "g_sense_only_not_measured_radio_or_interaction_graph",
            "missing_policy": "source_imputed_value_retained_but_masked_unavailable",
            "observed_cells": observed_rows,
            "imputed_cells": imputed_rows,
            "sealed_boundary": CUTOFF,
            "sealed_rows_decoded": False,
            "first_byte_skipped_sealed_timestamp": first_sealed_prefix,
            "expected_period_seconds": 3600.0,
            "split_strategy": "contiguous_month_blocks_train_2022_09_12_val_2023_01_02_test_2023_03_04",
        },
        split=split,
    )
    data.fit_normalization(method="q7_robust_symmetric")
    return data


__all__ = [
    "CHANNEL_NAMES",
    "CUTOFF",
    "DATA_SHA256",
    "METADATA_SHA256",
    "freiburg_weather_root",
    "load_freiburg_weather_dataset",
]
