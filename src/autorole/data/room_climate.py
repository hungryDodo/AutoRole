"""Strict source-native Room Climate adapter and readiness diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from autorole.data.room_climate_source import (
    DEFAULT_DATA_ROOT,
    git_blob_sha1,
    load_boundary,
)


COLUMNS = (
    "event_id",
    "absolute_time_ms",
    "relative_time_s",
    "node_id",
    "temperature_c",
    "humidity_percent",
    "light_1",
    "light_2",
    "occupancy_count",
    "activity",
    "door_open",
    "window_open",
)
LOCATION_NODES = {"A": (1, 2, 3, 4), "B": (1, 2, 3)}
_MEASUREMENT = re.compile(r"room_climate-location_([AB])-measurement(\d{2})\.csv\Z")


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(value)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class RoomClimateMeasurement:
    location: str
    measurement_id: int
    source_path: str
    source_sha256: str
    source_git_blob_sha1: str
    source_row_count: int
    exact_duplicate_rows_collapsed: int
    event_id: np.ndarray
    absolute_time_ms: np.ndarray
    relative_time_s: np.ndarray
    node_id: np.ndarray
    climate: np.ndarray
    occupancy_count: np.ndarray
    activity: np.ndarray
    door_open: np.ndarray
    window_open: np.ndarray

    def __post_init__(self) -> None:
        rows = len(self.event_id)
        arrays = (
            self.absolute_time_ms,
            self.relative_time_s,
            self.node_id,
            self.occupancy_count,
            self.activity,
            self.door_open,
            self.window_open,
        )
        if rows < 2 or any(value.shape != (rows,) for value in arrays):
            raise ValueError("Room Climate row vectors are inconsistent")
        if self.climate.shape != (rows, 2) or not np.isfinite(self.climate).all():
            raise ValueError("Room Climate values are invalid")
        if self.location not in LOCATION_NODES or self.measurement_id < 1:
            raise ValueError("Room Climate measurement identity is invalid")
        if tuple(sorted(map(int, np.unique(self.node_id)))) != LOCATION_NODES[self.location]:
            raise ValueError("Room Climate node roster changed")
        if self.source_row_count != rows + self.exact_duplicate_rows_collapsed:
            raise ValueError("Room Climate duplicate accounting is inconsistent")
        if self.event_id[0] != 1 or np.any(np.diff(self.event_id) <= 0):
            raise ValueError("Room Climate event IDs are not strictly ordered")
        if np.any(np.diff(self.absolute_time_ms) < 0) or np.any(np.diff(self.relative_time_s) < 0):
            raise ValueError("Room Climate timestamps are not monotonic")
        domains = (
            (self.occupancy_count, {0, 1, 2}),
            (self.activity, {0, 1, 2, 3, 4}),
            (self.door_open, {0, 1}),
            (self.window_open, {0, 1}),
        )
        if any(not set(map(int, np.unique(values))) <= allowed for values, allowed in domains):
            raise ValueError("Room Climate label domain changed")

    @property
    def occupancy(self) -> np.ndarray:
        result = self.occupancy_count > 0
        result.setflags(write=False)
        return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_development_manifest(root: str | Path = DEFAULT_DATA_ROOT) -> dict:
    source_root = Path(root)
    path = source_root / "development_manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema": "autorole.room_climate_development_acquisition",
        "schema_version": 1,
        "subset": "locations_A_B_only",
        "held_location_C_opened": False,
        "file_count": 107,
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate development manifest changed")
    boundary = load_boundary()
    if value.get("source_commit") != boundary["source"]["commit"] or value.get(
        "source_tree"
    ) != boundary["source"]["tree"]:
        raise ValueError("Room Climate manifest is not bound to the task source")
    if (source_root / "datasets-location_C").exists() or (
        source_root / "floor-plan-location_C.pdf"
    ).exists():
        raise ValueError("Room Climate held location C is already materialized")
    rows = value.get("files")
    if not isinstance(rows, list) or len(rows) != 107:
        raise ValueError("Room Climate manifest file roster changed")
    for row in rows:
        relative = str(row["path"])
        path = source_root / relative
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        if (
            len(raw) != int(row["bytes"])
            or hashlib.sha256(raw).hexdigest() != row["sha256"]
            or git_blob_sha1(raw) != row["git_blob_sha1"]
        ):
            raise ValueError(f"Room Climate source identity changed: {relative}")
    return value


def parse_measurement(path: Path, *, source_row: Mapping[str, object]) -> RoomClimateMeasurement:
    match = _MEASUREMENT.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected Room Climate filename: {path.name}")
    location, measurement = match.groups()
    frame = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True)
    if frame.shape[1] != len(COLUMNS) or frame.empty or frame.isna().any().any():
        raise ValueError(f"Room Climate table is incomplete: {path.name}")
    source_row_count = len(frame)
    same_sample = frame.duplicated(["absolute_time_ms", "node_id"], keep=False)
    for _, group in frame[same_sample].groupby(["absolute_time_ms", "node_id"], sort=False):
        if len(group.drop_duplicates(list(COLUMNS[1:]))) != 1:
            raise ValueError("Room Climate has a conflicting same-node timestamp")
    duplicate_mask = frame.duplicated(list(COLUMNS[1:]), keep="first")
    duplicates = int(duplicate_mask.sum())
    frame = frame.loc[~duplicate_mask].reset_index(drop=True)
    integer_columns = (
        "event_id",
        "absolute_time_ms",
        "relative_time_s",
        "node_id",
        "occupancy_count",
        "activity",
        "door_open",
        "window_open",
    )
    integer_values: dict[str, np.ndarray] = {}
    for column in integer_columns:
        numeric = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all() or not np.array_equal(numeric, np.rint(numeric)):
            raise ValueError(f"Room Climate integer column changed: {column}")
        integer_values[column] = _readonly(numeric.astype(np.int64))
    climate = frame[["temperature_c", "humidity_percent"]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    expected_sha = str(source_row["sha256"])
    expected_blob = str(source_row["git_blob_sha1"])
    if _sha256(path) != expected_sha or git_blob_sha1(path.read_bytes()) != expected_blob:
        raise ValueError(f"Room Climate measurement identity changed: {path.name}")
    return RoomClimateMeasurement(
        location,
        int(measurement),
        str(source_row["path"]),
        expected_sha,
        expected_blob,
        source_row_count,
        duplicates,
        integer_values["event_id"],
        integer_values["absolute_time_ms"],
        integer_values["relative_time_s"],
        integer_values["node_id"],
        _readonly(climate),
        integer_values["occupancy_count"],
        integer_values["activity"],
        integer_values["door_open"],
        integer_values["window_open"],
    )


def load_development_measurements(
    root: str | Path = DEFAULT_DATA_ROOT,
) -> tuple[RoomClimateMeasurement, ...]:
    source_root = Path(root)
    manifest = load_development_manifest(source_root)
    by_path = {str(row["path"]): row for row in manifest["files"]}
    measurements = []
    for location, count in (("A", 60), ("B", 44)):
        for measurement_id in range(1, count + 1):
            relative = (
                f"datasets-location_{location}/room_climate-location_{location}-"
                f"measurement{measurement_id:02d}.csv"
            )
            measurements.append(
                parse_measurement(source_root / relative, source_row=by_path[relative])
            )
    return tuple(measurements)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def _measurement_profile(item: RoomClimateMeasurement) -> dict:
    rows = len(item.event_id)
    node_dt = np.concatenate(
        [
            np.diff(item.absolute_time_ms[item.node_id == node]) / 1000.0
            for node in LOCATION_NODES[item.location]
        ]
    )
    seconds = pd.DataFrame(
        {
            "relative": item.relative_time_s,
            "node": item.node_id,
            "occupancy": item.occupancy_count,
            "activity": item.activity,
        }
    ).groupby("relative", sort=False)
    nodes_per_second = seconds["node"].nunique().to_numpy(dtype=np.int64)
    occupancy = item.occupancy.astype(np.int8)
    return {
        "case_id": f"{item.location}_{item.measurement_id:02d}",
        "location": item.location,
        "measurement_id": item.measurement_id,
        "source_path": item.source_path,
        "source_sha256": item.source_sha256,
        "source_rows": item.source_row_count,
        "rows": rows,
        "exact_duplicate_rows_collapsed": item.exact_duplicate_rows_collapsed,
        "duration_seconds": float(
            (item.absolute_time_ms[-1] - item.absolute_time_ms[0]) / 1000.0
        ),
        "nodes": list(LOCATION_NODES[item.location]),
        "native_node_interval_seconds": _quantiles(node_dt),
        "same_integer_second_groups": int(len(nodes_per_second)),
        "same_integer_second_full_node_fraction": float(
            np.mean(nodes_per_second == len(LOCATION_NODES[item.location]))
        ),
        "duplicate_integer_second_node_rows": int(
            rows
            - len(
                set(
                    zip(
                        map(int, item.relative_time_s),
                        map(int, item.node_id),
                        strict=True,
                    )
                )
            )
        ),
        "integer_second_occupancy_conflicts": int(
            np.sum(seconds["occupancy"].nunique().to_numpy() > 1)
        ),
        "integer_second_activity_conflicts": int(
            np.sum(seconds["activity"].nunique().to_numpy() > 1)
        ),
        "occupancy_positive_rows": int(np.sum(occupancy)),
        "occupancy_prevalence": float(np.mean(occupancy)),
        "binary_occupancy_transitions": int(np.sum(occupancy[1:] != occupancy[:-1])),
        "count_state_transitions": int(
            np.sum(item.occupancy_count[1:] != item.occupancy_count[:-1])
        ),
        "temperature_range_c": [float(np.min(item.climate[:, 0])), float(np.max(item.climate[:, 0]))],
        "humidity_range_percent": [
            float(np.min(item.climate[:, 1])),
            float(np.max(item.climate[:, 1])),
        ],
    }


def profile_development(measurements: Iterable[RoomClimateMeasurement]) -> dict:
    items = tuple(measurements)
    if tuple((item.location, item.measurement_id) for item in items) != tuple(
        [("A", index) for index in range(1, 61)]
        + [("B", index) for index in range(1, 45)]
    ):
        raise ValueError("Room Climate development case roster changed")
    rows = tuple(_measurement_profile(item) for item in items)
    locations = {}
    for location in ("A", "B"):
        selected = [row for row in rows if row["location"] == location]
        locations[location] = {
            "measurements": len(selected),
            "rows": sum(row["rows"] for row in selected),
            "nodes": list(LOCATION_NODES[location]),
            "all_measurements_have_both_occupancy_classes": all(
                0 < row["occupancy_positive_rows"] < row["rows"] for row in selected
            ),
            "all_measurements_have_binary_transitions": all(
                row["binary_occupancy_transitions"] > 0 for row in selected
            ),
            "binary_occupancy_transitions": sum(
                row["binary_occupancy_transitions"] for row in selected
            ),
            "count_state_transitions": sum(row["count_state_transitions"] for row in selected),
            "occupancy_prevalence": float(
                sum(row["occupancy_positive_rows"] for row in selected)
                / sum(row["rows"] for row in selected)
            ),
            "median_native_node_interval_seconds": float(
                np.median([row["native_node_interval_seconds"]["median"] for row in selected])
            ),
            "median_full_node_integer_second_fraction": float(
                np.median([row["same_integer_second_full_node_fraction"] for row in selected])
            ),
            "duplicate_integer_second_node_rows": sum(
                row["duplicate_integer_second_node_rows"] for row in selected
            ),
            "exact_duplicate_rows_collapsed": sum(
                row["exact_duplicate_rows_collapsed"] for row in selected
            ),
            "integer_second_label_conflicts": {
                "occupancy": sum(row["integer_second_occupancy_conflicts"] for row in selected),
                "activity": sum(row["integer_second_activity_conflicts"] for row in selected),
            },
        }
    ready = all(
        value["all_measurements_have_both_occupancy_classes"]
        and value["all_measurements_have_binary_transitions"]
        for value in locations.values()
    )
    return {
        "schema": "autorole.room_climate_source_readiness.v1",
        "decision": "NATIVE_ASYNCHRONOUS_REPORTING_READY" if ready else "SOURCE_NOT_READY",
        "locations": locations,
        "measurement_rows": list(rows),
        "semantic_findings": {
            "simultaneous_all_node_selection_supported": False,
            "native_asynchronous_reporting_supported": ready,
            "integer_second_alignment_is_valid": False,
            "reason": (
                "Each node samples about every four seconds on an interleaved row stream; integer-second "
                "grouping creates incomplete cells, duplicate node-seconds and transition-time label conflicts."
            ),
            "held_location_C_opened": False,
        },
        "boundaries": {
            "locations_A_B_values_and_labels_consumed": True,
            "location_C_values_labels_and_floorplan_opened": False,
            "mechanism_or_model_executed": False,
            "simulator_firmware_radio_energy_or_hardware_used": False,
        },
    }


__all__ = [
    "COLUMNS",
    "LOCATION_NODES",
    "RoomClimateMeasurement",
    "load_development_manifest",
    "load_development_measurements",
    "parse_measurement",
    "profile_development",
]
