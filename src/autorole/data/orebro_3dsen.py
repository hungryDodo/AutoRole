"""Source-bound adapter for the Örebro 3D ethanol-dispersion experiments."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
from pathlib import Path, PurePosixPath
import stat
from typing import BinaryIO, Iterable
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file


ARCHIVE_NAME = "Orebro3DSEN-d5a55a0fc5e77b95456fbb7be62bc8154508dbee.zip"
ARCHIVE_SHA256 = "502997e66ebaa49ecf186b9751f3d040ac9c78bf33450df53bb8934de4e9e21e"
ARCHIVE_SIZE_BYTES = 11_873_287
SOURCE_COMMIT = "d5a55a0fc5e77b95456fbb7be62bc8154508dbee"
PREFIX = f"Orebro3DSEN-{SOURCE_COMMIT}/"
RIGHTS = "GNU GPL-3.0"
RELEASE_START_S = 600.0
RELEASE_END_S = 6_000.0
ROOM_X_M = 5.94
ROOM_Y_M = 4.56
ROOM_VOLUME_M3 = 78.0
ROOM_Z_M = ROOM_VOLUME_M3 / (ROOM_X_M * ROOM_Y_M)
ROOM_EXTENT_M = (ROOM_X_M, ROOM_Y_M, ROOM_Z_M)

NODE_IDS = tuple(f"C_{x}{y}{z}" for x in range(3) for y in range(3) for z in range(3))
TEMPERATURE_IDS = tuple(f"T_{index}" for index in range(1, 5))
HUMIDITY_IDS = tuple(f"H_{index}" for index in range(1, 5))
CSV_HEADER = (
    "# t (s)",
    *(f"{name} (ppm)" for name in NODE_IDS),
    *(f"{name} (deg)" for name in TEMPERATURE_IDS),
    *(f"{name} (% r.h.)" for name in HUMIDITY_IDS),
    "Wdir (deg)",
    "Wspd (m/s)",
)

EXPECTED_ROWS = {
    1: 15_239,
    2: 13_559,
    3: 13_026,
    4: 13_851,
    5: 11_892,
    6: 13_812,
    7: 13_905,
    8: 14_159,
    9: 12_000,
    10: 12_984,
}

EXPECTED_MEMBERS = {
    "": 0,
    "LICENSE": 35_147,
    "README.md": 5_713,
    "bouts.py": 2_027,
    "img/": 0,
    "img/TableExperiments.PNG": 109_849,
    "img/boutsfreqMap.png": 465_897,
    "img/meanMap.png": 461_204,
    "img/rawSignal.png": 1_497_975,
    "img/room_labelled.png": 485_206,
    "img/room_real_labelled.png": 1_870_105,
    "img/tempHumi.png": 421_963,
    "img/windrose.png": 398_700,
    "log_wsn.py": 2_184,
    "logs/": 0,
    **{
        f"logs/Exp{experiment_id:02d}.csv": size
        for experiment_id, size in zip(
            range(1, 11),
            (
                3_733_857,
                3_289_222,
                3_150_043,
                3_406_984,
                3_069_546,
                3_427_956,
                3_375_478,
                3_434_732,
                3_163_544,
                3_271_791,
            ),
            strict=True,
        )
    },
    "test_wsn.py": 350,
    "wsn_lite.py": 10_918,
}


@dataclass(frozen=True)
class OrebroExperimentCondition:
    experiment_id: int
    source_coordinates_m: tuple[float, float, float]
    source_cell: tuple[int, int, int]
    source_strength: str
    artificial_airflow: str
    window: str
    partition: str

    @property
    def member(self) -> str:
        return f"{PREFIX}logs/Exp{self.experiment_id:02d}.csv"


CONDITIONS = (
    OrebroExperimentCondition(
        1, (2.70, 0.50, 0.90), (1, 0, 1), "small", "off", "closed", "train"
    ),
    OrebroExperimentCondition(
        2, (2.70, 0.50, 0.90), (1, 0, 1), "large", "off", "closed", "train"
    ),
    OrebroExperimentCondition(
        3, (5.95, 1.60, 0.00), (2, 1, 0), "large", "off", "closed", "train"
    ),
    OrebroExperimentCondition(
        4, (0.10, 4.50, 2.00), (0, 2, 2), "large", "off", "open", "test"
    ),
    OrebroExperimentCondition(
        5,
        (2.70, 2.70, 0.00),
        (1, 1, 0),
        "large_plus_bubbler",
        "off",
        "closed",
        "validation",
    ),
    OrebroExperimentCondition(
        6, (2.70, 0.50, 0.90), (1, 0, 1), "small", "dc_fan", "closed", "train"
    ),
    OrebroExperimentCondition(
        7, (2.70, 0.10, 2.20), (1, 0, 2), "small", "dc_fan", "closed", "validation"
    ),
    OrebroExperimentCondition(
        8, (2.70, 0.50, 0.90), (1, 0, 1), "small", "tower_fan_i", "closed", "train"
    ),
    OrebroExperimentCondition(
        9, (2.70, 0.50, 0.90), (1, 0, 1), "large", "tower_fan_i", "closed", "train"
    ),
    OrebroExperimentCondition(
        10,
        (2.70, 3.15, 1.75),
        (1, 1, 2),
        "large",
        "tower_fan_iii",
        "closed",
        "test",
    ),
)


def derived_cell_center_coordinates_m() -> np.ndarray:
    """Return public equal-cell centers; these are derived, not surveyed coordinates."""

    extent = np.asarray(ROOM_EXTENT_M, dtype=np.float64)
    indices = np.asarray(
        [(x, y, z) for x in range(3) for y in range(3) for z in range(3)],
        dtype=np.float64,
    )
    coordinates = (indices + 0.5) * extent[None, :] / 3.0
    coordinates.setflags(write=False)
    return coordinates


def nominal_grid_edges() -> np.ndarray:
    indices = [(x, y, z) for x in range(3) for y in range(3) for z in range(3)]
    lookup = {coordinate: index for index, coordinate in enumerate(indices)}
    edges: list[tuple[int, int]] = []
    for source, coordinate in enumerate(indices):
        for axis in range(3):
            for delta in (-1, 1):
                neighbor = list(coordinate)
                neighbor[axis] += delta
                target = lookup.get(tuple(neighbor))
                if target is not None:
                    edges.append((source, target))
    result = np.asarray(sorted(edges), dtype=np.int64).T
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class OrebroExperiment:
    condition: OrebroExperimentCondition
    timestamps_s: np.ndarray
    concentration_ppm: np.ndarray
    temperature_deg_c: np.ndarray
    humidity_percent: np.ndarray
    wind_direction_deg: np.ndarray
    wind_speed_m_s: np.ndarray
    protocol_phase: np.ndarray

    @property
    def source_cell_node(self) -> int:
        return NODE_IDS.index("C_" + "".join(str(value) for value in self.condition.source_cell))


@dataclass(frozen=True)
class Orebro3DSENData:
    experiments: tuple[OrebroExperiment, ...]
    opened_partitions: tuple[str, ...]
    unopened_experiment_ids: tuple[int, ...]
    node_ids: tuple[str, ...]
    coordinates_m: np.ndarray
    edge_index: np.ndarray
    source_manifest: dict[str, object]


def orebro_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "orebro_3dsen")


def _validate_members(archive: zipfile.ZipFile) -> None:
    infos = archive.infolist()
    if len(infos) != len({entry.filename for entry in infos}):
        raise ValueError("Örebro archive has duplicate members")
    actual: dict[str, int] = {}
    for entry in infos:
        path = PurePosixPath(entry.filename)
        mode = entry.external_attr >> 16
        if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(mode):
            raise ValueError(f"unsafe Örebro archive member: {entry.filename}")
        if not entry.filename.startswith(PREFIX):
            raise ValueError("Örebro archive root changed")
        actual[entry.filename.removeprefix(PREFIX)] = int(entry.file_size)
    if actual != EXPECTED_MEMBERS:
        raise ValueError("Örebro archive member roster or size changed")


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _parse_experiment_csv(
    source: BinaryIO,
    condition: OrebroExperimentCondition,
    *,
    expected_rows: int,
) -> OrebroExperiment:
    text = io.TextIOWrapper(source, encoding="mac_roman", newline="")
    reader = csv.reader(text)
    header = tuple(next(reader, ()))
    if header != CSV_HEADER:
        raise ValueError(f"Örebro experiment {condition.experiment_id} header changed")
    timestamps = np.empty(expected_rows, dtype=np.float64)
    concentration = np.empty((expected_rows, 27), dtype=np.float32)
    temperature = np.empty((expected_rows, 4), dtype=np.float32)
    humidity = np.empty((expected_rows, 4), dtype=np.float32)
    wind_direction = np.empty(expected_rows, dtype=np.float32)
    wind_speed = np.empty(expected_rows, dtype=np.float32)
    row_count = 0
    for line_number, row in enumerate(reader, start=2):
        if row_count >= expected_rows or len(row) != 38:
            raise ValueError(
                f"Örebro experiment {condition.experiment_id} row {line_number} changed shape"
            )
        try:
            values = np.asarray(row, dtype=np.float64)
        except ValueError as error:
            raise ValueError(
                f"Örebro experiment {condition.experiment_id} row {line_number} is nonnumeric"
            ) from error
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Örebro experiment {condition.experiment_id} row {line_number} is nonfinite"
            )
        timestamps[row_count] = values[0]
        concentration[row_count] = values[1:28]
        temperature[row_count] = values[28:32]
        humidity[row_count] = values[32:36]
        wind_direction[row_count] = values[36]
        wind_speed[row_count] = values[37]
        row_count += 1
    if row_count != expected_rows or timestamps[0] != 0.0:
        raise ValueError(f"Örebro experiment {condition.experiment_id} row count or origin changed")
    gaps = np.diff(timestamps)
    if np.any(gaps <= 0.0) or np.any(gaps < 0.499) or np.any(gaps > 0.502):
        raise ValueError(f"Örebro experiment {condition.experiment_id} timestamp cadence changed")
    phase = np.where(
        timestamps < RELEASE_START_S,
        0,
        np.where(timestamps < RELEASE_END_S, 1, 2),
    ).astype(np.int8)
    return OrebroExperiment(
        condition=condition,
        timestamps_s=_readonly(timestamps),
        concentration_ppm=_readonly(concentration),
        temperature_deg_c=_readonly(temperature),
        humidity_percent=_readonly(humidity),
        wind_direction_deg=_readonly(wind_direction),
        wind_speed_m_s=_readonly(wind_speed),
        protocol_phase=_readonly(phase),
    )


def load_orebro_3dsen(
    data_root: str | Path | None = None,
    *,
    partitions: Iterable[str] = ("train", "validation"),
    allow_test: bool = False,
) -> Orebro3DSENData:
    """Load whole experiment units; test members require an explicit evaluation transition."""

    requested = tuple(dict.fromkeys(str(value) for value in partitions))
    allowed = {"train", "validation", "test"}
    if not requested or set(requested) - allowed:
        raise ValueError("Örebro partitions must be a nonempty train/validation/test subset")
    if "test" in requested and not allow_test:
        raise ValueError("Örebro test experiments require allow_test=True")
    selected = tuple(condition for condition in CONDITIONS if condition.partition in requested)
    archive_path = orebro_root(data_root) / "_downloads" / ARCHIVE_NAME
    experiments: list[OrebroExperiment] = []
    with verified_regular_file(
        archive_path,
        expected_sha256=ARCHIVE_SHA256,
        expected_size_bytes=ARCHIVE_SIZE_BYTES,
        label="Örebro3DSEN source archive",
    ) as (source, _):
        with zipfile.ZipFile(source) as archive:
            _validate_members(archive)
            for condition in selected:
                with archive.open(condition.member) as member:
                    experiments.append(
                        _parse_experiment_csv(
                            member,
                            condition,
                            expected_rows=EXPECTED_ROWS[condition.experiment_id],
                        )
                    )
    opened = {item.condition.experiment_id for item in experiments}
    coordinates = derived_cell_center_coordinates_m()
    return Orebro3DSENData(
        experiments=tuple(experiments),
        opened_partitions=requested,
        unopened_experiment_ids=tuple(
            condition.experiment_id for condition in CONDITIONS if condition.experiment_id not in opened
        ),
        node_ids=NODE_IDS,
        coordinates_m=coordinates,
        edge_index=nominal_grid_edges(),
        source_manifest={
            "dataset": "orebro_3dsen",
            "source_commit": SOURCE_COMMIT,
            "archive_sha256": ARCHIVE_SHA256,
            "archive_bytes": ARCHIVE_SIZE_BYTES,
            "rights": RIGHTS,
            "split_unit": "whole_experiment_before_feature_windows",
            "opened_experiment_ids": sorted(opened),
            "unopened_experiment_ids": [
                condition.experiment_id
                for condition in CONDITIONS
                if condition.experiment_id not in opened
            ],
            "release_protocol": "600_second_baseline_then_5400_second_release",
            "timestamp_policy": "native_seconds_with_submillisecond_jitter_preserved",
            "coordinate_provenance": (
                "equal_cell_centers_derived_from_author_CAD_5.94x4.56m_and_reported_78m3_room"
            ),
            "coordinate_claim": "derived_nominal_geometry_not_surveyed_node_coordinates",
            "metric_scoring_boundary": (
                "do_not_use_derived_cell_centers_for_meter_error_without_surveyed_node_coordinates"
            ),
            "graph_claim": "nominal_3d_cell_adjacency_not_measured_radio_or_interaction_graph",
            "label_boundary": "source_condition_and_location_are_evaluator_only",
            "hardware_boundary": (
                "five_mixed_TGS_models_calibrated_to_common_ethanol_ppm_not_homogeneous_raw_nodes"
            ),
        },
    )


__all__ = [
    "ARCHIVE_SHA256",
    "CONDITIONS",
    "NODE_IDS",
    "Orebro3DSENData",
    "OrebroExperiment",
    "OrebroExperimentCondition",
    "derived_cell_center_coordinates_m",
    "load_orebro_3dsen",
    "nominal_grid_edges",
    "orebro_root",
]
