"""Hash-bound BATADAL pressure adapter with a sealed test boundary.

Dataset03 is attack-free fit/calibration data. Dataset04 is already-consumed
development data. Its ATT_FLAG column is partial; the frozen official seven
attack intervals are the scoring truth. The C-Town graph is a hydraulic prior,
not measured radio connectivity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import csv
import io
from pathlib import Path
from typing import Iterable

import numpy as np

from autorole.data.battledim import HydraulicLink, parse_epanet_network, sensor_knn_graph
from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file
from autorole.data.types import SensorGraphData, SplitInfo


NETWORK_NAME = "CTOWN.INP"
NETWORK_SHA256 = "9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e"
NETWORK_SIZE_BYTES = 116_999
TRAIN_NAME = "BATADAL_dataset03.csv"
TRAIN_SHA256 = "8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b"
TRAIN_SIZE_BYTES = 2_940_389
DEVELOPMENT_NAME = "BATADAL_dataset04.csv"
DEVELOPMENT_SHA256 = "4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b"
DEVELOPMENT_SIZE_BYTES = 1_225_392
ATTACK_SOURCE_NAME = "Attacks_TrainingDataset2.png"
ATTACK_SOURCE_SHA256 = "18d21b6404e0384a8e7cb32389282e92c5cf67d9d7509491332a7dc3c4b7e1f3"
ATTACK_SOURCE_SIZE_BYTES = 188_613

EXPECTED_TRAIN_ROWS = 8_761
EXPECTED_DEVELOPMENT_ROWS = 4_177
EXPECTED_PARTIAL_POSITIVE_HOURS = 219
LEVEL_COLUMNS = (
    "L_T1",
    "L_T2",
    "L_T3",
    "L_T4",
    "L_T5",
    "L_T6",
    "L_T7",
)
FLOW_COLUMNS = (
    "F_PU1",
    "F_PU2",
    "F_PU3",
    "F_PU4",
    "F_PU5",
    "F_PU6",
    "F_PU7",
    "F_PU8",
    "F_PU9",
    "F_PU10",
    "F_PU11",
    "F_V2",
)
STATUS_COLUMNS = (
    "S_PU1",
    "S_PU2",
    "S_PU3",
    "S_PU4",
    "S_PU5",
    "S_PU6",
    "S_PU7",
    "S_PU8",
    "S_PU9",
    "S_PU10",
    "S_PU11",
    "S_V2",
)
PRESSURE_COLUMNS = (
    "P_J280",
    "P_J269",
    "P_J300",
    "P_J256",
    "P_J289",
    "P_J415",
    "P_J302",
    "P_J306",
    "P_J307",
    "P_J317",
    "P_J14",
    "P_J422",
)
ALL_SCADA_COLUMNS = (
    LEVEL_COLUMNS
    + tuple(
        column
        for flow, status in zip(FLOW_COLUMNS, STATUS_COLUMNS)
        for column in (flow, status)
    )
    + PRESSURE_COLUMNS
)

# Inclusive endpoints copied from the hash-bound official post-release image.
OFFICIAL_ATTACK_TIMES = (
    ("attack_1", "2016-09-13T23:00:00", "2016-09-16T00:00:00"),
    ("attack_2", "2016-09-26T11:00:00", "2016-09-27T10:00:00"),
    ("attack_3", "2016-10-09T09:00:00", "2016-10-11T20:00:00"),
    ("attack_4", "2016-10-29T19:00:00", "2016-11-02T16:00:00"),
    ("attack_5", "2016-11-26T17:00:00", "2016-11-29T04:00:00"),
    ("attack_6", "2016-12-06T07:00:00", "2016-12-10T04:00:00"),
    ("attack_7", "2016-12-14T15:00:00", "2016-12-19T04:00:00"),
)
EXPECTED_ATTACK_DURATIONS_HOURS = (50, 24, 60, 94, 60, 94, 110)


@dataclass(frozen=True)
class BatadalTable:
    columns: tuple[str, ...]
    timestamps: np.ndarray
    all_scada_columns: tuple[str, ...]
    all_scada: np.ndarray
    level_columns: tuple[str, ...]
    level_m: np.ndarray
    flow_columns: tuple[str, ...]
    flow_lps: np.ndarray
    status_columns: tuple[str, ...]
    status: np.ndarray
    pressure_columns: tuple[str, ...]
    pressure_m: np.ndarray
    attack_flag: np.ndarray


@dataclass(frozen=True)
class BatadalAttackInterval:
    attack_id: str
    start_time: np.datetime64
    end_time_inclusive: np.datetime64
    start_step: int
    end_step_exclusive: int

    @property
    def duration_hours(self) -> int:
        return self.end_step_exclusive - self.start_step


@dataclass(frozen=True)
class BatadalData:
    normal: SensorGraphData
    train_timestamps: np.ndarray
    train_all_scada: np.ndarray
    train_level_m: np.ndarray
    train_flow_lps: np.ndarray
    train_status: np.ndarray
    train_pressure_m: np.ndarray
    development_timestamps: np.ndarray
    development_all_scada: np.ndarray
    development_level_m: np.ndarray
    development_flow_lps: np.ndarray
    development_status: np.ndarray
    development_pressure_m: np.ndarray
    partial_attack_flag: np.ndarray
    official_attack_mask: np.ndarray
    attack_intervals: tuple[BatadalAttackInterval, ...]
    all_scada_columns: tuple[str, ...]
    level_columns: tuple[str, ...]
    flow_columns: tuple[str, ...]
    status_columns: tuple[str, ...]
    pressure_columns: tuple[str, ...]
    hydraulic_nodes: tuple[str, ...]
    hydraulic_links: tuple[HydraulicLink, ...]
    hydraulic_coordinates: dict[str, tuple[float, float]]
    sensor_hop_distances: np.ndarray


def batadal_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "batadal")


def _verified_text(path: Path, *, sha256: str, size_bytes: int, label: str) -> str:
    with verified_regular_file(
        path,
        expected_sha256=sha256,
        expected_size_bytes=size_bytes,
        label=label,
    ) as (source, _):
        return source.read().decode("utf-8-sig")


def _verify_binary(path: Path, *, sha256: str, size_bytes: int, label: str) -> None:
    with verified_regular_file(
        path,
        expected_sha256=sha256,
        expected_size_bytes=size_bytes,
        label=label,
    ) as (source, _):
        source.read(1)


def parse_batadal_table(payload: str) -> BatadalTable:
    """Parse one comma-separated hourly BATADAL table without inferring truth."""

    reader = csv.reader(io.StringIO(payload))
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise ValueError("BATADAL table is empty") from exc
    header = [value.strip() for value in raw_header]
    if (
        not header
        or header[0] != "DATETIME"
        or header[-1] != "ATT_FLAG"
        or len(set(header)) != len(header)
    ):
        raise ValueError("BATADAL table header is unsupported")
    scada_columns = tuple(header[1:-1])
    # Keep the original pressure-only parser surface available for focused users,
    # while the dataset loader below requires the complete frozen SCADA roster.
    if scada_columns not in {PRESSURE_COLUMNS, ALL_SCADA_COLUMNS}:
        if tuple(value for value in header if value.startswith("P_")) != PRESSURE_COLUMNS:
            raise ValueError("BATADAL pressure roster or ordering changed")
        raise ValueError("BATADAL SCADA roster or ordering changed")
    pressure_columns = tuple(value for value in scada_columns if value.startswith("P_"))
    if pressure_columns != PRESSURE_COLUMNS:
        raise ValueError("BATADAL pressure roster or ordering changed")
    level_columns = tuple(value for value in scada_columns if value.startswith("L_"))
    flow_columns = tuple(value for value in scada_columns if value.startswith("F_"))
    status_columns = tuple(value for value in scada_columns if value.startswith("S_"))
    if scada_columns == ALL_SCADA_COLUMNS and (
        level_columns != LEVEL_COLUMNS
        or flow_columns != FLOW_COLUMNS
        or status_columns != STATUS_COLUMNS
    ):
        raise ValueError("BATADAL SCADA roster or ordering changed")
    scada_indices = [header.index(value) for value in scada_columns]
    level_indices = [header.index(value) for value in level_columns]
    flow_indices = [header.index(value) for value in flow_columns]
    status_indices = [header.index(value) for value in status_columns]
    pressure_indices = [header.index(value) for value in pressure_columns]
    flag_index = header.index("ATT_FLAG")

    timestamps: list[np.datetime64] = []
    all_scada: list[list[float]] = []
    levels: list[list[float]] = []
    flows: list[list[float]] = []
    statuses: list[list[int]] = []
    pressures: list[list[float]] = []
    flags: list[int] = []
    for row_number, row in enumerate(reader, start=2):
        if len(row) != len(header):
            raise ValueError(f"BATADAL row {row_number} has the wrong width")
        fields = [value.strip() for value in row]
        try:
            moment = datetime.strptime(fields[0], "%d/%m/%y %H")
            scada_values = [float(fields[index]) for index in scada_indices]
            level_values = [float(fields[index]) for index in level_indices]
            flow_values = [float(fields[index]) for index in flow_indices]
            status_values = [float(fields[index]) for index in status_indices]
            values = [float(fields[index]) for index in pressure_indices]
            flag = int(fields[flag_index])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"BATADAL row {row_number} is malformed") from exc
        if not np.all(np.isfinite(scada_values)):
            raise ValueError(f"BATADAL row {row_number} has invalid pressure or flag data")
        if not set(status_values) <= {0.0, 1.0}:
            raise ValueError(f"BATADAL row {row_number} has invalid SCADA status data")
        if flag not in {-999, 0, 1}:
            raise ValueError(f"BATADAL row {row_number} has invalid pressure or flag data")
        timestamps.append(np.datetime64(moment, "s"))
        all_scada.append(scada_values)
        levels.append(level_values)
        flows.append(flow_values)
        statuses.append([int(value) for value in status_values])
        pressures.append(values)
        flags.append(flag)
    if not timestamps:
        raise ValueError("BATADAL table has no data rows")
    timestamp_array = np.asarray(timestamps, dtype="datetime64[s]")
    if timestamp_array.size > 1 and not np.all(
        np.diff(timestamp_array) == np.timedelta64(1, "h")
    ):
        raise ValueError("BATADAL timestamps must be strictly regular hourly samples")
    return BatadalTable(
        columns=tuple(header),
        timestamps=timestamp_array,
        all_scada_columns=scada_columns,
        all_scada=np.asarray(all_scada, dtype=np.float32),
        level_columns=level_columns,
        level_m=np.asarray(levels, dtype=np.float32),
        flow_columns=flow_columns,
        flow_lps=np.asarray(flows, dtype=np.float32),
        status_columns=status_columns,
        status=np.asarray(statuses, dtype=np.int8),
        pressure_columns=pressure_columns,
        pressure_m=np.asarray(pressures, dtype=np.float32),
        attack_flag=np.asarray(flags, dtype=np.int16),
    )


def official_attack_intervals(
    timestamps: np.ndarray,
) -> tuple[tuple[BatadalAttackInterval, ...], np.ndarray]:
    """Bind the frozen seven official intervals to an exact hourly roster."""

    roster = np.asarray(timestamps, dtype="datetime64[s]")
    if roster.ndim != 1 or roster.size == 0:
        raise ValueError("BATADAL attack interval roster is invalid")
    intervals: list[BatadalAttackInterval] = []
    mask = np.zeros(roster.shape, dtype=bool)
    prior_end = 0
    for attack_id, start_text, end_text in OFFICIAL_ATTACK_TIMES:
        start = np.datetime64(start_text, "s")
        end = np.datetime64(end_text, "s")
        starts = np.flatnonzero(roster == start)
        ends = np.flatnonzero(roster == end)
        if starts.size != 1 or ends.size != 1:
            raise ValueError(f"official BATADAL interval {attack_id} is outside the roster")
        start_step = int(starts[0])
        end_step_exclusive = int(ends[0]) + 1
        if start_step < prior_end or end_step_exclusive <= start_step:
            raise ValueError("official BATADAL intervals overlap or are unordered")
        mask[start_step:end_step_exclusive] = True
        intervals.append(
            BatadalAttackInterval(
                attack_id=attack_id,
                start_time=start,
                end_time_inclusive=end,
                start_step=start_step,
                end_step_exclusive=end_step_exclusive,
            )
        )
        prior_end = end_step_exclusive
    durations = tuple(interval.duration_hours for interval in intervals)
    if durations != EXPECTED_ATTACK_DURATIONS_HOURS:
        raise ValueError("official BATADAL interval durations changed")
    return tuple(intervals), mask


def _hydraulic_hop_distances(
    sensor_ids: Iterable[str],
    nodes: tuple[str, ...],
    links: tuple[HydraulicLink, ...],
) -> np.ndarray:
    selected = tuple(sensor_ids)
    graph = {node: set() for node in nodes}
    for link in links:
        graph[link.node_a].add(link.node_b)
        graph[link.node_b].add(link.node_a)
    result = np.full((len(selected), len(selected)), -1, dtype=np.int32)
    for source_index, source in enumerate(selected):
        if source not in graph:
            raise ValueError(f"BATADAL pressure sensor {source} is absent from C-Town")
        distances = {source: 0}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if neighbor not in distances:
                    distances[neighbor] = distances[node] + 1
                    queue.append(neighbor)
        for target_index, target in enumerate(selected):
            result[source_index, target_index] = distances.get(target, -1)
    if np.any(result < 0) or not np.array_equal(result, result.T):
        raise ValueError("C-Town must connect all BATADAL pressure sensors")
    return result


def load_batadal_dataset(data_root: str | Path | None = None) -> BatadalData:
    """Load development-only BATADAL sources without touching the test archive."""

    download = batadal_root(data_root) / "_downloads"
    train = parse_batadal_table(
        _verified_text(
            download / TRAIN_NAME,
            sha256=TRAIN_SHA256,
            size_bytes=TRAIN_SIZE_BYTES,
            label="BATADAL attack-free Dataset03",
        )
    )
    development = parse_batadal_table(
        _verified_text(
            download / DEVELOPMENT_NAME,
            sha256=DEVELOPMENT_SHA256,
            size_bytes=DEVELOPMENT_SIZE_BYTES,
            label="BATADAL consumed development Dataset04",
        )
    )
    nodes, links, coordinates = parse_epanet_network(
        _verified_text(
            download / NETWORK_NAME,
            sha256=NETWORK_SHA256,
            size_bytes=NETWORK_SIZE_BYTES,
            label="BATADAL nominal C-Town EPANET network",
        )
    )
    _verify_binary(
        download / ATTACK_SOURCE_NAME,
        sha256=ATTACK_SOURCE_SHA256,
        size_bytes=ATTACK_SOURCE_SIZE_BYTES,
        label="BATADAL official development attack schedule",
    )
    if (
        train.columns != development.columns
        or train.all_scada_columns != ALL_SCADA_COLUMNS
        or development.all_scada_columns != ALL_SCADA_COLUMNS
        or train.level_columns != LEVEL_COLUMNS
        or development.level_columns != LEVEL_COLUMNS
        or train.flow_columns != FLOW_COLUMNS
        or development.flow_columns != FLOW_COLUMNS
        or train.status_columns != STATUS_COLUMNS
        or development.status_columns != STATUS_COLUMNS
        or train.pressure_columns != development.pressure_columns
        or train.all_scada.shape != (EXPECTED_TRAIN_ROWS, len(ALL_SCADA_COLUMNS))
        or development.all_scada.shape
        != (EXPECTED_DEVELOPMENT_ROWS, len(ALL_SCADA_COLUMNS))
        or train.level_m.shape != (EXPECTED_TRAIN_ROWS, len(LEVEL_COLUMNS))
        or development.level_m.shape != (EXPECTED_DEVELOPMENT_ROWS, len(LEVEL_COLUMNS))
        or train.flow_lps.shape != (EXPECTED_TRAIN_ROWS, len(FLOW_COLUMNS))
        or development.flow_lps.shape
        != (EXPECTED_DEVELOPMENT_ROWS, len(FLOW_COLUMNS))
        or train.status.shape != (EXPECTED_TRAIN_ROWS, len(STATUS_COLUMNS))
        or development.status.shape
        != (EXPECTED_DEVELOPMENT_ROWS, len(STATUS_COLUMNS))
        or train.pressure_m.shape != (EXPECTED_TRAIN_ROWS, len(PRESSURE_COLUMNS))
        or development.pressure_m.shape
        != (EXPECTED_DEVELOPMENT_ROWS, len(PRESSURE_COLUMNS))
        or train.timestamps[0] != np.datetime64("2014-01-06T00:00:00", "s")
        or train.timestamps[-1] != np.datetime64("2015-01-06T00:00:00", "s")
        or development.timestamps[0] != np.datetime64("2016-07-04T00:00:00", "s")
        or development.timestamps[-1] != np.datetime64("2016-12-25T00:00:00", "s")
    ):
        raise ValueError("BATADAL source dimensions, schema, or time roster changed")
    if np.any(train.attack_flag != 0):
        raise ValueError("BATADAL Dataset03 must remain attack-free")
    if set(np.unique(development.attack_flag).tolist()) != {-999, 1}:
        raise ValueError("BATADAL Dataset04 partial ATT_FLAG encoding changed")
    partial_positive = development.attack_flag == 1
    if int(np.sum(partial_positive)) != EXPECTED_PARTIAL_POSITIVE_HOURS:
        raise ValueError("BATADAL Dataset04 partial positive-hour count changed")

    intervals, official_mask = official_attack_intervals(development.timestamps)
    if np.any(partial_positive & ~official_mask):
        raise ValueError("BATADAL partial ATT_FLAG falls outside official attack intervals")

    sensor_ids = tuple(value.removeprefix("P_") for value in PRESSURE_COLUMNS)
    if not set(sensor_ids) <= set(coordinates):
        raise ValueError("BATADAL pressure nodes lack nominal C-Town coordinates")
    hops = _hydraulic_hop_distances(sensor_ids, nodes, links)
    edge_index, edge_weight = sensor_knn_graph(hops)
    train_stop = int(np.floor(0.8 * EXPECTED_TRAIN_ROWS))
    seconds = train.timestamps.astype(np.int64).astype(np.float64)
    normal = SensorGraphData(
        x=train.pressure_m[:, :, None].astype(np.float32),
        mask=np.ones((EXPECTED_TRAIN_ROWS, len(sensor_ids), 1), dtype=np.float32),
        timestamps=seconds,
        node_ids=list(sensor_ids),
        channel_names=["pressure_head_m"],
        coords=np.asarray([coordinates[name] for name in sensor_ids], dtype=np.float32),
        edge_index=edge_index,
        edge_weight=edge_weight,
        labels={"attack_free": np.ones(EXPECTED_TRAIN_ROWS, dtype=np.int8)},
        metadata={
            "dataset": "batadal",
            "evidence_scope": "official_hash_bound_development_only",
            "source": {
                "record": "https://www.batadal.net/data.html",
                "dataset03_sha256": TRAIN_SHA256,
                "dataset04_sha256": DEVELOPMENT_SHA256,
                "network_sha256": NETWORK_SHA256,
                "attack_schedule_sha256": ATTACK_SOURCE_SHA256,
                "rights": "CC BY 4.0",
            },
            "source_pressure_columns": list(PRESSURE_COLUMNS),
            "graph_provenance": "nominal_epanet_hydraulic_hop:symmetric_4nn_sensor_projection",
            "topology_claim": "g_sense_nominal_hydraulic_prior_not_measured_radio",
            "coordinate_claim": "nominal_epanet_model_xy_not_surveyed_radio_geometry",
            "expected_period_seconds": 3600.0,
            "split_strategy": "dataset03_first80_fit_last20_normal_calibration",
            "development_boundary": "dataset04_consumed_once_after_configuration_freeze",
            "truth_boundary": "official_7_intervals_not_partial_ATT_FLAG",
            "sealed_boundary": "BATADAL_test_dataset.zip_is_never_opened_by_this_adapter",
        },
        split=SplitInfo(
            train=np.arange(train_stop, dtype=np.int64),
            val=np.arange(train_stop, EXPECTED_TRAIN_ROWS, dtype=np.int64),
            test=np.empty(0, dtype=np.int64),
        ),
    )
    normal.fit_normalization(method="q7_robust_symmetric")
    return BatadalData(
        normal=normal,
        train_timestamps=train.timestamps,
        train_all_scada=train.all_scada,
        train_level_m=train.level_m,
        train_flow_lps=train.flow_lps,
        train_status=train.status,
        train_pressure_m=train.pressure_m,
        development_timestamps=development.timestamps,
        development_all_scada=development.all_scada,
        development_level_m=development.level_m,
        development_flow_lps=development.flow_lps,
        development_status=development.status,
        development_pressure_m=development.pressure_m,
        partial_attack_flag=development.attack_flag,
        official_attack_mask=official_mask,
        attack_intervals=intervals,
        all_scada_columns=ALL_SCADA_COLUMNS,
        level_columns=LEVEL_COLUMNS,
        flow_columns=FLOW_COLUMNS,
        status_columns=STATUS_COLUMNS,
        pressure_columns=PRESSURE_COLUMNS,
        hydraulic_nodes=nodes,
        hydraulic_links=links,
        hydraulic_coordinates=coordinates,
        sensor_hop_distances=hops,
    )


__all__ = [
    "ALL_SCADA_COLUMNS",
    "ATTACK_SOURCE_SHA256",
    "BatadalAttackInterval",
    "BatadalData",
    "BatadalTable",
    "DEVELOPMENT_SHA256",
    "EXPECTED_ATTACK_DURATIONS_HOURS",
    "FLOW_COLUMNS",
    "LEVEL_COLUMNS",
    "OFFICIAL_ATTACK_TIMES",
    "PRESSURE_COLUMNS",
    "STATUS_COLUMNS",
    "TRAIN_SHA256",
    "batadal_root",
    "load_batadal_dataset",
    "official_attack_intervals",
    "parse_batadal_table",
]
