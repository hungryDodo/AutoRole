"""Hash-bound 2018 BattLeDIM pressure/topology adapter.

The 2019 evaluation outcomes are deliberately outside this loader.  The nominal
EPANET topology is a sensing-domain prior, never a measured radio graph.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import csv
import io
from pathlib import Path
from typing import Iterable

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file
from autorole.data.types import SensorGraphData, SplitInfo


PRESSURE_NAME = "2018_SCADA_Pressures.csv"
PRESSURE_SHA256 = "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae"
PRESSURE_SIZE_BYTES = 22_593_812
DEMAND_NAME = "2018_SCADA_Demands.csv"
DEMAND_SHA256 = "713d9f03ff94128f44c7d8036a032cc1d7eebcbbc94fda9def2bbc3efc047dd5"
DEMAND_SIZE_BYTES = 56_499_753
FLOW_NAME = "2018_SCADA_Flows.csv"
FLOW_SHA256 = "7f7e8625c9d92b083ee079a54cffb9ef803876de1e35017c1da0455968daf3ff"
FLOW_SIZE_BYTES = 4_023_420
LEVEL_NAME = "2018_SCADA_Levels.csv"
LEVEL_SHA256 = "a1fc5f0229448a620b6220f4d079b3162a255b3070acdce448608fbfc760903c"
LEVEL_SIZE_BYTES = 2_721_000
LEAKAGE_NAME = "2018_Leakages.csv"
LEAKAGE_SHA256 = "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6"
LEAKAGE_SIZE_BYTES = 6_234_468
NETWORK_NAME = "L-TOWN.inp"
NETWORK_SHA256 = "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436"
NETWORK_SIZE_BYTES = 412_200
EXPECTED_STEPS = 105_120
EXPECTED_PRESSURE_SENSORS = 33
EXPECTED_DEMAND_METERS = 82
EXPECTED_FLOW_METERS = 3
EXPECTED_LEVEL_METERS = 1
EXPECTED_LEAKS = 14
SENSING_NEIGHBORS = 4
TRAIN_CUTOFF = np.datetime64("2018-07-01T00:00:00", "s")


@dataclass(frozen=True)
class HydraulicLink:
    link_id: str
    node_a: str
    node_b: str
    kind: str


@dataclass(frozen=True)
class LeakEvent:
    pipe_id: str
    start_step: int
    ten_percent_step: int
    peak_step: int
    end_step_exclusive: int
    peak_rate: float
    onset: str


@dataclass(frozen=True)
class BattLeDIMData:
    sensors: SensorGraphData
    leak_ids: tuple[str, ...]
    leak_rates: np.ndarray
    leak_events: tuple[LeakEvent, ...]
    hydraulic_nodes: tuple[str, ...]
    hydraulic_links: tuple[HydraulicLink, ...]
    hydraulic_coordinates: dict[str, tuple[float, float]]
    sensor_hop_distances: np.ndarray


@dataclass(frozen=True)
class BattLeDIMAuxiliaryData:
    """Official 2018 process context, separate from homogeneous pressure nodes."""

    timestamps: np.ndarray
    demand_ids: tuple[str, ...]
    demands_lph: np.ndarray
    flow_ids: tuple[str, ...]
    flows_m3h: np.ndarray
    level_ids: tuple[str, ...]
    levels_m: np.ndarray


def battledim_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "battledim")


def _verified_text(
    path: Path, *, sha256: str, size_bytes: int, label: str
) -> str:
    with verified_regular_file(
        path,
        expected_sha256=sha256,
        expected_size_bytes=size_bytes,
        label=label,
    ) as (source, _):
        return source.read().decode("utf-8-sig")


def parse_epanet_network(
    payload: str,
) -> tuple[tuple[str, ...], tuple[HydraulicLink, ...], dict[str, tuple[float, float]]]:
    """Parse only identities, connectivity, and nominal coordinates from an INP file."""

    nodes: set[str] = set()
    links: list[HydraulicLink] = []
    coordinates: dict[str, tuple[float, float]] = {}
    section = ""
    link_sections = {
        "[PIPES]": "pipe",
        "[PUMPS]": "pump",
        "[VALVES]": "valve",
    }
    for raw in payload.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line.upper()
            continue
        fields = line.split(";", 1)[0].split()
        if section in {"[JUNCTIONS]", "[RESERVOIRS]", "[TANKS]"}:
            if fields:
                nodes.add(fields[0])
        elif section in link_sections and len(fields) >= 3:
            link = HydraulicLink(fields[0], fields[1], fields[2], link_sections[section])
            links.append(link)
            nodes.update((link.node_a, link.node_b))
        elif section == "[COORDINATES]" and len(fields) >= 3:
            if fields[0] in coordinates:
                raise ValueError(f"duplicate EPANET coordinate for {fields[0]}")
            point = (float(fields[1]), float(fields[2]))
            if not np.all(np.isfinite(point)):
                raise ValueError("EPANET coordinates must be finite")
            coordinates[fields[0]] = point
    if not nodes or not links:
        raise ValueError("EPANET network lacks nodes or hydraulic links")
    link_ids = [link.link_id for link in links]
    if len(link_ids) != len(set(link_ids)):
        raise ValueError("EPANET link IDs must be unique")
    unknown_coordinates = set(coordinates) - nodes
    if unknown_coordinates:
        raise ValueError("EPANET coordinates refer to unknown nodes")
    return tuple(sorted(nodes)), tuple(links), coordinates


def _parse_semicolon_table(payload: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    reader = csv.reader(io.StringIO(payload), delimiter=";")
    try:
        header = next(reader)
    except StopIteration as exc:
        raise ValueError("BattLeDIM table is empty") from exc
    if not header or header[0] != "Timestamp" or len(set(header)) != len(header):
        raise ValueError("BattLeDIM table header is unsupported")
    timestamp_rows: list[np.datetime64] = []
    value_rows: list[list[float]] = []
    for row_number, row in enumerate(reader, start=2):
        if len(row) != len(header):
            raise ValueError(f"BattLeDIM row {row_number} has the wrong width")
        try:
            timestamp = np.datetime64(row[0].replace(" ", "T"), "s")
            values = [float(value.replace(",", ".")) for value in row[1:]]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"BattLeDIM row {row_number} is malformed") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError(f"BattLeDIM row {row_number} is nonfinite")
        timestamp_rows.append(timestamp)
        value_rows.append(values)
    timestamps = np.asarray(timestamp_rows, dtype="datetime64[s]")
    values = np.asarray(value_rows, dtype=np.float32)
    if timestamps.size > 1 and not np.all(np.diff(timestamps) == np.timedelta64(5, "m")):
        raise ValueError("BattLeDIM timestamps must be strictly regular five-minute samples")
    return header[1:], timestamps, values


def derive_leak_events(leak_ids: Iterable[str], rates: np.ndarray) -> tuple[LeakEvent, ...]:
    names = tuple(leak_ids)
    values = np.asarray(rates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(names) or np.any(values < 0):
        raise ValueError("leak rates must be a non-negative step-by-leak matrix")
    events: list[LeakEvent] = []
    for column, pipe_id in enumerate(names):
        series = values[:, column]
        peak = float(np.max(series))
        positive = np.flatnonzero(series > 0)
        if not np.isfinite(peak) or peak <= 0 or positive.size == 0:
            raise ValueError(f"leak {pipe_id} has no finite positive interval")
        at_ten_percent = np.flatnonzero(series >= 0.10 * peak)
        peak_steps = np.flatnonzero(series == peak)
        start = int(positive[0])
        end = int(positive[-1]) + 1
        if np.any(series[start:end] <= 0):
            raise ValueError(f"leak {pipe_id} has a discontinuous active interval")
        ten = int(at_ten_percent[0])
        peak_step = int(peak_steps[0])
        # Abrupt emitters are pressure-dependent, so their maximum rate may occur
        # later even though they enter above 10% of that maximum immediately.
        onset = "abrupt" if ten == start else "incipient"
        events.append(LeakEvent(pipe_id, start, ten, peak_step, end, peak, onset))
    return tuple(events)


def _adjacency(
    nodes: Iterable[str], links: Iterable[HydraulicLink]
) -> dict[str, set[str]]:
    graph = {node: set() for node in nodes}
    for link in links:
        graph[link.node_a].add(link.node_b)
        graph[link.node_b].add(link.node_a)
    return graph


def _hop_distances(
    sensor_ids: list[str], nodes: tuple[str, ...], links: tuple[HydraulicLink, ...]
) -> np.ndarray:
    graph = _adjacency(nodes, links)
    result = np.full((len(sensor_ids), len(sensor_ids)), -1, dtype=np.int32)
    for source_index, source in enumerate(sensor_ids):
        if source not in graph:
            raise ValueError(f"pressure sensor {source} is absent from the hydraulic graph")
        distance = {source: 0}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if neighbor not in distance:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        for target_index, target in enumerate(sensor_ids):
            result[source_index, target_index] = distance.get(target, -1)
    if np.any(result < 0) or not np.array_equal(result, result.T):
        raise ValueError("BattLeDIM hydraulic graph must connect all pressure sensors")
    return result


def sensor_knn_graph(hops: np.ndarray, neighbors: int = SENSING_NEIGHBORS) -> tuple[np.ndarray, np.ndarray]:
    distances = np.asarray(hops)
    if (
        distances.ndim != 2
        or distances.shape[0] != distances.shape[1]
        or distances.shape[0] <= neighbors
        or np.any(distances < 0)
        or not np.array_equal(distances, distances.T)
        or np.any(np.diag(distances) != 0)
    ):
        raise ValueError("sensor hop-distance matrix is invalid")
    edges: set[tuple[int, int]] = set()
    for source in range(len(distances)):
        order = np.lexsort((np.arange(len(distances)), distances[source]))
        selected = [int(value) for value in order if int(value) != source][:neighbors]
        for target in selected:
            edges.add((source, target))
            edges.add((target, source))
    ordered = sorted(edges)
    edge_index = np.asarray(ordered, dtype=np.int64).T
    edge_weight = np.asarray(
        [1.0 / float(distances[source, target]) for source, target in ordered],
        dtype=np.float32,
    )
    return edge_index, edge_weight


def load_battledim_dataset(data_root: str | Path | None = None) -> BattLeDIMData:
    """Load hash-bound 2018 development data without opening 2019 outcome files."""

    download = battledim_root(data_root) / "_downloads"
    pressure_names, pressure_time, pressure = _parse_semicolon_table(
        _verified_text(
            download / PRESSURE_NAME,
            sha256=PRESSURE_SHA256,
            size_bytes=PRESSURE_SIZE_BYTES,
            label="BattLeDIM 2018 pressure data",
        )
    )
    leak_ids, leakage_time, leak_rates = _parse_semicolon_table(
        _verified_text(
            download / LEAKAGE_NAME,
            sha256=LEAKAGE_SHA256,
            size_bytes=LEAKAGE_SIZE_BYTES,
            label="BattLeDIM 2018 leakage data",
        )
    )
    nodes, links, coordinates = parse_epanet_network(
        _verified_text(
            download / NETWORK_NAME,
            sha256=NETWORK_SHA256,
            size_bytes=NETWORK_SIZE_BYTES,
            label="BattLeDIM nominal EPANET network",
        )
    )
    if (
        pressure.shape != (EXPECTED_STEPS, EXPECTED_PRESSURE_SENSORS)
        or leak_rates.shape != (EXPECTED_STEPS, EXPECTED_LEAKS)
        or not np.array_equal(pressure_time, leakage_time)
        or pressure_time[0] != np.datetime64("2018-01-01T00:00:00", "s")
        or pressure_time[-1] != np.datetime64("2018-12-31T23:55:00", "s")
    ):
        raise ValueError("BattLeDIM 2018 source dimensions or time roster changed")
    link_ids = {link.link_id for link in links}
    if not set(leak_ids) <= link_ids or not set(pressure_names) <= set(coordinates):
        raise ValueError("BattLeDIM labels or sensors do not bind to the nominal network")

    hops = _hop_distances(pressure_names, nodes, links)
    edge_index, edge_weight = sensor_knn_graph(hops)
    coords = np.asarray([coordinates[name] for name in pressure_names], dtype=np.float32)
    seconds = pressure_time.astype(np.int64).astype(np.float64)
    train = np.flatnonzero(pressure_time < TRAIN_CUTOFF).astype(np.int64)
    validation = np.flatnonzero(pressure_time >= TRAIN_CUTOFF).astype(np.int64)
    sensor_data = SensorGraphData(
        x=pressure[:, :, None].astype(np.float32),
        mask=np.ones((EXPECTED_STEPS, EXPECTED_PRESSURE_SENSORS, 1), dtype=np.float32),
        timestamps=seconds,
        node_ids=list(pressure_names),
        channel_names=["pressure_head_m"],
        coords=coords,
        edge_index=edge_index,
        edge_weight=edge_weight,
        labels={
            "any_leak_active": (np.sum(leak_rates, axis=1) > 0).astype(np.int8),
            "active_leak_count": np.sum(leak_rates > 0, axis=1).astype(np.int8),
        },
        metadata={
            "dataset": "battledim",
            "evidence_scope": "official_hash_bound_2018_development_only",
            "source": {
                "record": "10.5281/zenodo.4017659",
                "pressure_sha256": PRESSURE_SHA256,
                "leakage_sha256": LEAKAGE_SHA256,
                "network_sha256": NETWORK_SHA256,
                "rights": "CC BY 4.0",
            },
            "graph_provenance": "nominal_epanet_hydraulic_hop:symmetric_4nn_sensor_projection",
            "topology_claim": "g_sense_nominal_hydraulic_prior_not_measured_radio",
            "coordinate_claim": "nominal_epanet_model_xy_not_surveyed_radio_geometry",
            "expected_period_seconds": 300.0,
            "split_strategy": "2018_time_train_before_2018_07_validation_after_no_test",
            "task_event_split": "leak_identity_chronological_split_required_before_windows",
            "sealed_boundary": "2019 outcome files are not opened by this adapter",
            "evaluation_rows_decoded": False,
        },
        split=SplitInfo(
            train=train,
            val=validation,
            test=np.empty(0, dtype=np.int64),
        ),
    )
    sensor_data.fit_normalization(method="q7_robust_symmetric")
    return BattLeDIMData(
        sensors=sensor_data,
        leak_ids=tuple(leak_ids),
        leak_rates=leak_rates.astype(np.float32),
        leak_events=derive_leak_events(leak_ids, leak_rates),
        hydraulic_nodes=nodes,
        hydraulic_links=links,
        hydraulic_coordinates=coordinates,
        sensor_hop_distances=hops,
    )


def load_battledim_auxiliary_data(
    data_root: str | Path | None = None,
) -> BattLeDIMAuxiliaryData:
    """Load hash-bound 2018 demand/flow/level context without opening 2019."""

    download = battledim_root(data_root) / "_downloads"
    tables: list[tuple[list[str], np.ndarray, np.ndarray]] = []
    for name, digest, size, label in (
        (DEMAND_NAME, DEMAND_SHA256, DEMAND_SIZE_BYTES, "BattLeDIM 2018 demand data"),
        (FLOW_NAME, FLOW_SHA256, FLOW_SIZE_BYTES, "BattLeDIM 2018 flow data"),
        (LEVEL_NAME, LEVEL_SHA256, LEVEL_SIZE_BYTES, "BattLeDIM 2018 level data"),
    ):
        tables.append(
            _parse_semicolon_table(
                _verified_text(download / name, sha256=digest, size_bytes=size, label=label)
            )
        )
    (demand_ids, demand_time, demands), (flow_ids, flow_time, flows), (
        level_ids,
        level_time,
        levels,
    ) = tables
    if (
        demands.shape != (EXPECTED_STEPS, EXPECTED_DEMAND_METERS)
        or flows.shape != (EXPECTED_STEPS, EXPECTED_FLOW_METERS)
        or levels.shape != (EXPECTED_STEPS, EXPECTED_LEVEL_METERS)
        or not np.array_equal(demand_time, flow_time)
        or not np.array_equal(demand_time, level_time)
        or demand_time[0] != np.datetime64("2018-01-01T00:00:00", "s")
        or demand_time[-1] != np.datetime64("2018-12-31T23:55:00", "s")
    ):
        raise ValueError("BattLeDIM 2018 auxiliary source dimensions or time roster changed")
    return BattLeDIMAuxiliaryData(
        timestamps=demand_time,
        demand_ids=tuple(demand_ids),
        demands_lph=demands,
        flow_ids=tuple(flow_ids),
        flows_m3h=flows,
        level_ids=tuple(level_ids),
        levels_m=levels,
    )


__all__ = [
    "BattLeDIMAuxiliaryData",
    "BattLeDIMData",
    "HydraulicLink",
    "LeakEvent",
    "battledim_root",
    "derive_leak_events",
    "load_battledim_dataset",
    "load_battledim_auxiliary_data",
    "parse_epanet_network",
    "sensor_knn_graph",
]
