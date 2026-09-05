"""Strict loader for the ChirpBox active-link-monitoring development slice."""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
from pathlib import Path
from typing import Iterable, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import yaml


NODE_COUNT = 21
MATRIX_ORIENTATION = "receiver_by_transmitter"
EXPECTED_HEADER = (
    "utc", "time", "sf", "channel", "tx_power", "payload_len", "min_snr", "max_snr",
    "avg_snr", "min_rssi", "max_rssi", "avg_rssi", "max_hop", "max_hop_id", "max_degree",
    "min_degree", "average_degree", "average_temperature", "symmetry", "node_degree",
    "node_temperature", "node_link", "max_rssi_matrix", "avg_rssi_matrix", "min_rssi_matrix",
    "max_snr_matrix", "avg_snr_matrix", "min_snr_matrix", "symmetry_matrix",
    "weather_temperature", "wind_speed", "wind_deg", "pressure", "humidity",
)


@dataclass(frozen=True)
class ChirpBoxTrace:
    timestamps_utc: np.ndarray
    local_times: tuple[str, ...]
    phases: tuple[str, ...]
    temperatures_c: np.ndarray
    prr_receiver_by_transmitter: np.ndarray
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        steps = len(self.local_times)
        if self.timestamps_utc.shape != (steps,):
            raise ValueError("timestamp shape mismatch")
        if len(self.phases) != steps:
            raise ValueError("phase count mismatch")
        if self.temperatures_c.shape != (steps, NODE_COUNT):
            raise ValueError("temperature shape mismatch")
        if self.prr_receiver_by_transmitter.shape != (steps, NODE_COUNT, NODE_COUNT):
            raise ValueError("PRR shape mismatch")
        if steps and np.any(np.diff(self.timestamps_utc) <= 0):
            raise ValueError("fixed-stratum timestamps must be strictly increasing")

    @property
    def steps(self) -> int:
        return len(self.local_times)

    def transmitter_column(self, step: int, transmitter: int) -> np.ndarray:
        return self.prr_receiver_by_transmitter[step, :, transmitter].copy()


def _hash_path(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_chirpbox_task(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if value.get("schema") != "autorole.chirpbox-active-link-monitoring.v1":
        raise ValueError("unexpected ChirpBox task schema")
    source = value.get("source", {})
    artifact = source.get("file", {})
    if (
        source.get("zenodo_record") != 5519683
        or source.get("license") != "CC-BY-4.0"
        or artifact.get("bytes") != 541_073_994
        or artifact.get("upstream_md5") != "4b70b72ce2dcbb9051bd98432abacffe"
        or artifact.get("local_sha256")
        != "d9545f49179c9bef8c6aee4dae90a32ee6af9e90da2c550039366873c25f479a"
    ):
        raise ValueError("ChirpBox source identity changed")
    published = source.get("published_collection", {})
    if (
        published.get("nodes") != NODE_COUNT
        or published.get("probe_packets_per_transmitter") != 20
        or published.get("payload_bytes") != 8
    ):
        raise ValueError("ChirpBox published collection semantics changed")
    stratum = value.get("stratum", {})
    if stratum != {
        "spreading_factor": 7,
        "channel_khz": 480000,
        "tx_power_dbm": 0,
        "payload_bytes": 8,
        "rationale": "publication_analyzes_connectivity_and_temperature_at_this_fixed_phy",
    }:
        raise ValueError("ChirpBox fixed PHY stratum changed")
    task = value.get("task", {})
    if (
        task.get("report_budget_k") != 4
        or task.get("work", {}).get("tx_probe_packets_per_selected_source") != 20
        or task.get("work", {}).get("receiver_windows_per_probe") != 20
    ):
        raise ValueError("ChirpBox measured action boundary changed")
    _ranges(value, tuple(value.get("first_profile", {}).get("open_ranges", ())))
    return value


def _ranges(config: Mapping[str, object], names: Iterable[str]) -> dict[str, tuple[str, str]]:
    split = config.get("split")
    if not isinstance(split, Mapping):
        raise ValueError("missing ChirpBox split")
    names = tuple(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("range names must be nonempty and unique")
    result: dict[str, tuple[str, str]] = {}
    previous_stop: str | None = None
    for name in names:
        row = split.get(name)
        if not isinstance(row, Mapping):
            raise ValueError(f"missing ChirpBox range: {name}")
        start, stop = row.get("start"), row.get("stop")
        if not isinstance(start, str) or not isinstance(stop, str) or not start < stop:
            raise ValueError(f"invalid ChirpBox range: {name}")
        if previous_stop is not None and start < previous_stop:
            raise ValueError("ChirpBox ranges overlap or are out of order")
        result[name] = (start, stop)
        previous_stop = stop
    return result


def _inside_ranges(local_time: str, ranges: Mapping[str, tuple[str, str]]) -> str | None:
    for name, (start, stop) in ranges.items():
        if start <= local_time < stop:
            return name
    return None


def _literal_vector(text: str, *, label: str) -> np.ndarray:
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"invalid {label} literal") from error
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (NODE_COUNT,) or not np.all(np.isfinite(array)):
        raise ValueError(f"invalid {label} shape or values")
    return array


def _literal_prr(text: str) -> np.ndarray:
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError) as error:
        raise ValueError("invalid node_link literal") from error
    if not isinstance(value, list) or len(value) != NODE_COUNT:
        raise ValueError("node_link must contain 21 receiver rows")
    matrix = np.empty((NODE_COUNT, NODE_COUNT), dtype=np.float64)
    for receiver, row in enumerate(value):
        if not isinstance(row, list) or len(row) != NODE_COUNT:
            raise ValueError("node_link must be a 21 by 21 matrix")
        for transmitter, item in enumerate(row):
            if isinstance(item, str) and item == "null":
                matrix[receiver, transmitter] = np.nan
            else:
                matrix[receiver, transmitter] = float(item) / 100.0
    finite = matrix[np.isfinite(matrix)]
    if finite.size == 0 or np.any((finite < 0.0) | (finite > 1.0)):
        raise ValueError("node_link PRR values must lie in [0,1]")
    return matrix


def _utc_matches(local_time: str, utc: int) -> bool:
    local = datetime.strptime(local_time, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=ZoneInfo("Asia/Shanghai")
    )
    return int(local.timestamp()) == utc


def load_chirpbox_trace(
    data_root: Path,
    config: Mapping[str, object],
    *,
    range_names: tuple[str, ...] = ("fit", "mechanism_select"),
) -> ChirpBoxTrace:
    allowed = tuple(config.get("first_profile", {}).get("open_ranges", ()))
    if any(name not in allowed for name in range_names):
        raise ValueError("first profile cannot open a later ChirpBox range")
    ranges = _ranges(config, range_names)
    artifact = config["source"]["file"]
    path = (data_root / "chirpbox_outdoor_lora" / str(artifact["destination"])).resolve()
    expected_root = (data_root / "chirpbox_outdoor_lora").resolve()
    try:
        path.relative_to(expected_root)
    except ValueError as error:
        raise ValueError("ChirpBox path escapes its dataset root") from error
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(artifact["bytes"]):
        raise ValueError("ChirpBox file size mismatch")
    if _hash_path(path, "md5") != artifact["upstream_md5"]:
        raise ValueError("ChirpBox upstream MD5 mismatch")
    if _hash_path(path, "sha256") != artifact["local_sha256"]:
        raise ValueError("ChirpBox local SHA-256 mismatch")

    stratum = config["stratum"]
    timestamps: list[int] = []
    local_times: list[str] = []
    phases: list[str] = []
    temperatures: list[np.ndarray] = []
    matrices: list[np.ndarray] = []
    source_rows = stratum_rows = 0
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != EXPECTED_HEADER:
            raise ValueError("unexpected ChirpBox CSV header")
        for row in reader:
            source_rows += 1
            if (
                int(row["sf"]) != int(stratum["spreading_factor"])
                or int(row["channel"]) != int(stratum["channel_khz"])
                or int(row["tx_power"]) != int(stratum["tx_power_dbm"])
                or int(row["payload_len"]) != int(stratum["payload_bytes"])
            ):
                continue
            stratum_rows += 1
            phase = _inside_ranges(row["time"], ranges)
            if phase is None:
                continue
            utc = int(row["utc"])
            if not _utc_matches(row["time"], utc):
                raise ValueError("ChirpBox local time and UTC disagree")
            timestamps.append(utc)
            local_times.append(row["time"])
            phases.append(phase)
            temperatures.append(_literal_vector(row["node_temperature"], label="node_temperature"))
            matrices.append(_literal_prr(row["node_link"]))
    if not timestamps:
        raise ValueError("no rows in the requested ChirpBox ranges")
    return ChirpBoxTrace(
        timestamps_utc=np.asarray(timestamps, dtype=np.int64),
        local_times=tuple(local_times),
        phases=tuple(phases),
        temperatures_c=np.stack(temperatures),
        prr_receiver_by_transmitter=np.stack(matrices),
        metadata={
            "source_rows": source_rows,
            "fixed_stratum_rows": stratum_rows,
            "selected_rows": len(timestamps),
            "ranges": tuple(range_names),
            "matrix_orientation": MATRIX_ORIENTATION,
            "file_sha256": artifact["local_sha256"],
        },
    )


__all__ = [
    "ChirpBoxTrace",
    "EXPECTED_HEADER",
    "MATRIX_ORIENTATION",
    "NODE_COUNT",
    "load_chirpbox_task",
    "load_chirpbox_trace",
]
