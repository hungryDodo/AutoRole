"""UCI hydraulic-system pressure-sensor adapter with group-safe cycle splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from autorole.data.fire_splits import binary_group_split
from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData


PRESSURE_SENSORS = ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6")
PROFILE_COLUMNS = (
    "cooler_condition",
    "valve_condition",
    "pump_leakage",
    "accumulator_pressure",
    "stable_flag",
)


def hydraulic_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "uci_hydraulic")


def discover_hydraulic_files(data_root: str | Path | None = None) -> dict[str, Path]:
    root = hydraulic_root(data_root)
    candidates = (root / "raw", root)
    for candidate in candidates:
        files = {name: candidate / f"{name}.txt" for name in PRESSURE_SENSORS}
        files["profile"] = candidate / "profile.txt"
        if all(path.is_file() for path in files.values()):
            return files
    raise FileNotFoundError(f"UCI hydraulic raw sensor files were not found under {root}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_archive(root: Path, expected_sha256: str | None) -> dict[str, object]:
    manifest_path = root / "download_manifest.json"
    archive = root / "_downloads/condition_monitoring_hydraulic.zip"
    if expected_sha256 is not None:
        if not archive.is_file():
            raise FileNotFoundError(archive)
        actual = _sha256(archive)
        if actual != expected_sha256:
            raise ValueError(f"UCI hydraulic archive hash mismatch: {actual}")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    return {
        "archive": str(archive) if archive.is_file() else None,
        "archive_sha256": expected_sha256,
        "download_manifest": str(manifest_path) if manifest else None,
    }


def _profile_runs(profile: np.ndarray) -> list[int]:
    changes = np.r_[True, np.any(profile[1:] != profile[:-1], axis=1)]
    run_number = np.cumsum(changes) - 1
    return [int(number) for number in run_number]


def _downsample_sensor(path: Path, cycles: int, steps_per_cycle: int) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float32, max_rows=cycles)
    if values.ndim != 2 or values.shape[0] != cycles:
        raise ValueError(f"malformed hydraulic sensor matrix: {path}")
    samples = int(values.shape[1])
    if samples % steps_per_cycle:
        raise ValueError(
            f"{path.name} has {samples} samples/cycle, not divisible by {steps_per_cycle}"
        )
    width = samples // steps_per_cycle
    return values.reshape(cycles, steps_per_cycle, width).mean(axis=-1)


def load_uci_hydraulic_dataset(
    data_root: str | Path | None = None,
    *,
    max_cycles: int | None = None,
    steps_per_cycle: int = 60,
    expected_archive_sha256: str | None = None,
) -> SensorGraphData:
    """Load six native pressure sensors as homogeneous nodes.

    Each 60-second operating cycle is reset-safe and never split across train/val/test.
    The virtual communication graph remains absent until the experiment supplies one.
    """

    if steps_per_cycle <= 1:
        raise ValueError("steps_per_cycle must be greater than one")
    files = discover_hydraulic_files(data_root)
    root = hydraulic_root(data_root)
    source = _verify_archive(root, expected_archive_sha256)
    profile = np.loadtxt(files["profile"], dtype=np.int64)
    if profile.ndim != 2 or profile.shape[1] != len(PROFILE_COLUMNS):
        raise ValueError("hydraulic profile.txt must have five columns")
    cycles = len(profile)
    if max_cycles is not None:
        if max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        cycles = min(cycles, int(max_cycles))
        profile = profile[:cycles]
    sensor_series = [
        _downsample_sensor(files[name], cycles, steps_per_cycle)
        for name in PRESSURE_SENSORS
    ]
    # [cycle, second, node, channel=1]
    x = np.stack(sensor_series, axis=2).reshape(
        cycles * steps_per_cycle, len(PRESSURE_SENSORS), 1
    )
    mask = np.ones_like(x, dtype=np.float32)
    cycle_runs = _profile_runs(profile)
    groups_by_time = np.repeat(cycle_runs, steps_per_cycle).tolist()
    event_by_cycle = profile[:, 2] > 0
    event = np.repeat(event_by_cycle, steps_per_cycle)
    split, split_groups, split_strategy = binary_group_split(groups_by_time, event)
    event_nodes = np.repeat(event[:, None], len(PRESSURE_SENSORS), axis=1).astype(np.int64)
    labels = {
        "event": event_nodes,
        **{
            name: np.repeat(profile[:, column], steps_per_cycle)
            for column, name in enumerate(PROFILE_COLUMNS)
        },
    }
    return SensorGraphData(
        x=x.astype(np.float32),
        mask=mask,
        timestamps=np.arange(len(x), dtype=np.int64),
        node_ids=list(PRESSURE_SENSORS),
        channel_names=["pressure_bar"],
        coords=None,
        edge_index=None,
        labels=labels,
        metadata={
            "dataset": "uci_hydraulic_pressure",
            "source_page": "https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems",
            "license": "CC BY 4.0",
            "source": source,
            "node_construction": "native_homogeneous_pressure_sensors",
            "original_sampling_hz": 100,
            "downsample": f"block_mean_to_{steps_per_cycle}_steps_per_60s_cycle",
            "expected_period_seconds": 60.0 / steps_per_cycle,
            "sequence_reset_indices": list(range(0, len(x), steps_per_cycle)),
            "groups_by_time": groups_by_time,
            "group_id_schema": "zero_based_contiguous_profile_run",
            "split_groups": split_groups,
            "split_strategy": split_strategy,
            "label_provenance": "profile.txt:pump_leakage>0",
            "coordinate_provenance": "absent",
            "physical_topology_provenance": "absent",
            "topology_claim": "virtual_graphs_are_communication_stress_tests_not_physical_geometry",
        },
        split=split,
    )


__all__ = [
    "PRESSURE_SENSORS",
    "discover_hydraulic_files",
    "hydraulic_root",
    "load_uci_hydraulic_dataset",
]
