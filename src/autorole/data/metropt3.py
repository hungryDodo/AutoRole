"""UCI MetroPT-3 single-APU time-series adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData, SplitInfo, validated_split_info


ARCHIVE_NAME = "metropt_3_dataset.zip"
CSV_MEMBER = "MetroPT3(AirCompressor).csv"
CHANNELS = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)
FAILURE_INTERVALS = (
    (1, "2020-04-18 00:00:00", "2020-04-18 23:59:00", "air_leak_high_stress"),
    (2, "2020-05-29 23:30:00", "2020-05-30 06:00:00", "air_leak_high_stress"),
    (3, "2020-06-05 10:00:00", "2020-06-07 14:30:00", "air_leak_high_stress"),
    (4, "2020-07-15 14:30:00", "2020-07-15 19:00:00", "air_leak_high_stress"),
)
TRAIN_END = np.datetime64("2020-03-01T00:00:00", "ns")
VALIDATION_END = np.datetime64("2020-05-01T00:00:00", "ns")


def metropt3_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "metropt3")


def discover_metropt3_archive(data_root: str | Path | None = None) -> Path:
    root = metropt3_root(data_root)
    candidates = (root / "_downloads" / ARCHIVE_NAME, root / ARCHIVE_NAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{ARCHIVE_NAME} was not found under {root}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_provenance(root: Path, archive: Path, archive_sha256: str) -> dict:
    manifest_path = root / "download_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    return {
        "archive": str(archive),
        "archive_sha256": archive_sha256,
        "archive_member": CSV_MEMBER,
        "download_manifest": str(manifest_path) if manifest is not None else None,
        "retention": "verified_official_zip_read_directly_no_extracted_csv_duplicate",
    }


def _read_frame(archive: Path, max_rows: int | None) -> pd.DataFrame:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive")
    with zipfile.ZipFile(archive) as bundle:
        if CSV_MEMBER not in bundle.namelist():
            raise ValueError(f"MetroPT-3 archive is missing {CSV_MEMBER}")
        with bundle.open(CSV_MEMBER) as source:
            return pd.read_csv(
                source,
                usecols=["timestamp", *CHANNELS],
                nrows=max_rows,
                low_memory=False,
            )


def _time_split(timestamps: np.ndarray) -> tuple[SplitInfo, np.ndarray]:
    train = np.flatnonzero(timestamps < TRAIN_END).astype(np.int64)
    val = np.flatnonzero(
        (timestamps >= TRAIN_END) & (timestamps < VALIDATION_END)
    ).astype(np.int64)
    test = np.flatnonzero(timestamps >= VALIDATION_END).astype(np.int64)
    split = validated_split_info(SplitInfo(train=train, val=val, test=test), len(timestamps))
    if min(len(split.train), len(split.val), len(split.test)) == 0:
        raise ValueError(
            "MetroPT-3 preprocessing requires rows spanning train, validation, and test; "
            "do not use a prefix-only max_rows smoke"
        )
    assignment = np.full(len(timestamps), -1, dtype=np.int8)
    for split_id, name in enumerate(("train", "val", "test")):
        assignment[getattr(split, name)] = split_id
    if np.any(assignment < 0):
        raise ValueError("MetroPT-3 split does not cover every timestamp")
    return split, assignment


def _failure_labels(timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    failure_id = np.zeros(len(timestamps), dtype=np.int8)
    for identifier, start, stop, _ in FAILURE_INTERVALS:
        selected = (
            (timestamps >= np.datetime64(start, "ns"))
            & (timestamps <= np.datetime64(stop, "ns"))
        )
        if np.any(failure_id[selected]):
            raise ValueError("MetroPT-3 published failure intervals overlap")
        failure_id[selected] = int(identifier)
    event = (failure_id > 0).astype(np.int8)[:, None]
    return event, failure_id


def _sequence_resets(timestamps: np.ndarray, assignment: np.ndarray) -> list[int]:
    time_ns = timestamps.astype("datetime64[ns]").astype(np.int64)
    deltas = np.diff(time_ns) / 1_000_000_000.0
    if np.any(deltas <= 0):
        raise ValueError("MetroPT-3 timestamps must be strictly increasing")
    reset = np.r_[
        True,
        (deltas > 15.0) | (assignment[1:] != assignment[:-1]),
    ]
    return np.flatnonzero(reset).astype(int).tolist()


def _split_segment_ids(
    resets: list[int], assignment: np.ndarray
) -> dict[str, list[str]]:
    reset_set = set(resets)
    split_changes = (np.flatnonzero(assignment[1:] != assignment[:-1]) + 1).tolist()
    if not set(split_changes) <= reset_set:
        raise ValueError("MetroPT-3 sequence group crosses a split boundary")
    result = {"train": [], "val": [], "test": []}
    names = ("train", "val", "test")
    for segment, start in enumerate(resets):
        result[names[int(assignment[start])]].append(f"segment_{segment:06d}")
    return result


def load_metropt3_dataset(
    data_root: str | Path | None = None,
    *,
    max_rows: int | None = None,
    expected_archive_sha256: str | None = None,
) -> SensorGraphData:
    """Load one physical APU device with fifteen local channels.

    Channels are not promoted to physical agents. Optional multi-agent experiments
    must derive explicitly synthetic causal views after this source artifact exists.
    """

    root = metropt3_root(data_root)
    archive = discover_metropt3_archive(data_root)
    archive_sha256 = _sha256(archive)
    if expected_archive_sha256 and archive_sha256 != expected_archive_sha256:
        raise ValueError(f"MetroPT-3 archive SHA-256 mismatch: {archive_sha256}")
    frame = _read_frame(archive, max_rows)
    parsed_time = pd.to_datetime(frame["timestamp"], errors="coerce")
    if parsed_time.isna().any():
        raise ValueError("MetroPT-3 contains an unparseable timestamp")
    timestamps = parsed_time.to_numpy(dtype="datetime64[ns]")
    split, assignment = _time_split(timestamps)

    numeric = frame.loc[:, CHANNELS].apply(pd.to_numeric, errors="coerce")
    raw = numeric.to_numpy(dtype=np.float32)
    finite = np.isfinite(raw)
    x = np.where(finite, raw, 0.0).astype(np.float32)[:, None, :]
    mask = finite.astype(np.float32)[:, None, :]
    event, failure_id = _failure_labels(timestamps)
    resets = _sequence_resets(timestamps, assignment)
    split_segments = _split_segment_ids(resets, assignment)
    time_ns = timestamps.astype(np.int64)
    observed_period = float(np.median(np.diff(time_ns)) / 1_000_000_000.0)
    split_counts = {
        name: {
            "steps": int(len(getattr(split, name))),
            "reported_failure_steps": int(event[getattr(split, name)].sum()),
        }
        for name in ("train", "val", "test")
    }
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=timestamps,
        node_ids=["MetroPT3_APU"],
        channel_names=list(CHANNELS),
        coords=None,
        edge_index=None,
        labels={"event": event, "failure_id": failure_id},
        metadata={
            "dataset": "uci_metropt3_apu",
            "source_page": "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset",
            "doi": "10.24432/C5VW3R",
            "license": "CC BY 4.0",
            "source": _source_provenance(root, archive, archive_sha256),
            "node_construction": "one_physical_apu_device_with_fifteen_local_channels",
            "channel_semantics": "seven_analogue_and_eight_digital_apu_signals",
            "source_nominal_sampling_hz": 0.1,
            "observed_median_period_seconds": observed_period,
            "expected_period_seconds": 10.0,
            "sequence_reset_indices": resets,
            "sequence_segment_count": int(len(resets)),
            "group_id_source": "contiguous_timestamp_runs_cut_at_gaps_and_split_boundaries",
            "split_groups": split_segments,
            "split_protocol": "february_train_march_april_validation_may_onward_test",
            "split_recommendation_relation": "preserves_uci_first_month_training_recommendation",
            "split_counts": split_counts,
            "normalization_fit_split": "train_only_february",
            "missingness_provenance": (
                "mask_from_nonfinite_or_unparseable_source_csv_values;"
                "uci_source_page_reports_no_missing_values"
            ),
            "missing_count_by_channel": {
                name: int((~finite[:, index]).sum())
                for index, name in enumerate(CHANNELS)
            },
            "label_provenance": "uci_dataset_791_published_company_failure_report_intervals",
            "failure_intervals": [
                {"id": identifier, "start": start, "stop": stop, "kind": kind}
                for identifier, start, stop, kind in FAILURE_INTERVALS
            ],
            "failure_label_claim_scope": (
                "reported_interval_indicator_not_exhaustive_sample_level_ground_truth;"
                "publisher_local_timezone_unspecified;inclusive_interval_endpoints"
            ),
            "task_scope": "anomaly_detection_prediction_and_masked_completion_not_vibration",
            "coordinate_provenance": "absent_single_apu_device",
            "physical_topology_provenance": "absent_single_apu_device",
            "topology_claim": (
                "optional_causal_virtual_views_and_connected_policy_graph_are_not_"
                "physical_nodes_or_topology"
            ),
        },
        split=split,
    )
    data.fit_normalization()
    return data


__all__ = [
    "ARCHIVE_NAME",
    "CHANNELS",
    "CSV_MEMBER",
    "FAILURE_INTERVALS",
    "discover_metropt3_archive",
    "load_metropt3_dataset",
    "metropt3_root",
]
