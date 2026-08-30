"""Source-bound, reset-safe WESAD wrist-accelerometer adapter."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
from io import BytesIO, TextIOWrapper
import os
from pathlib import Path, PurePosixPath
import stat
from typing import BinaryIO, Iterable, Iterator
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData, SplitInfo


ARCHIVE_NAME = "WESAD.zip"
ARCHIVE_SHA256 = "5e15d2606adf16d819ba535c1786d92e94bae5ff5392f7ae01fb63f9938fd71c"
ARCHIVE_SIZE_BYTES = 2_249_444_501
SUBJECTS = ("S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17")
SPLIT_SUBJECTS = {
    "train": SUBJECTS[:9],
    "val": SUBJECTS[9:12],
    "test": SUBJECTS[12:],
}
CHANNEL_NAMES = ("acc_x_g", "acc_y_g", "acc_z_g")
NODE_IDS = ("wrist_e4",)
WRIST_SAMPLE_RATES_HZ = {"ACC": 32, "BVP": 64, "EDA": 4, "TEMP": 4}
CHEST_SAMPLE_RATES_HZ = {
    "ACC": 700,
    "ECG": 700,
    "EDA": 700,
    "EMG": 700,
    "Resp": 700,
    "Temp": 700,
}
_E4_MEMBERS = ("ACC.csv", "BVP.csv", "EDA.csv", "TEMP.csv", "info.txt")


def wesad_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "wesad", "WESAD")


def official_e4_members() -> tuple[str, ...]:
    return tuple(f"WESAD/{subject}/{subject}_E4_Data.zip" for subject in SUBJECTS)


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _safe_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = archive.infolist()
    names = [item.filename for item in infos]
    if len(names) != len(set(names)):
        raise ValueError("WESAD archive contains duplicate member names")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError(f"unsafe WESAD archive member: {name}")
    return infos


@contextmanager
def _verified_archive(path: Path) -> Iterator[tuple[zipfile.ZipFile, os.stat_result]]:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("WESAD archive loading requires O_NOFOLLOW")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | nofollow)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("WESAD archive must be a regular file")
        initial_sha256 = _sha256_stream(source)
        if before.st_size != ARCHIVE_SIZE_BYTES or initial_sha256 != ARCHIVE_SHA256:
            raise ValueError("WESAD archive hash or size mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            _safe_members(archive)
            yield archive, before
        source.seek(0)
        final_sha256 = _sha256_stream(source)
        after = os.fstat(source.fileno())
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
        )
        if identity(after) != identity(before) or final_sha256 != initial_sha256:
            raise ValueError("WESAD archive changed while loading")


def _read_wrist_acc(
    inner_archive: bytes, max_rows: int | None
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows_per_subject must be positive")
    with zipfile.ZipFile(BytesIO(inner_archive)) as nested:
        infos = _safe_members(nested)
        available = {item.filename for item in infos}
        missing = sorted(set(_E4_MEMBERS) - available)
        if missing:
            raise ValueError(f"WESAD E4 archive is missing official members: {missing}")
        with nested.open("ACC.csv") as binary:
            with TextIOWrapper(binary, encoding="utf-8", newline="") as text:
                reader = csv.reader(text)
                try:
                    start_row = [float(value) for value in next(reader)]
                    rate_row = [float(value) for value in next(reader)]
                except (StopIteration, ValueError) as exc:
                    raise ValueError("WESAD ACC.csv lacks numeric timestamp/rate rows") from exc
                rows: list[list[float]] = []
                for row in reader:
                    if max_rows is not None and len(rows) >= max_rows:
                        break
                    try:
                        rows.append([float(value) for value in row])
                    except ValueError as exc:
                        raise ValueError("WESAD ACC.csv contains a nonnumeric row") from exc
    values = np.asarray(rows, dtype=np.float64)
    if len(start_row) != 3 or not np.allclose(start_row, start_row[0]):
        raise ValueError("WESAD ACC.csv timestamp header is malformed")
    if len(rate_row) != 3 or not np.allclose(rate_row, 32.0):
        raise ValueError("WESAD ACC.csv sampling-rate header is not 32 Hz")
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError("WESAD ACC.csv has no three-axis samples")
    if not np.all(np.isfinite(values)):
        raise ValueError("WESAD ACC.csv contains nonfinite accelerometer values")
    timestamps = start_row[0] + np.arange(len(values), dtype=np.float64) / 32.0
    metadata = {
        "inner_archive_sha256": hashlib.sha256(inner_archive).hexdigest(),
        "inner_member_count": len(infos),
        "rows_read": len(values),
        "start_unix_seconds": start_row[0],
    }
    return (values / 64.0).astype(np.float32), timestamps, metadata


def _split_name(subject: str) -> str:
    for name, subjects in SPLIT_SUBJECTS.items():
        if subject in subjects:
            return name
    raise ValueError(f"WESAD subject {subject} has no declared split")


def _build_dataset(
    records: Iterable[tuple[str, np.ndarray, np.ndarray, dict[str, object]]],
    *,
    source: dict[str, object],
    evidence_scope: str,
) -> SensorGraphData:
    x_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    split_parts: dict[str, list[np.ndarray]] = {name: [] for name in SPLIT_SUBJECTS}
    groups: list[dict[str, object]] = []
    subject_stats: dict[str, dict[str, object]] = {}
    offset = 0
    for subject, values, timestamps, stats in records:
        if (
            values.ndim != 2
            or values.shape[1] != len(CHANNEL_NAMES)
            or timestamps.shape != (len(values),)
            or not np.all(np.isfinite(values))
            or not np.all(np.isfinite(timestamps))
            or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0))
        ):
            raise ValueError(f"WESAD subject {subject} has invalid ACC arrays")
        split_name = _split_name(subject)
        stop = offset + len(values)
        groups.append(
            {
                "group_id": f"{subject}/wrist_acc",
                "subject": subject,
                "split": split_name,
                "start": offset,
                "stop": stop,
            }
        )
        split_parts[split_name].append(np.arange(offset, stop, dtype=np.int64))
        x_parts.append(values[:, None, :])
        timestamp_parts.append(timestamps)
        subject_stats[subject] = dict(stats)
        offset = stop
    if not x_parts or not split_parts["train"]:
        raise ValueError("WESAD adapter requires at least one training subject")
    split = SplitInfo(
        **{
            name: np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            for name, parts in split_parts.items()
        }
    )
    x = np.concatenate(x_parts)
    data = SensorGraphData(
        x=x,
        mask=np.ones_like(x, dtype=np.float32),
        timestamps=np.concatenate(timestamp_parts),
        node_ids=list(NODE_IDS),
        channel_names=list(CHANNEL_NAMES),
        metadata={
            "dataset": "wesad_wrist_e4_acc_32hz",
            "source_page": "https://ubicomp.eti.uni-siegen.de/home/datasets/icmi18/",
            "citation_doi": "10.1145/3242969.3242985",
            "usage_scope": "research_noncommercial_user_authorized_2026-08-25",
            "source": source,
            "evidence_scope": evidence_scope,
            "official_subjects": list(SUBJECTS),
            "split_subjects": {name: list(values) for name, values in SPLIT_SUBJECTS.items()},
            "split_strategy": "repo_predeclared_subject_disjoint_train9_val3_test3",
            "split_provenance": "not_an_official_wesad_train_val_test_split",
            "selected_view": "raw_wrist_e4_acc_three_axis_one_physical_device",
            "node_construction": "one_physical_wrist_e4_device_not_virtual_radio_topology",
            "channel_units": "g_from_official_raw_units_divided_by_64",
            "sampling_rates_hz": {
                "chest": dict(CHEST_SAMPLE_RATES_HZ),
                "wrist": dict(WRIST_SAMPLE_RATES_HZ),
            },
            "excluded_modalities": {
                "wrist_BVP_EDA_TEMP": "different_sample_rates_not_resampled_in_minimal_view",
                "chest": "700_hz_device_not_joined_to_raw_wrist_view",
                "synchronized_pickle": "avoided_bounded_smoke_whole_subject_deserialization",
                "protocol_labels": "not_aligned_to_raw_E4_view",
            },
            "task_readiness": {
                "masked_reconstruction": True,
                "next_window_forecast": True,
                "stress_or_affect_supervision": False,
                "supervised_limitation": "raw_E4_view_has_no_safely_joined_protocol_labels",
            },
            "group_ranges": groups,
            "sequence_reset_indices": [int(group["start"]) for group in groups],
            "subject_stats": subject_stats,
            "missing_policy": "fail_on_nonfinite_raw_acc_no_imputation",
            "test_payload_opened": bool(split_parts["test"]),
            "expected_period_seconds": 1.0 / 32.0,
        },
        split=split,
    )
    data.fit_normalization(method="q7_robust_symmetric", percentile=99.9, q7_target=0.95)
    return data


def load_wesad_fixture(
    records: Iterable[tuple[str, np.ndarray, np.ndarray]]
) -> SensorGraphData:
    """Load explicit arrays for tests; this path cannot issue official evidence."""

    prepared = [
        (subject, values.astype(np.float32), timestamps.astype(np.float64), {"rows_read": len(values)})
        for subject, values, timestamps in records
    ]
    return _build_dataset(
        prepared,
        source={"kind": "explicit_fixture_arrays"},
        evidence_scope="in_memory_unbound_fixture",
    )


def load_wesad_archive(
    archive_path: str | Path,
    *,
    max_rows_per_subject: int | None = None,
    include_splits: tuple[str, ...] = ("train", "val"),
    allow_test: bool = False,
) -> SensorGraphData:
    """Load bounded wrist ACC from the pinned archive; test is opt-in and guarded."""

    unknown = set(include_splits) - set(SPLIT_SUBJECTS)
    if unknown or "train" not in include_splits:
        raise ValueError("include_splits must contain train and only declared split names")
    if "test" in include_splits and not allow_test:
        raise ValueError("opening WESAD test payload requires allow_test=True")
    path = Path(archive_path)
    records: list[tuple[str, np.ndarray, np.ndarray, dict[str, object]]] = []
    opened: list[str] = []
    with _verified_archive(path) as (archive, archive_stat):
        available = set(archive.namelist())
        expected = set(official_e4_members())
        expected.update(f"WESAD/{subject}/{subject}.pkl" for subject in SUBJECTS)
        expected.update(f"WESAD/{subject}/{subject}_readme.txt" for subject in SUBJECTS)
        missing = sorted(expected - available)
        if missing:
            raise ValueError(f"WESAD archive is missing official subject members: {missing}")
        member_count = len(archive.infolist())
        for subject in SUBJECTS:
            if _split_name(subject) not in include_splits:
                continue
            member = f"WESAD/{subject}/{subject}_E4_Data.zip"
            inner = archive.read(member)
            values, timestamps, stats = _read_wrist_acc(inner, max_rows_per_subject)
            records.append((subject, values, timestamps, stats))
            opened.append(member)
    scope = (
        "official_archive_bound_complete_selected_view"
        if max_rows_per_subject is None
        else "official_archive_bound_row_limited_smoke"
    )
    return _build_dataset(
        records,
        source={
            "kind": "official_wesad_outer_archive",
            "archive": str(path.resolve()),
            "archive_size_bytes": archive_stat.st_size,
            "archive_sha256": ARCHIVE_SHA256,
            "archive_member_count": member_count,
            "opened_members": opened,
            "audited_subject_count": len(SUBJECTS),
        },
        evidence_scope=scope,
    )


def load_wesad_dataset(
    data_root: str | Path | None = None,
    **kwargs: object,
) -> SensorGraphData:
    archive = wesad_root(data_root) / "_downloads" / ARCHIVE_NAME
    return load_wesad_archive(archive, **kwargs)


__all__ = [
    "ARCHIVE_NAME",
    "ARCHIVE_SHA256",
    "ARCHIVE_SIZE_BYTES",
    "CHANNEL_NAMES",
    "NODE_IDS",
    "SPLIT_SUBJECTS",
    "SUBJECTS",
    "load_wesad_archive",
    "load_wesad_dataset",
    "load_wesad_fixture",
    "official_e4_members",
    "wesad_root",
]
