"""Source-bound adapter for the three homogeneous PAMAP2 IMU locations."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import BinaryIO, Iterable, Iterator, TextIO
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData, SplitInfo


ARCHIVE_NAME = "PAMAP2_Dataset.zip"
ARCHIVE_SHA256 = "6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4"
ARCHIVE_SIZE_BYTES = 688_167_640
ARCHIVE_PREFIX = "PAMAP2_Dataset/Protocol"
SUBJECTS = tuple(range(101, 110))
OPTIONAL_SUBJECTS = (101, 105, 106, 108, 109)
SPLIT_SUBJECTS = {
    "train": (101, 102, 103, 104, 105, 106),
    "val": (107,),
    "test": (108, 109),
}
NODE_IDS = ("hand", "chest", "ankle")
CHANNEL_NAMES = (
    "temperature",
    "acc16_x",
    "acc16_y",
    "acc16_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "magnetic_x",
    "magnetic_y",
    "magnetic_z",
)
_BLOCK_STARTS = (3, 20, 37)
_BLOCK_OFFSETS = (0, 1, 2, 3, 7, 8, 9, 10, 11, 12)
NODE_COLUMN_INDICES = tuple(
    tuple(start + offset for offset in _BLOCK_OFFSETS) for start in _BLOCK_STARTS
)
_SELECTED_COLUMNS = (0, 1, *(value for row in NODE_COLUMN_INDICES for value in row))
_SUBJECT_PATTERN = re.compile(r"subject(10[1-9])\.dat")
DOCUMENTATION_MEMBERS = (
    "PAMAP2_Dataset/PerformedActivitiesSummary.pdf",
    "PAMAP2_Dataset/DescriptionOfActivities.pdf",
    "PAMAP2_Dataset/DataCollectionProtocol.pdf",
    "PAMAP2_Dataset/subjectInformation.pdf",
    "PAMAP2_Dataset/readme.pdf",
)


def pamap2_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "pamap2", "PAMAP2")


def official_protocol_members() -> tuple[str, ...]:
    return tuple(f"{ARCHIVE_PREFIX}/subject{subject}.dat" for subject in SUBJECTS)


def official_optional_members() -> tuple[str, ...]:
    return tuple(
        f"PAMAP2_Dataset/Optional/subject{subject}.dat"
        for subject in OPTIONAL_SUBJECTS
    )


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _verified_archive(path: Path) -> Iterator[tuple[zipfile.ZipFile, os.stat_result]]:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("PAMAP2 archive loading requires O_NOFOLLOW")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | nofollow)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("PAMAP2 archive must be a regular file")
        initial_sha256 = _sha256_stream(source)
        if before.st_size != ARCHIVE_SIZE_BYTES or initial_sha256 != ARCHIVE_SHA256:
            raise ValueError("PAMAP2 archive hash or size mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("PAMAP2 archive contains duplicate member names")
            for name in names:
                member = PurePosixPath(name)
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError(f"unsafe PAMAP2 archive member: {name}")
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
            raise ValueError("PAMAP2 archive changed while loading")


def _subject_id(name: str) -> int:
    match = _SUBJECT_PATTERN.fullmatch(Path(name).name)
    if match is None:
        raise ValueError(f"unsupported PAMAP2 subject filename: {name}")
    return int(match.group(1))


def _read_selected(
    source: str | Path | BinaryIO | TextIO, max_rows: int | None
) -> np.ndarray:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows_per_subject must be positive")
    values = np.loadtxt(
        source,
        dtype=np.float64,
        usecols=_SELECTED_COLUMNS,
        max_rows=max_rows,
        ndmin=2,
    )
    if values.shape[1] != 2 + len(NODE_IDS) * len(CHANNEL_NAMES):
        raise ValueError("PAMAP2 selected-column matrix has an invalid shape")
    return values


def _split_name(subject: int) -> str:
    for name, subjects in SPLIT_SUBJECTS.items():
        if subject in subjects:
            return name
    raise ValueError(f"PAMAP2 subject {subject} has no declared split")


def _build_dataset(
    records: Iterable[tuple[str, np.ndarray]],
    source: dict[str, object],
    evidence_scope: str,
) -> SensorGraphData:
    x_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    activity_parts: list[np.ndarray] = []
    split_parts: dict[str, list[np.ndarray]] = {name: [] for name in SPLIT_SUBJECTS}
    group_ranges: list[dict[str, object]] = []
    subject_stats: dict[str, dict[str, int]] = {}
    offset = 0
    for name, selected in records:
        subject = _subject_id(name)
        timestamps = selected[:, 0]
        activities = selected[:, 1]
        if (
            not np.all(np.isfinite(timestamps))
            or np.any(np.diff(timestamps) <= 0.0)
            or not np.all(np.isfinite(activities))
            or not np.all(activities == np.rint(activities))
        ):
            raise ValueError(f"PAMAP2 timestamp/activity columns are invalid: {name}")
        raw_sensor = selected[:, 2:].reshape(-1, len(NODE_IDS), len(CHANNEL_NAMES))
        if np.any(np.isinf(raw_sensor)):
            raise ValueError(f"PAMAP2 sensor values contain infinity: {name}")
        kept_rows = np.flatnonzero(activities != 0)
        if not len(kept_rows):
            raise ValueError(f"PAMAP2 subject has no labeled Protocol rows: {name}")
        sensor = raw_sensor[kept_rows]
        observed = np.isfinite(sensor)
        kept_timestamps = timestamps[kept_rows]
        kept_activities = activities[kept_rows].astype(np.int64)
        discontinuity = (np.diff(kept_rows) != 1) | (
            ~np.isclose(np.diff(kept_timestamps), 0.01, rtol=0.0, atol=1e-6)
        )
        segment_starts = np.concatenate(([0], np.flatnonzero(discontinuity) + 1))
        segment_stops = np.concatenate((segment_starts[1:], [len(kept_rows)]))
        split_name = _split_name(subject)
        for segment_index, (start, stop) in enumerate(
            zip(segment_starts, segment_stops, strict=True)
        ):
            absolute_start = offset + int(start)
            absolute_stop = offset + int(stop)
            group_ranges.append(
                {
                    "group_id": f"subject{subject}/segment{segment_index}",
                    "subject": subject,
                    "file_name": Path(name).name,
                    "split": split_name,
                    "start": absolute_start,
                    "stop": absolute_stop,
                    "raw_start": int(kept_rows[start]),
                    "raw_stop": int(kept_rows[stop - 1]) + 1,
                }
            )
        absolute_indices = np.arange(offset, offset + len(kept_rows), dtype=np.int64)
        split_parts[split_name].append(absolute_indices)
        x_parts.append(np.where(observed, sensor, 0.0).astype(np.float32))
        mask_parts.append(observed.astype(np.float32))
        timestamp_parts.append(kept_timestamps.astype(np.float64))
        activity_parts.append(kept_activities)
        subject_stats[str(subject)] = {
            "raw_rows_read": int(len(selected)),
            "labeled_rows_kept": int(len(kept_rows)),
            "transient_rows_discarded": int(len(selected) - len(kept_rows)),
            "continuous_segments": int(len(segment_starts)),
        }
        offset += len(kept_rows)
    if not x_parts:
        raise ValueError("no PAMAP2 Protocol subjects were supplied")
    split = SplitInfo(
        **{
            name: np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            for name, parts in split_parts.items()
        }
    )
    data = SensorGraphData(
        x=np.concatenate(x_parts),
        mask=np.concatenate(mask_parts),
        timestamps=np.concatenate(timestamp_parts),
        node_ids=list(NODE_IDS),
        channel_names=list(CHANNEL_NAMES),
        labels={"activity_id": np.concatenate(activity_parts)},
        metadata={
            "dataset": "uci_pamap2_protocol_homogeneous_imu",
            "source_page": "https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring",
            "doi": "10.24432/C5NW2H",
            "license": "CC BY 4.0",
            "source": source,
            "evidence_scope": evidence_scope,
            "source_partition": "official_protocol_only_optional_sessions_excluded",
            "node_construction": "three_native_body_worn_imu_locations",
            "node_column_mapping_1_based": {
                node: [column + 1 for column in columns]
                for node, columns in zip(NODE_IDS, NODE_COLUMN_INDICES, strict=True)
            },
            "excluded_modalities": {
                "heart_rate": "heterogeneous_non_imu_sensor",
                "acc6": "official_readme_recommends_acc16",
                "orientation": "official_readme_marks_orientation_invalid",
            },
            "group_ranges": group_ranges,
            "sequence_reset_indices": [int(group["start"]) for group in group_ranges],
            "split_subjects": {name: list(subjects) for name, subjects in SPLIT_SUBJECTS.items()},
            "split_strategy": "repo_predeclared_subject_disjoint_train101_106_val107_test108_109",
            "split_provenance": "not_an_official_uci_train_val_test_split",
            "subject_stats": subject_stats,
            "missing_policy": "raw_nan_to_numeric_zero_with_separate_observed_mask",
            "transient_policy": "official_activity_id_zero_discarded_and_sequence_reset",
            "expected_period_seconds": 0.01,
        },
        split=split,
    )
    data.fit_normalization(method="q7_robust_symmetric", percentile=99.9, q7_target=0.95)
    return data


def load_pamap2_fixture(
    files: Iterable[str | Path], *, max_rows_per_subject: int | None = None
) -> SensorGraphData:
    """Load explicit fixture files; this path cannot issue official evidence."""

    paths = sorted((Path(path) for path in files), key=lambda path: _subject_id(path.name))
    records = [(path.name, _read_selected(path, max_rows_per_subject)) for path in paths]
    return _build_dataset(
        records,
        {"kind": "explicit_fixture_paths", "files": [str(path) for path in paths]},
        "in_memory_unbound_fixture",
    )


def load_pamap2_archive(
    archive_path: str | Path, *, max_rows_per_subject: int | None = None
) -> SensorGraphData:
    """Read the nine official Protocol subjects directly from the pinned archive."""

    path = Path(archive_path)
    expected = official_protocol_members()
    expected_optional = official_optional_members()
    records: list[tuple[str, np.ndarray]] = []
    with _verified_archive(path) as (archive, archive_stat):
        available = set(archive.namelist())
        missing = sorted(
            set((*expected, *expected_optional, *DOCUMENTATION_MEMBERS)) - available
        )
        if missing:
            raise ValueError(f"PAMAP2 archive is missing official members: {missing}")
        archive_member_count = len(archive.infolist())
        for member in expected:
            with archive.open(member) as source:
                records.append((Path(member).name, _read_selected(source, max_rows_per_subject)))
    scope = (
        "official_archive_bound_complete"
        if max_rows_per_subject is None
        else "official_archive_bound_row_limited_smoke"
    )
    return _build_dataset(
        records,
        {
            "kind": "official_uci_inner_archive",
            "archive": str(path.resolve()),
            "archive_size_bytes": archive_stat.st_size,
            "archive_sha256": ARCHIVE_SHA256,
            "archive_member_count": archive_member_count,
            "data_members": list(expected),
            "optional_members_audited_not_opened": list(expected_optional),
            "documentation_members_audited_not_opened": list(DOCUMENTATION_MEMBERS),
        },
        scope,
    )


def load_pamap2_dataset(
    data_root: str | Path | None = None, *, max_rows_per_subject: int | None = None
) -> SensorGraphData:
    archive = pamap2_root(data_root) / "_downloads" / ARCHIVE_NAME
    return load_pamap2_archive(archive, max_rows_per_subject=max_rows_per_subject)


__all__ = [
    "ARCHIVE_NAME",
    "ARCHIVE_SHA256",
    "ARCHIVE_SIZE_BYTES",
    "CHANNEL_NAMES",
    "DOCUMENTATION_MEMBERS",
    "NODE_COLUMN_INDICES",
    "NODE_IDS",
    "OPTIONAL_SUBJECTS",
    "SPLIT_SUBJECTS",
    "SUBJECTS",
    "load_pamap2_archive",
    "load_pamap2_dataset",
    "load_pamap2_fixture",
    "official_protocol_members",
    "official_optional_members",
    "pamap2_root",
]
