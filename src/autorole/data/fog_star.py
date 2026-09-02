"""Source-bound development view of the FoG-STAR wearable dataset."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import stat
from typing import BinaryIO, Iterator, TextIO

import numpy as np


SOURCE_SHA256 = "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477"
SOURCE_BYTES = 119_629_580
EXPECTED_ROWS = 329_027
SAMPLE_RATE_HZ = 60
NODE_NAMES = ("ankleL", "ankleR", "back", "wrist")
CHANNEL_NAMES = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
FIT_SUBJECTS = (3, 8, 17, 9, 12, 22, 19, 1, 4, 6, 18)
TUNE_SUBJECTS = (7, 16, 10, 13, 14)
TEST_SUBJECTS = (21, 15, 20, 5, 11, 2)
DEVELOPMENT_SUBJECTS = frozenset(FIT_SUBJECTS + TUNE_SUBJECTS)
ALL_SUBJECTS = frozenset(range(1, 23))
HEADER = (
    "timestamp",
    *(f"{node}_{channel}" for node in NODE_NAMES for channel in CHANNEL_NAMES),
    "activity", "fog", "fog_severity", "subjectID", "sessionID", "taskID",
)
MAX_CONTIGUOUS_GAP_SECONDS = 1.5 / SAMPLE_RATE_HZ


@dataclass(frozen=True)
class FogStarData:
    values: np.ndarray
    timestamps: np.ndarray
    activities: np.ndarray
    fog: np.ndarray
    severity: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    tasks: np.ndarray
    splits: np.ndarray
    segment_ids: np.ndarray
    segment_steps: np.ndarray
    source_rows: int
    skipped_test_rows: int
    seen_subjects: tuple[int, ...]


def fog_star_root(data_root: str | Path) -> Path:
    return Path(data_root) / "fog_star"


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def verified_source(path: Path) -> Iterator[BinaryIO]:
    flags = os.O_RDONLY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("FoG-STAR source must be a regular file")
        digest = _sha256_stream(source)
        if before.st_size != SOURCE_BYTES or digest != SOURCE_SHA256:
            raise ValueError("FoG-STAR source identity mismatch")
        source.seek(0)
        yield source
        after = os.fstat(source.fileno())
        source.seek(0)
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or _sha256_stream(source) != digest
        ):
            raise RuntimeError("FoG-STAR source changed while it was open")


def _integer(value: str, name: str) -> int:
    try:
        number = float(value)
        integer = int(number)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"FoG-STAR {name} is not an integer") from exc
    if not np.isfinite(number) or number != integer:
        raise ValueError(f"FoG-STAR {name} is not an integer")
    return integer


def _severity(value: str, fog: int) -> int:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError("FoG-STAR severity is invalid") from exc
    if not np.isfinite(number):
        if fog == 0:
            return 0
        raise ValueError("FoG-STAR active FoG severity is missing")
    result = int(number)
    if number != result or result not in (0, 1, 2, 3):
        raise ValueError("FoG-STAR severity is outside 0..3")
    if (fog == 0 and result != 0) or (fog == 1 and result == 0):
        raise ValueError("FoG-STAR severity and FoG label disagree")
    return result


def _parse_subject_csv(
    source: TextIO, *, decoded_subjects: frozenset[int],
    split_by_subject: dict[int, int], expected_rows: int = EXPECTED_ROWS,
    require_full_subject_roster: bool = True,
) -> FogStarData:
    """Parse one frozen subject scope, skipping every other outcome before decoding."""
    if decoded_subjects != frozenset(split_by_subject) or not decoded_subjects:
        raise ValueError("FoG-STAR decoded subject scope is invalid")
    reader = csv.reader(source)
    try:
        header = tuple(next(reader))
    except StopIteration as exc:
        raise ValueError("FoG-STAR source is empty") from exc
    if header != HEADER:
        raise ValueError("FoG-STAR header changed")

    values = np.empty((expected_rows, len(NODE_NAMES), len(CHANNEL_NAMES)), dtype=np.float32)
    timestamps = np.empty(expected_rows, dtype=np.float64)
    activities = np.empty(expected_rows, dtype=np.int8)
    fog_values = np.empty(expected_rows, dtype=np.int8)
    severity_values = np.empty(expected_rows, dtype=np.int8)
    subjects = np.empty(expected_rows, dtype=np.int16)
    sessions = np.empty(expected_rows, dtype=np.int16)
    tasks = np.empty(expected_rows, dtype=np.int8)
    splits = np.empty(expected_rows, dtype=np.int8)
    segment_ids = np.empty(expected_rows, dtype=np.int32)
    segment_steps = np.empty(expected_rows, dtype=np.int32)

    selected = 0
    source_rows = 0
    skipped_test_rows = 0
    seen_subjects: set[int] = set()
    prior_raw_index = -2
    prior_key: tuple[int, int, int] | None = None
    prior_timestamp = -np.inf
    segment = -1
    segment_step = 0
    for raw_index, row in enumerate(reader):
        source_rows += 1
        if len(row) != len(HEADER):
            raise ValueError(f"FoG-STAR row {raw_index + 2} has {len(row)} columns")
        subject = _integer(row[28], "subjectID")
        if subject not in ALL_SUBJECTS:
            raise ValueError("FoG-STAR subject roster changed")
        seen_subjects.add(subject)
        if subject not in decoded_subjects:
            skipped_test_rows += int(subject in TEST_SUBJECTS)
            continue

        timestamp = float(row[0])
        sensor_values = np.asarray([float(value) for value in row[1:25]], dtype=np.float32)
        activity = _integer(row[25], "activity")
        fog = _integer(row[26], "fog")
        session = _integer(row[29], "sessionID")
        task = _integer(row[30], "taskID")
        # The record README documents activities 1..7, while the author notebook
        # explicitly drops ``activity == 0`` before activity-specific analyses.
        # Preserve that native unannotated state for the FoG task instead of
        # silently dropping otherwise valid sensor/label rows.
        if not np.isfinite(timestamp) or activity not in range(0, 8) or fog not in (0, 1):
            raise ValueError("FoG-STAR timestamp or label is invalid")
        if session < 1 or task not in range(1, 8):
            raise ValueError("FoG-STAR session or task is invalid")
        current_key = (subject, session, task)
        contiguous = (
            raw_index == prior_raw_index + 1
            and current_key == prior_key
            and 0.0 < timestamp - prior_timestamp <= MAX_CONTIGUOUS_GAP_SECONDS
        )
        if not contiguous:
            segment += 1
            segment_step = 0
        values[selected] = sensor_values.reshape(len(NODE_NAMES), len(CHANNEL_NAMES))
        timestamps[selected] = timestamp
        activities[selected] = activity
        fog_values[selected] = fog
        severity_values[selected] = _severity(row[27], fog)
        subjects[selected] = subject
        sessions[selected] = session
        tasks[selected] = task
        splits[selected] = split_by_subject[subject]
        segment_ids[selected] = segment
        segment_steps[selected] = segment_step
        selected += 1
        segment_step += 1
        prior_raw_index = raw_index
        prior_key = current_key
        prior_timestamp = timestamp

    if source_rows != expected_rows:
        raise ValueError(f"FoG-STAR row count changed: {source_rows} != {expected_rows}")
    if require_full_subject_roster and seen_subjects != ALL_SUBJECTS:
        raise ValueError("FoG-STAR full subject roster changed")
    return FogStarData(
        values=values[:selected], timestamps=timestamps[:selected],
        activities=activities[:selected], fog=fog_values[:selected],
        severity=severity_values[:selected], subjects=subjects[:selected],
        sessions=sessions[:selected], tasks=tasks[:selected], splits=splits[:selected],
        segment_ids=segment_ids[:selected], segment_steps=segment_steps[:selected],
        source_rows=source_rows, skipped_test_rows=skipped_test_rows,
        seen_subjects=tuple(sorted(seen_subjects)),
    )


def parse_development_csv(
    source: TextIO, *, expected_rows: int = EXPECTED_ROWS,
    require_full_subject_roster: bool = True,
) -> FogStarData:
    """Parse fit/tune rows while skipping test outcomes before numeric decoding."""

    split = {subject: 0 for subject in FIT_SUBJECTS}
    split.update({subject: 1 for subject in TUNE_SUBJECTS})
    return _parse_subject_csv(
        source, decoded_subjects=DEVELOPMENT_SUBJECTS, split_by_subject=split,
        expected_rows=expected_rows, require_full_subject_roster=require_full_subject_roster,
    )


def parse_fit_csv(
    source: TextIO, *, expected_rows: int = EXPECTED_ROWS,
    require_full_subject_roster: bool = True,
) -> FogStarData:
    """Decode only fit subjects while skipping tune and test outcomes."""

    return _parse_subject_csv(
        source, decoded_subjects=frozenset(FIT_SUBJECTS),
        split_by_subject={subject: 0 for subject in FIT_SUBJECTS},
        expected_rows=expected_rows, require_full_subject_roster=require_full_subject_roster,
    )


def parse_frozen_test_csv(
    source: TextIO, *, expected_rows: int = EXPECTED_ROWS,
    require_full_subject_roster: bool = True,
) -> FogStarData:
    """Decode only the frozen test subjects, skipping development outcomes first."""

    return _parse_subject_csv(
        source, decoded_subjects=frozenset(TEST_SUBJECTS),
        split_by_subject={subject: 2 for subject in TEST_SUBJECTS},
        expected_rows=expected_rows, require_full_subject_roster=require_full_subject_roster,
    )


def load_fog_star_development(source_path: str | Path) -> FogStarData:
    with verified_source(Path(source_path)) as binary:
        text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        try:
            return parse_development_csv(text)
        finally:
            text.detach()


def load_fog_star_fit(source_path: str | Path) -> FogStarData:
    with verified_source(Path(source_path)) as binary:
        text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        try:
            return parse_fit_csv(text)
        finally:
            text.detach()


def load_fog_star_frozen_test(source_path: str | Path) -> FogStarData:
    """Decode the outcome-frozen test scope under a caller-enforced one-shot policy."""

    with verified_source(Path(source_path)) as binary:
        text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        try:
            return parse_frozen_test_csv(text)
        finally:
            text.detach()


def _event_count(labels: np.ndarray, segment_ids: np.ndarray) -> int:
    prior = np.concatenate((np.asarray([0], dtype=labels.dtype), labels[:-1]))
    new_segment = np.concatenate((np.asarray([True]), segment_ids[1:] != segment_ids[:-1]))
    return int(np.count_nonzero((labels == 1) & ((prior == 0) | new_segment)))


def _longest_missing_run(available: np.ndarray, segments: np.ndarray) -> int:
    longest = current = 0
    prior_segment = -1
    for present, segment in zip(available.tolist(), segments.tolist(), strict=True):
        if segment != prior_segment:
            current = 0
        current = 0 if present else current + 1
        longest = max(longest, current)
        prior_segment = segment
    return longest


def profile_fog_star_development(data: FogStarData) -> dict[str, object]:
    rows = []
    for split_id, split_name, roster in (
        (0, "fit", FIT_SUBJECTS), (1, "tune", TUNE_SUBJECTS),
    ):
        chosen = data.splits == split_id
        rows.append({
            "split": split_name,
            "subjects": list(roster),
            "rows": int(np.count_nonzero(chosen)),
            "segments": int(len(np.unique(data.segment_ids[chosen]))),
            "fog_samples": int(np.count_nonzero(data.fog[chosen])),
            "fog_prevalence": float(np.mean(data.fog[chosen])),
            "fog_onsets": _event_count(data.fog[chosen], data.segment_ids[chosen]),
            "per_subject": [
                {
                    "subject": subject,
                    "rows": int(np.count_nonzero(chosen & (data.subjects == subject))),
                    "fog_samples": int(np.count_nonzero(data.fog[chosen & (data.subjects == subject)])),
                    "fog_onsets": _event_count(
                        data.fog[chosen & (data.subjects == subject)],
                        data.segment_ids[chosen & (data.subjects == subject)],
                    ),
                }
                for subject in roster
            ],
        })
    node_rows = []
    for index, name in enumerate(NODE_NAMES):
        finite = np.isfinite(data.values[:, index])
        available = np.any(finite, axis=1)
        complete = np.all(finite, axis=1)
        node_rows.append({
            "node": name,
            "missing_channel_fraction": float(1.0 - np.mean(finite)),
            "unavailable_row_fraction": float(1.0 - np.mean(available)),
            "incomplete_row_fraction": float(1.0 - np.mean(complete)),
            "longest_unavailable_run_samples": _longest_missing_run(
                available, data.segment_ids),
        })
    return {
        "schema": "autorole.fogstar-development-profile.v1",
        "source_rows": data.source_rows,
        "decoded_development_rows": int(len(data.fog)),
        "skipped_test_rows_without_outcome_decode": data.skipped_test_rows,
        "seen_subject_ids": list(data.seen_subjects),
        "test_subject_ids": list(TEST_SUBJECTS),
        "test_outcomes_opened": False,
        "splits": rows,
        "nodes": node_rows,
        "activity_counts": {
            str(value): int(np.count_nonzero(data.activities == value)) for value in range(0, 8)
        },
        "severity_counts": {
            str(value): int(np.count_nonzero(data.severity == value)) for value in range(1, 4)
        },
    }


__all__ = [
    "CHANNEL_NAMES", "EXPECTED_ROWS", "FIT_SUBJECTS", "FogStarData", "NODE_NAMES",
    "SOURCE_BYTES", "SOURCE_SHA256", "TEST_SUBJECTS", "TUNE_SUBJECTS",
    "load_fog_star_fit", "parse_fit_csv",
    "fog_star_root", "load_fog_star_development", "load_fog_star_frozen_test",
    "parse_development_csv", "parse_frozen_test_csv",
    "profile_fog_star_development", "verified_source",
]
