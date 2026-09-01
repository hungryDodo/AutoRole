"""Pinned subjects-1--6 view of the UCI Daphnet freezing-of-gait data."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
from typing import BinaryIO, Iterator
import zipfile

import numpy as np


ARCHIVE_SHA256 = "27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399"
ARCHIVE_BYTES = 21_443_961
TRAIN_SUBJECTS = (1, 2, 3, 4, 5, 6)
RESERVED_SUBJECTS = (7, 8, 9, 10)
SUBJECT_RUNS = {1: (1, 2), 2: (1, 2), 3: (1, 2, 3), 4: (1,), 5: (1, 2), 6: (1, 2)}
NODE_NAMES = ("ankle", "thigh", "trunk")
SAMPLE_RATE_HZ = 64
EXPECTED_ROWS = 734_422
EXPECTED_EVENTS = 172
EXPECTED_SEGMENTS = 22
MEMBER_PREFIX = "dataset_fog_release/dataset"


@dataclass(frozen=True)
class DaphnetData:
    values: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    recording_ids: np.ndarray
    segment_ids: np.ndarray
    segment_steps: np.ndarray
    opened_members: tuple[str, ...]


@dataclass(frozen=True)
class DaphnetEpochs:
    row_starts: np.ndarray
    subjects: np.ndarray
    recording_ids: np.ndarray
    segment_ids: np.ndarray
    epoch_in_segment: np.ndarray
    freeze_samples: np.ndarray
    discarded_tail_samples: int


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def verified_archive(path: Path) -> Iterator[zipfile.ZipFile]:
    flags = os.O_RDONLY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Daphnet archive must be a regular file")
        digest = _sha256_stream(source)
        if before.st_size != ARCHIVE_BYTES or digest != ARCHIVE_SHA256:
            raise ValueError("Daphnet archive identity mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Daphnet archive contains duplicate members")
            for name in names:
                member = PurePosixPath(name)
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError(f"unsafe Daphnet archive member: {name}")
            yield archive
        after = os.fstat(source.fileno())
        source.seek(0)
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or _sha256_stream(source) != digest
        ):
            raise RuntimeError("Daphnet archive changed while it was open")


def _member(subject: int, run: int) -> str:
    return f"{MEMBER_PREFIX}/S{subject:02d}R{run:02d}.txt"


def _read_recording(source: BinaryIO) -> np.ndarray:
    rows = np.loadtxt(source, dtype=np.int64, ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 11:
        raise ValueError("Daphnet recording must have 11 integer columns")
    if len(rows) > 1 and not np.all(np.isin(np.diff(rows[:, 0]), (15, 16))):
        raise ValueError("Daphnet source clock is not 64 Hz")
    if not np.all(np.isin(rows[:, 10], (0, 1, 2))):
        raise ValueError("Daphnet label must be 0, 1 or 2")
    return rows


def _event_count(labels: np.ndarray) -> int:
    prior = np.concatenate((np.asarray([-1], dtype=labels.dtype), labels[:-1]))
    return int(np.count_nonzero((labels == 2) & (prior != 2)))


def load_train_subjects(archive_path: str | Path) -> DaphnetData:
    """Load only subjects 1--6; subjects 7--10 remain outside model selection."""
    values: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    subjects: list[np.ndarray] = []
    recordings: list[np.ndarray] = []
    segments: list[np.ndarray] = []
    steps: list[np.ndarray] = []
    opened: list[str] = []
    events = 0
    with verified_archive(Path(archive_path)) as archive:
        for subject in TRAIN_SUBJECTS:
            for run in SUBJECT_RUNS[subject]:
                name = _member(subject, run)
                with archive.open(name) as source:
                    rows = _read_recording(source)
                opened.append(name)
                events += _event_count(rows[:, 10].astype(np.int8))
                chosen = np.flatnonzero(rows[:, 10] != 0)
                if not len(chosen):
                    raise ValueError(f"{name} has no in-experiment rows")
                local_segment = -1
                local_step = 0
                previous = -2
                segment_ids = np.empty(len(chosen), dtype=np.int32)
                segment_steps = np.empty(len(chosen), dtype=np.int32)
                for index, raw_index in enumerate(chosen.tolist()):
                    if raw_index != previous + 1:
                        local_segment += 1
                        local_step = 0
                    segment_ids[index] = subject * 10_000 + run * 100 + local_segment
                    segment_steps[index] = local_step
                    local_step += 1
                    previous = raw_index
                values.append(rows[chosen, 1:10].reshape(-1, 3, 3).astype(np.float32))
                labels.append(rows[chosen, 10].astype(np.int8))
                subjects.append(np.full(len(chosen), subject, dtype=np.int16))
                recordings.append(np.full(len(chosen), subject * 100 + run, dtype=np.int16))
                segments.append(segment_ids)
                steps.append(segment_steps)
    joined_segments = np.concatenate(segments)
    if sum(len(part) for part in labels) != EXPECTED_ROWS:
        raise ValueError("Daphnet subjects-1--6 row count changed")
    if events != EXPECTED_EVENTS or len(np.unique(joined_segments)) != EXPECTED_SEGMENTS:
        raise ValueError("Daphnet event or reset roster changed")
    return DaphnetData(
        values=np.concatenate(values), labels=np.concatenate(labels),
        subjects=np.concatenate(subjects), recording_ids=np.concatenate(recordings),
        segment_ids=joined_segments, segment_steps=np.concatenate(steps),
        opened_members=tuple(opened),
    )


def build_epochs(data: DaphnetData, *, epoch_samples: int = 64) -> DaphnetEpochs:
    if epoch_samples != SAMPLE_RATE_HZ:
        raise ValueError("Daphnet temporal task requires one-second epochs")
    starts: list[int] = []
    subjects: list[int] = []
    recordings: list[int] = []
    segments: list[int] = []
    indices: list[int] = []
    freeze: list[int] = []
    discarded = 0
    boundaries = np.concatenate((
        np.asarray([0]), np.flatnonzero(data.segment_ids[1:] != data.segment_ids[:-1]) + 1,
        np.asarray([len(data.segment_ids)]),
    ))
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        if not np.array_equal(
            data.segment_steps[left:right], np.arange(right - left, dtype=np.int32)
        ):
            raise ValueError("Daphnet segment steps are not contiguous")
        count = (right - left) // epoch_samples
        discarded += int((right - left) - count * epoch_samples)
        for epoch in range(count):
            start = int(left + epoch * epoch_samples)
            starts.append(start)
            subjects.append(int(data.subjects[start]))
            recordings.append(int(data.recording_ids[start]))
            segments.append(int(data.segment_ids[start]))
            indices.append(epoch)
            freeze.append(int(np.count_nonzero(data.labels[start:start + epoch_samples] == 2)))
    return DaphnetEpochs(
        row_starts=np.asarray(starts, dtype=np.int64),
        subjects=np.asarray(subjects, dtype=np.int16),
        recording_ids=np.asarray(recordings, dtype=np.int16),
        segment_ids=np.asarray(segments, dtype=np.int32),
        epoch_in_segment=np.asarray(indices, dtype=np.int32),
        freeze_samples=np.asarray(freeze, dtype=np.int16),
        discarded_tail_samples=discarded,
    )


__all__ = [
    "ARCHIVE_BYTES", "ARCHIVE_SHA256", "DaphnetData", "DaphnetEpochs", "NODE_NAMES",
    "RESERVED_SUBJECTS", "TRAIN_SUBJECTS", "build_epochs", "load_train_subjects",
]
