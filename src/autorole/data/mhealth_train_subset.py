"""Source-bound MHEALTH view that opens only the six design subjects."""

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


ARCHIVE_SHA256 = "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
ARCHIVE_SIZE_BYTES = 75_567_983
ARCHIVE_MEMBER_PREFIX = "MHEALTHDATASET"
TRAIN_ONLY_SUBJECTS = (1, 2, 3, 4, 5, 6)
OUTCOME_CLOSED_SUBJECTS = (7, 8, 9, 10)
NODE_IDS = ("chest", "left_ankle", "right_lower_arm")
CHANNEL_NAMES = ("acc_x", "acc_y", "acc_z")
ACTIVITY_IDS = tuple(range(1, 13))
_USECOLS = (0, 1, 2, 5, 6, 7, 14, 15, 16, 23)
_MEMBER_SIZES = {
    1: 30_019_680, 2: 24_446_574, 3: 22_788_438, 4: 21_833_916,
    5: 22_285_024, 6: 18_243_582, 7: 19_460_454, 8: 24_087_426,
    9: 25_148_835, 10: 18_500_501,
}


@dataclass(frozen=True)
class MHealthTrainSubset:
    values: np.ndarray
    subjects: np.ndarray
    segment_ids: np.ndarray
    segment_steps: np.ndarray
    activity_ids: np.ndarray
    metadata: dict[str, object]


def subject_member(subject: int) -> str:
    if subject not in TRAIN_ONLY_SUBJECTS + OUTCOME_CLOSED_SUBJECTS:
        raise ValueError(f"unsupported MHEALTH subject: {subject}")
    return f"{ARCHIVE_MEMBER_PREFIX}/mHealth_subject{subject}.log"


def official_members() -> tuple[str, ...]:
    return (
        f"{ARCHIVE_MEMBER_PREFIX}/",
        *(subject_member(subject) for subject in range(1, 11)),
        f"{ARCHIVE_MEMBER_PREFIX}/README.txt",
    )


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def verified_archive(path: Path) -> Iterator[zipfile.ZipFile]:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("MHEALTH archive loading requires O_NOFOLLOW")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | nofollow)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("MHEALTH archive must be a regular file")
        initial_sha = _sha256_stream(source)
        if before.st_size != ARCHIVE_SIZE_BYTES or initial_sha != ARCHIVE_SHA256:
            raise ValueError("MHEALTH archive hash or size mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != set(official_members()):
                raise ValueError("MHEALTH archive member roster mismatch")
            for name in names:
                member = PurePosixPath(name)
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError(f"unsafe MHEALTH archive member: {name}")
            for subject, expected_size in _MEMBER_SIZES.items():
                if archive.getinfo(subject_member(subject)).file_size != expected_size:
                    raise ValueError("MHEALTH subject member size mismatch")
            yield archive
        source.seek(0)
        final_sha = _sha256_stream(source)
        after = os.fstat(source.fileno())
        identity = lambda value: (
            value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
        if identity(after) != identity(before) or final_sha != initial_sha:
            raise ValueError("MHEALTH archive changed while loading")


def _read_subject(source: BinaryIO, max_rows: int | None) -> np.ndarray:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows_per_subject must be positive")
    selected = np.loadtxt(
        source, dtype=np.float64, delimiter="\t", usecols=_USECOLS,
        max_rows=max_rows, ndmin=2,
    )
    if selected.shape[1] != len(_USECOLS) or not np.all(np.isfinite(selected)):
        raise ValueError("MHEALTH selected rows are non-finite or malformed")
    labels = selected[:, -1]
    if np.any(labels != np.rint(labels)) or np.any((labels < 0) | (labels > 12)):
        raise ValueError("MHEALTH activity labels are invalid")
    return selected


def _labeled_segments(
    selected: np.ndarray, subject: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = selected[:, -1].astype(np.int16)
    raw_rows = np.flatnonzero(labels != 0)
    if not len(raw_rows):
        raise ValueError(f"MHEALTH subject {subject} has no labeled rows")
    segment_ids = np.empty(len(raw_rows), dtype=np.int32)
    segment_steps = np.empty(len(raw_rows), dtype=np.int32)
    segment = -1
    step = 0
    previous_raw = -2
    previous_label = -1
    for output_index, raw_index in enumerate(raw_rows):
        label = int(labels[raw_index])
        if raw_index != previous_raw + 1 or label != previous_label:
            segment += 1
            step = 0
        segment_ids[output_index] = subject * 1000 + segment
        segment_steps[output_index] = step
        step += 1
        previous_raw = int(raw_index)
        previous_label = label
    values = selected[raw_rows, :-1].reshape(-1, len(NODE_IDS), len(CHANNEL_NAMES))
    return values.astype(np.float32), labels[raw_rows], segment_ids, segment_steps


def _load_subject_subset(
    archive_path: str | Path,
    *,
    subjects: tuple[int, ...],
    max_rows_per_subject: int | None,
    evidence_scope: str,
    access_marker_sha256: str | None = None,
) -> MHealthTrainSubset:
    if subjects not in (TRAIN_ONLY_SUBJECTS, OUTCOME_CLOSED_SUBJECTS):
        raise ValueError("MHEALTH subject roster is not a frozen transfer split")
    if subjects == OUTCOME_CLOSED_SUBJECTS and (
        access_marker_sha256 is None
        or len(access_marker_sha256) != 64
        or any(character not in "0123456789abcdef" for character in access_marker_sha256)
    ):
        raise ValueError("held MHEALTH subjects require a valid once-only access marker SHA-256")
    path = Path(archive_path)
    values_parts, subject_parts, segment_parts = [], [], []
    step_parts, label_parts = [], []
    subject_stats: dict[str, dict[str, int]] = {}
    opened_members: list[str] = []
    with verified_archive(path) as archive:
        for subject in subjects:
            name = subject_member(subject)
            with archive.open(name) as source:
                selected = _read_subject(source, max_rows_per_subject)
            opened_members.append(name)
            values, labels, segments, steps = _labeled_segments(selected, subject)
            values_parts.append(values)
            subject_parts.append(np.full(len(values), subject, dtype=np.int16))
            segment_parts.append(segments); step_parts.append(steps); label_parts.append(labels)
            subject_stats[str(subject)] = {
                "raw_rows": int(len(selected)), "labeled_rows": int(len(values)),
                "segments": int(len(np.unique(segments))),
            }
    values = np.concatenate(values_parts)
    subject_values = np.concatenate(subject_parts)
    segment_ids = np.concatenate(segment_parts)
    segment_steps = np.concatenate(step_parts)
    activities = np.concatenate(label_parts)
    activity_roster = tuple(sorted(set(int(value) for value in activities)))
    if max_rows_per_subject is None and activity_roster != ACTIVITY_IDS:
        raise ValueError("MHEALTH design subjects do not contain all 12 activities")
    return MHealthTrainSubset(
        values, subject_values, segment_ids, segment_steps, activities,
        {
            "archive_path": str(path), "archive_sha256": ARCHIVE_SHA256,
            "archive_bytes": ARCHIVE_SIZE_BYTES,
            "opened_subjects": list(subjects),
            "opened_members": opened_members,
            "evidence_scope": evidence_scope,
            "outcome_closed_subjects": (
                list(OUTCOME_CLOSED_SUBJECTS)
                if subjects == TRAIN_ONLY_SUBJECTS else []
            ),
            "outcome_closed_members_opened": subjects == OUTCOME_CLOSED_SUBJECTS,
            "train_subjects_opened_in_this_view": subjects == TRAIN_ONLY_SUBJECTS,
            "access_marker_sha256": access_marker_sha256,
            "node_ids": list(NODE_IDS), "channels": list(CHANNEL_NAMES),
            "sample_rate_hz": 50, "activity_ids": list(activity_roster),
            "subject_stats": subject_stats,
        },
    )


def load_mhealth_train_subset(
    archive_path: str | Path, *, max_rows_per_subject: int | None = None,
) -> MHealthTrainSubset:
    return _load_subject_subset(
        archive_path,
        subjects=TRAIN_ONLY_SUBJECTS,
        max_rows_per_subject=max_rows_per_subject,
        evidence_scope="official_archive_subjects1_6_train_only",
    )


def load_mhealth_held_subset(
    archive_path: str | Path,
    *,
    access_marker_sha256: str,
    max_rows_per_subject: int | None = None,
) -> MHealthTrainSubset:
    """Open the frozen subjects 7--10 only after the caller publishes a marker."""

    return _load_subject_subset(
        archive_path,
        subjects=OUTCOME_CLOSED_SUBJECTS,
        max_rows_per_subject=max_rows_per_subject,
        evidence_scope="repo_defined_subjects7_10_once_only_prospective_evaluation",
        access_marker_sha256=access_marker_sha256,
    )


__all__ = [
    "ACTIVITY_IDS", "ARCHIVE_SHA256", "ARCHIVE_SIZE_BYTES", "CHANNEL_NAMES",
    "MHealthTrainSubset", "NODE_IDS", "OUTCOME_CLOSED_SUBJECTS",
    "TRAIN_ONLY_SUBJECTS", "load_mhealth_held_subset", "load_mhealth_train_subset",
    "official_members", "subject_member", "verified_archive",
]
