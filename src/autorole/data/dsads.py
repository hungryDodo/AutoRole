"""Source-bound streaming view of the five-node UCI DSADS archive."""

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


ARCHIVE_SHA256 = "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"
ARCHIVE_SIZE_BYTES = 170_800_010
TOTAL_UNCOMPRESSED_BYTES = 421_574_556
ACTIVITY_IDS = tuple(range(1, 20))
DESIGN_SUBJECTS = (1, 2, 3, 4, 5)
HELD_SUBJECTS = (6, 7, 8)
SEGMENTS_PER_ACTIVITY = 60
STEPS_PER_SEGMENT = 125
SAMPLE_RATE_HZ = 25
NODE_IDS = ("torso", "right_arm", "left_arm", "right_leg", "left_leg")
CHANNEL_NAMES = (
    "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
    "mag_x", "mag_y", "mag_z",
)


@dataclass(frozen=True)
class DsadsSubset:
    values: np.ndarray
    subjects: np.ndarray
    activity_ids: np.ndarray
    segment_ids: np.ndarray
    segment_steps: np.ndarray
    metadata: dict[str, object]


def segment_member(activity: int, subject: int, segment: int) -> str:
    if activity not in ACTIVITY_IDS:
        raise ValueError(f"unsupported DSADS activity: {activity}")
    if subject not in DESIGN_SUBJECTS + HELD_SUBJECTS:
        raise ValueError(f"unsupported DSADS subject: {subject}")
    if segment not in range(1, SEGMENTS_PER_ACTIVITY + 1):
        raise ValueError(f"unsupported DSADS segment: {segment}")
    return f"data/a{activity:02d}/p{subject}/s{segment:02d}.txt"


def official_members() -> tuple[str, ...]:
    names = ["data/"]
    for activity in ACTIVITY_IDS:
        names.append(f"data/a{activity:02d}/")
        for subject in DESIGN_SUBJECTS + HELD_SUBJECTS:
            names.append(f"data/a{activity:02d}/p{subject}/")
            names.extend(
                segment_member(activity, subject, segment)
                for segment in range(1, SEGMENTS_PER_ACTIVITY + 1)
            )
    return tuple(names)


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def verified_archive(path: str | Path) -> Iterator[zipfile.ZipFile]:
    archive_path = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("DSADS archive loading requires O_NOFOLLOW")
    descriptor = os.open(archive_path, os.O_RDONLY | os.O_CLOEXEC | nofollow)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("DSADS archive must be a regular file")
        initial_sha = _sha256_stream(source)
        if before.st_size != ARCHIVE_SIZE_BYTES or initial_sha != ARCHIVE_SHA256:
            raise ValueError("DSADS archive hash or size mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            expected = official_members()
            if len(names) != len(set(names)) or set(names) != set(expected):
                raise ValueError("DSADS archive member roster mismatch")
            files = [info for info in infos if not info.is_dir()]
            if (
                len(files) != 9_120
                or sum(info.file_size for info in files) != TOTAL_UNCOMPRESSED_BYTES
            ):
                raise ValueError("DSADS archive size ledger mismatch")
            for info in infos:
                member = PurePosixPath(info.filename)
                mode = info.external_attr >> 16
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError(f"unsafe DSADS archive member: {info.filename}")
                if stat.S_ISLNK(mode) or info.flag_bits & 1:
                    raise ValueError(f"unsupported DSADS archive member: {info.filename}")
            yield archive
        source.seek(0)
        final_sha = _sha256_stream(source)
        after = os.fstat(source.fileno())
        identity = lambda row: (
            row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)
        if identity(after) != identity(before) or final_sha != initial_sha:
            raise ValueError("DSADS archive changed while loading")


def _read_segment(source: BinaryIO) -> np.ndarray:
    values = np.loadtxt(source, dtype=np.float64, delimiter=",", ndmin=2)
    if values.shape != (STEPS_PER_SEGMENT, len(NODE_IDS) * len(CHANNEL_NAMES)):
        raise ValueError("DSADS segment must contain 125 rows and 45 columns")
    if not np.all(np.isfinite(values)):
        raise ValueError("DSADS segment contains a non-finite value")
    return values.reshape(STEPS_PER_SEGMENT, len(NODE_IDS), len(CHANNEL_NAMES)).astype(
        np.float32)


def _validate_marker(marker_sha256: str | None) -> str:
    if (
        marker_sha256 is None
        or len(marker_sha256) != 64
        or any(character not in "0123456789abcdef" for character in marker_sha256)
    ):
        raise ValueError("held DSADS subjects require an access-marker SHA-256")
    return marker_sha256


def _load_subjects(
    archive_path: str | Path,
    *,
    subjects: tuple[int, ...],
    max_segments_per_subject: int | None,
    access_marker_sha256: str | None,
) -> DsadsSubset:
    if subjects not in (DESIGN_SUBJECTS, HELD_SUBJECTS):
        raise ValueError("DSADS subject roster is not a frozen split")
    if max_segments_per_subject is not None and max_segments_per_subject <= 0:
        raise ValueError("max_segments_per_subject must be positive")
    if subjects == HELD_SUBJECTS:
        access_marker_sha256 = _validate_marker(access_marker_sha256)
    elif access_marker_sha256 is not None:
        raise ValueError("design DSADS loading must not carry a held marker")

    values_parts: list[np.ndarray] = []
    subject_parts: list[np.ndarray] = []
    activity_parts: list[np.ndarray] = []
    segment_parts: list[np.ndarray] = []
    step_parts: list[np.ndarray] = []
    opened_members: list[str] = []
    counts: dict[str, int] = {}
    with verified_archive(archive_path) as archive:
        for subject in subjects:
            opened = 0
            for activity in ACTIVITY_IDS:
                for segment in range(1, SEGMENTS_PER_ACTIVITY + 1):
                    if max_segments_per_subject is not None and opened >= max_segments_per_subject:
                        break
                    member = segment_member(activity, subject, segment)
                    with archive.open(member) as source:
                        values = _read_segment(source)
                    segment_id = activity * 100_000 + subject * 1_000 + segment
                    values_parts.append(values)
                    subject_parts.append(np.full(STEPS_PER_SEGMENT, subject, np.int16))
                    activity_parts.append(np.full(STEPS_PER_SEGMENT, activity, np.int16))
                    segment_parts.append(np.full(STEPS_PER_SEGMENT, segment_id, np.int32))
                    step_parts.append(np.arange(STEPS_PER_SEGMENT, dtype=np.int16))
                    opened_members.append(member)
                    opened += 1
                if max_segments_per_subject is not None and opened >= max_segments_per_subject:
                    break
            expected = 19 * SEGMENTS_PER_ACTIVITY if max_segments_per_subject is None else min(
                max_segments_per_subject, 19 * SEGMENTS_PER_ACTIVITY)
            if opened != expected:
                raise ValueError(f"DSADS subject {subject} segment count mismatch")
            counts[str(subject)] = opened

    return DsadsSubset(
        values=np.concatenate(values_parts),
        subjects=np.concatenate(subject_parts),
        activity_ids=np.concatenate(activity_parts),
        segment_ids=np.concatenate(segment_parts),
        segment_steps=np.concatenate(step_parts),
        metadata={
            "archive_path": str(Path(archive_path)),
            "archive_sha256": ARCHIVE_SHA256,
            "archive_bytes": ARCHIVE_SIZE_BYTES,
            "source_crc_audit_touched_all_members": True,
            "opened_subjects": list(subjects),
            "opened_members": opened_members,
            "design_subjects": list(DESIGN_SUBJECTS),
            "held_subjects": list(HELD_SUBJECTS),
            "held_values_decoded_by_this_loader": subjects == HELD_SUBJECTS,
            "access_marker_sha256": access_marker_sha256,
            "node_ids": list(NODE_IDS),
            "channels": list(CHANNEL_NAMES),
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "subject_segment_counts": counts,
        },
    )


def load_dsads_design_subset(
    archive_path: str | Path, *, max_segments_per_subject: int | None = None,
) -> DsadsSubset:
    return _load_subjects(
        archive_path,
        subjects=DESIGN_SUBJECTS,
        max_segments_per_subject=max_segments_per_subject,
        access_marker_sha256=None,
    )


def load_dsads_held_subset(
    archive_path: str | Path,
    *,
    access_marker_sha256: str,
    max_segments_per_subject: int | None = None,
) -> DsadsSubset:
    return _load_subjects(
        archive_path,
        subjects=HELD_SUBJECTS,
        max_segments_per_subject=max_segments_per_subject,
        access_marker_sha256=access_marker_sha256,
    )


__all__ = [
    "ACTIVITY_IDS", "ARCHIVE_SHA256", "ARCHIVE_SIZE_BYTES", "CHANNEL_NAMES",
    "DESIGN_SUBJECTS", "DsadsSubset", "HELD_SUBJECTS", "NODE_IDS",
    "SAMPLE_RATE_HZ", "SEGMENTS_PER_ACTIVITY", "STEPS_PER_SEGMENT",
    "load_dsads_design_subset", "load_dsads_held_subset", "official_members",
    "segment_member", "verified_archive",
]
