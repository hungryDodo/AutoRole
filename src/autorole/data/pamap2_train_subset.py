"""Outcome-closed PAMAP2 Protocol loader for train subjects 101--106 only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autorole.data.pamap2 import (
    ARCHIVE_SHA256, CHANNEL_NAMES, NODE_IDS, _read_selected, _verified_archive,
    official_protocol_members,
)

TRAIN_ONLY_SUBJECTS = (101, 102, 103, 104, 105, 106)
OUTCOME_CLOSED_SUBJECTS = (107, 108, 109)


@dataclass(frozen=True)
class Pamap2TrainSubset:
    values: np.ndarray
    mask: np.ndarray
    subjects: np.ndarray
    segment_ids: np.ndarray
    segment_steps: np.ndarray
    activity_ids: np.ndarray
    metadata: dict[str, object]


def _downsample_subject(selected: np.ndarray, subject: int, stride: int):
    timestamps, activities = selected[:, 0], selected[:, 1]
    if (not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0)
            or not np.all(np.isfinite(activities))
            or not np.all(activities == np.rint(activities))):
        raise ValueError(f"invalid PAMAP2 timestamp/activity rows for subject {subject}")
    raw = selected[:, 2:].reshape(-1, len(NODE_IDS), len(CHANNEL_NAMES))
    if np.any(np.isinf(raw)):
        raise ValueError(f"infinite PAMAP2 sensor value for subject {subject}")
    kept = np.flatnonzero(activities != 0)
    if not len(kept):
        raise ValueError(f"subject {subject} has no labeled Protocol rows")
    discontinuity = ((np.diff(kept) != 1)
                     | ~np.isclose(np.diff(timestamps[kept]), 0.01, rtol=0, atol=1e-6))
    starts = np.concatenate(([0], np.flatnonzero(discontinuity) + 1))
    stops = np.concatenate((starts[1:], [len(kept)]))
    indices, segment_ids, steps = [], [], []
    for segment, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        chosen = kept[start:stop:stride]
        indices.extend(chosen.tolist())
        segment_ids.extend([subject * 10000 + segment] * len(chosen))
        steps.extend(range(len(chosen)))
    indices = np.asarray(indices, np.int64)
    sensor = raw[indices]
    observed = np.isfinite(sensor)
    return (np.where(observed, sensor, 0.0).astype(np.float32), observed,
            np.full(len(indices), subject, np.int16), np.asarray(segment_ids, np.int32),
            np.asarray(steps, np.int32), activities[indices].astype(np.int16))


def load_pamap2_train_subset(archive_path: str | Path, *, sample_stride: int = 1):
    """Open exactly subjects 101--106; 107--109 payload members remain unopened."""

    if sample_stride != 1:
        raise ValueError("train-only observability source retains every Protocol row")
    path = Path(archive_path)
    members = {subject: f"PAMAP2_Dataset/Protocol/subject{subject}.dat"
               for subject in (*TRAIN_ONLY_SUBJECTS, *OUTCOME_CLOSED_SUBJECTS)}
    parts = []
    with _verified_archive(path) as (archive, archive_stat):
        available = set(archive.namelist())
        if set(official_protocol_members()) - available:
            raise ValueError("PAMAP2 archive is missing an official Protocol member")
        for subject in TRAIN_ONLY_SUBJECTS:
            with archive.open(members[subject]) as source:
                selected = _read_selected(source, max_rows=None)
            parts.append(_downsample_subject(selected, subject, sample_stride))
    columns = tuple(np.concatenate([part[index] for part in parts]) for index in range(6))
    opened = [members[subject] for subject in TRAIN_ONLY_SUBJECTS]
    closed = [members[subject] for subject in OUTCOME_CLOSED_SUBJECTS]
    return Pamap2TrainSubset(*columns, metadata={
        "source": "official_pinned_uci_inner_archive",
        "archive": str(path.resolve()), "archive_sha256": ARCHIVE_SHA256,
        "archive_size_bytes": archive_stat.st_size, "sample_stride": sample_stride,
        "opened_members": opened, "opened_subjects": list(TRAIN_ONLY_SUBJECTS),
        "audited_present_not_opened_members": closed,
        "outcome_closed_subjects": list(OUTCOME_CLOSED_SUBJECTS),
        "node_ids": list(NODE_IDS), "channel_names": list(CHANNEL_NAMES),
        "temperature_role": "diagnostic_only_not_main_decoder_or_selector",
    })


__all__ = ["OUTCOME_CLOSED_SUBJECTS", "Pamap2TrainSubset", "TRAIN_ONLY_SUBJECTS",
           "load_pamap2_train_subset"]
