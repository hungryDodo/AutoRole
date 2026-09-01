"""Source-bound MHEALTH adapter for three native wearable locations."""

from __future__ import annotations

import itertools
from pathlib import Path
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file
from autorole.data.types import SensorGraphData, SplitInfo


ARCHIVE_NAME = "mhealth+dataset.zip"
ARCHIVE_SHA256 = "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
ARCHIVE_SIZE_BYTES = 75_567_983
SUBJECTS = (1, 2, 3, 4, 5, 6)
SEALED_SUBJECTS = (7, 8, 9, 10)
NODE_IDS = ("CHEST", "LEFT_ANKLE", "RIGHT_WRIST")
CHANNEL_NAMES = (
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "magnet_x",
    "magnet_y",
    "magnet_z",
    "ecg_1",
    "ecg_2",
)


def mhealth_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "mhealth")


def _member(subject: int) -> str:
    if subject not in SUBJECTS:
        raise ValueError("MHEALTH subject is outside the P1 allowlist")
    return f"MHEALTHDATASET/mHealth_subject{subject}.log"


def _node_tensor(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = raw.shape[0]
    values = np.zeros((rows, len(NODE_IDS), len(CHANNEL_NAMES)), dtype=np.float32)
    mask = np.zeros_like(values)
    mappings = {
        0: ((0, 1, 2, 9, 10), (0, 1, 2, 3, 4)),
        1: (tuple(range(0, 9)), tuple(range(5, 14))),
        2: (tuple(range(0, 9)), tuple(range(14, 23))),
    }
    for node, (target, source) in mappings.items():
        values[:, node, list(target)] = raw[:, list(source)].astype(np.float32)
        mask[:, node, list(target)] = 1.0
    return values, mask


def _split(groups: list[dict[str, int]]) -> SplitInfo:
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for group in groups:
        subject = group["subject"]
        name = "train" if subject <= 4 else "val" if subject == 5 else "test"
        parts[name].append(np.arange(group["start"], group["stop"], dtype=np.int64))
    return SplitInfo(
        **{
            name: np.concatenate(values) if values else np.empty(0, dtype=np.int64)
            for name, values in parts.items()
        }
    )


def load_mhealth_dataset(
    data_root: str | Path | None = None,
    *,
    max_rows_per_subject: int | None = None,
    row_stride: int = 1,
) -> SensorGraphData:
    """Load subjects 1--6 while leaving outcome-closed subjects 7--10 untouched."""

    if max_rows_per_subject is not None and max_rows_per_subject <= 0:
        raise ValueError("max_rows_per_subject must be positive")
    if isinstance(row_stride, bool) or not isinstance(row_stride, int) or row_stride <= 0:
        raise ValueError("row_stride must be a positive integer")
    path = mhealth_root(data_root) / "_downloads" / ARCHIVE_NAME
    x_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    groups: list[dict[str, int]] = []
    member_sizes: dict[str, int] = {}
    offset = 0
    with verified_regular_file(
        path,
        expected_sha256=ARCHIVE_SHA256,
        expected_size_bytes=ARCHIVE_SIZE_BYTES,
        label="MHEALTH official archive",
    ) as (source, _):
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("MHEALTH archive contains duplicate member names")
            for subject in SUBJECTS:
                name = _member(subject)
                if name not in names:
                    raise ValueError(f"MHEALTH archive is missing {name}")
                member_sizes[name] = archive.getinfo(name).file_size
                with archive.open(name) as member:
                    raw = np.loadtxt(
                        itertools.islice(member, 0, None, row_stride),
                        dtype=np.float64,
                        max_rows=max_rows_per_subject,
                        ndmin=2,
                    )
                if raw.shape[1] != 24 or raw.shape[0] == 0 or not np.all(np.isfinite(raw)):
                    raise ValueError(f"MHEALTH subject {subject} matrix is invalid")
                labels = raw[:, 23]
                if not np.all(labels == np.rint(labels)):
                    raise ValueError("MHEALTH activity labels must be integers")
                values, mask = _node_tensor(raw)
                x_parts.append(values)
                mask_parts.append(mask)
                timestamp_parts.append(
                    np.arange(len(raw), dtype=np.float64) * float(row_stride) / 50.0
                )
                label_parts.append(labels.astype(np.int64))
                stop = offset + len(raw)
                groups.append({"subject": subject, "start": offset, "stop": stop})
                offset = stop
    data = SensorGraphData(
        x=np.concatenate(x_parts),
        mask=np.concatenate(mask_parts),
        timestamps=np.concatenate(timestamp_parts),
        node_ids=list(NODE_IDS),
        channel_names=list(CHANNEL_NAMES),
        labels={"activity": np.concatenate(label_parts)},
        metadata={
            "dataset": "mhealth",
            "evidence_scope": (
                "official_hash_bound_subjects_1_6_complete"
                if max_rows_per_subject is None
                else "official_hash_bound_subjects_1_6_row_limited"
            ),
            "source": {"archive_sha256": ARCHIVE_SHA256, "rights": "CC BY 4.0"},
            "opened_subjects": list(SUBJECTS),
            "sealed_subjects": list(SEALED_SUBJECTS),
            "sealed_subject_members_opened": False,
            "opened_members": [_member(subject) for subject in SUBJECTS],
            "opened_member_sizes": member_sizes,
            "node_construction": "three_native_wearable_locations",
            "graph_provenance": "g_sense_native_body_locations_no_measured_radio_graph",
            "structural_missing_channels": {
                "CHEST": ["gyro_*", "magnet_*"],
                "LEFT_ANKLE": ["ecg_*"],
                "RIGHT_WRIST": ["ecg_*"],
            },
            "missing_policy": "no_raw_nan_expected_structural_absence_has_zero_mask",
            "label_provenance": "official_column_24_excluded_from_actor_features",
            "group_ranges": groups,
            "sequence_reset_indices": [group["start"] for group in groups],
            "split_strategy": "subject_disjoint_1_4_train_5_val_6_test",
            "expected_period_seconds": 0.02 * row_stride,
            "row_limit_per_subject": max_rows_per_subject,
            "row_stride": row_stride,
        },
        split=_split(groups),
    )
    data.fit_normalization(method="q7_robust_symmetric")
    return data


__all__ = [
    "ARCHIVE_SHA256",
    "CHANNEL_NAMES",
    "NODE_IDS",
    "SEALED_SUBJECTS",
    "SUBJECTS",
    "load_mhealth_dataset",
    "mhealth_root",
]
