"""Source-bound PAMAP2 adapter for three synchronized body locations."""

from __future__ import annotations

import itertools
from pathlib import Path
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file
from autorole.data.types import SensorGraphData, SplitInfo


OUTER_NAME = "pamap2+physical+activity+monitoring.zip"
OUTER_SHA256 = "76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352"
OUTER_SIZE_BYTES = 688_226_940
INNER_NAME = "PAMAP2_Dataset.zip"
INNER_SHA256 = "6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4"
INNER_SIZE_BYTES = 688_167_640
SUBJECTS = (101, 102, 103, 104, 105, 106)
SEALED_SUBJECTS = (107, 108, 109)
NODE_IDS = ("HAND", "CHEST", "ANKLE")
CHANNEL_NAMES = (
    "temperature",
    "accel16_x",
    "accel16_y",
    "accel16_z",
    "accel6_x",
    "accel6_y",
    "accel6_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "magnet_x",
    "magnet_y",
    "magnet_z",
)
NODE_COLUMNS = tuple(tuple(range(start, start + 13)) for start in (3, 20, 37))
SELECTED_COLUMNS = (0, 1, 2, *(value for group in NODE_COLUMNS for value in group))


def pamap2_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "pamap2")


def _member(subject: int) -> str:
    if subject not in SUBJECTS:
        raise ValueError("PAMAP2 subject is outside the P1 allowlist")
    return f"PAMAP2_Dataset/Protocol/subject{subject}.dat"


def _validate_outer_archive(path: Path) -> None:
    with verified_regular_file(
        path,
        expected_sha256=OUTER_SHA256,
        expected_size_bytes=OUTER_SIZE_BYTES,
        label="PAMAP2 official outer archive",
    ) as (source, _):
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or names.count(INNER_NAME) != 1:
                raise ValueError("PAMAP2 outer archive member roster is unsupported")
            info = archive.getinfo(INNER_NAME)
            if info.file_size != INNER_SIZE_BYTES:
                raise ValueError("PAMAP2 inner archive size is unsupported")


def _split(group_ranges: list[dict[str, int]]) -> SplitInfo:
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for group in group_ranges:
        subject = group["subject"]
        name = "train" if subject <= 104 else "val" if subject == 105 else "test"
        parts[name].append(np.arange(group["start"], group["stop"], dtype=np.int64))
    return SplitInfo(
        **{
            name: np.concatenate(values) if values else np.empty(0, dtype=np.int64)
            for name, values in parts.items()
        }
    )


def load_pamap2_dataset(
    data_root: str | Path | None = None,
    *,
    max_rows_per_subject: int | None = None,
    row_stride: int = 1,
) -> SensorGraphData:
    """Load protocol subjects 101--106 without opening sealed subjects 107--109."""

    if max_rows_per_subject is not None and max_rows_per_subject <= 0:
        raise ValueError("max_rows_per_subject must be positive")
    if isinstance(row_stride, bool) or not isinstance(row_stride, int) or row_stride <= 0:
        raise ValueError("row_stride must be a positive integer")
    root = pamap2_root(data_root)
    downloads = root / "_downloads"
    _validate_outer_archive(downloads / OUTER_NAME)
    x_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    activity_parts: list[np.ndarray] = []
    heart_parts: list[np.ndarray] = []
    heart_mask_parts: list[np.ndarray] = []
    groups: list[dict[str, int]] = []
    member_sizes: dict[str, int] = {}
    offset = 0
    with verified_regular_file(
        downloads / INNER_NAME,
        expected_sha256=INNER_SHA256,
        expected_size_bytes=INNER_SIZE_BYTES,
        label="PAMAP2 extracted inner archive",
    ) as (source, _):
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("PAMAP2 inner archive contains duplicate members")
            for subject in SUBJECTS:
                name = _member(subject)
                if name not in names:
                    raise ValueError(f"PAMAP2 archive is missing {name}")
                member_sizes[name] = archive.getinfo(name).file_size
                with archive.open(name) as member:
                    selected = np.loadtxt(
                        itertools.islice(member, 0, None, row_stride),
                        dtype=np.float64,
                        usecols=SELECTED_COLUMNS,
                        max_rows=max_rows_per_subject,
                        ndmin=2,
                    )
                if selected.shape[1] != len(SELECTED_COLUMNS) or selected.shape[0] == 0:
                    raise ValueError("PAMAP2 selected matrix has an invalid shape")
                timestamp = selected[:, 0]
                activity = selected[:, 1]
                heart_rate = selected[:, 2]
                sensor = selected[:, 3:].reshape(-1, len(NODE_IDS), len(CHANNEL_NAMES))
                if (
                    not np.all(np.isfinite(timestamp))
                    or np.any(np.diff(timestamp) <= 0)
                    or not np.all(np.isfinite(activity))
                    or not np.all(activity == np.rint(activity))
                    or np.any(np.isinf(sensor))
                    or np.any(np.isinf(heart_rate))
                ):
                    raise ValueError(f"PAMAP2 subject {subject} contains unsupported values")
                observed = ~np.isnan(sensor)
                x_parts.append(np.where(observed, sensor, 0.0).astype(np.float32))
                mask_parts.append(observed.astype(np.float32))
                time_parts.append(timestamp.astype(np.float64))
                activity_parts.append(activity.astype(np.int64))
                heart_observed = ~np.isnan(heart_rate)
                heart_parts.append(np.where(heart_observed, heart_rate, 0.0).astype(np.float32))
                heart_mask_parts.append(heart_observed.astype(np.float32))
                stop = offset + len(selected)
                groups.append({"subject": subject, "start": offset, "stop": stop})
                offset = stop
    data = SensorGraphData(
        x=np.concatenate(x_parts),
        mask=np.concatenate(mask_parts),
        timestamps=np.concatenate(time_parts),
        node_ids=list(NODE_IDS),
        channel_names=list(CHANNEL_NAMES),
        labels={
            "activity": np.concatenate(activity_parts),
            "heart_rate": np.concatenate(heart_parts),
            "heart_rate_mask": np.concatenate(heart_mask_parts),
        },
        metadata={
            "dataset": "pamap2",
            "evidence_scope": (
                "official_hash_bound_protocol_subjects_101_106_complete"
                if max_rows_per_subject is None
                else "official_hash_bound_protocol_subjects_101_106_row_limited"
            ),
            "source": {
                "outer_archive_sha256": OUTER_SHA256,
                "inner_archive_sha256": INNER_SHA256,
                "rights": "CC BY 4.0",
            },
            "opened_subjects": list(SUBJECTS),
            "sealed_subjects": list(SEALED_SUBJECTS),
            "sealed_subject_members_opened": False,
            "opened_members": [_member(subject) for subject in SUBJECTS],
            "opened_member_sizes": member_sizes,
            "node_construction": "three_native_body_locations",
            "graph_provenance": "g_sense_native_body_locations_no_measured_radio_graph",
            "missing_policy": "raw_nan_to_numeric_zero_with_separate_mask",
            "label_provenance": "official_activity_column_excluded_from_actor_features",
            "heart_rate_semantics": "global_measured_context_not_body_node_channel",
            "group_ranges": groups,
            "sequence_reset_indices": [group["start"] for group in groups],
            "split_strategy": "subject_disjoint_101_104_train_105_val_106_test",
            "expected_period_seconds": 0.01,
            "row_limit_per_subject": max_rows_per_subject,
            "row_stride": row_stride,
        },
        split=_split(groups),
    )
    data.fit_normalization(method="q7_robust_symmetric")
    return data


__all__ = [
    "CHANNEL_NAMES",
    "NODE_COLUMNS",
    "NODE_IDS",
    "OUTER_SHA256",
    "SEALED_SUBJECTS",
    "SUBJECTS",
    "load_pamap2_dataset",
    "pamap2_root",
]
