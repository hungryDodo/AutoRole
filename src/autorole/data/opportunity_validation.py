"""Fail-closed validators for official OPPORTUNITY artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from autorole.data.opportunity import (
    ACTOR_FEATURE_COLUMNS,
    ARCHIVE_NAME,
    ARCHIVE_SHA256,
    ARCHIVE_SIZE_BYTES,
    CHANNEL_NAMES,
    COLUMN_SCHEMA_SHA256,
    GATE_PHASE_SUBJECTS,
    LABEL_COLUMNS,
    LABEL_LEGEND_SHA256,
    NODE_COLUMN_INDICES,
    NODE_IDS,
    official_data_members,
)
from autorole.data.types import SensorGraphData, normalization_transform_sha256


def _expected_mapping() -> dict[str, list[int]]:
    return {
        node: [index + 1 for index in columns]
        for node, columns in zip(NODE_IDS, NODE_COLUMN_INDICES, strict=True)
    }


def _expected_split(ranges: list[dict[str, object]]) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    parts = {name: [] for name in ("train", "val", "test")}
    groups = {name: [] for name in ("train", "val", "test")}
    for group in ranges:
        subject = int(group["subject"])
        name = "train" if subject <= 2 else "val" if subject == 3 else "test"
        parts[name].append(np.arange(int(group["start"]), int(group["stop"]), dtype=np.int64))
        groups[name].append(str(group["file_name"]))
    arrays = {
        name: np.concatenate(values) if values else np.empty(0, dtype=np.int64)
        for name, values in parts.items()
    }
    return arrays, groups


def _split_sha256(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype="<i8")
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def _validate_q7_normalization(data: SensorGraphData) -> None:
    stats = data.normalization
    if data.split is None or stats is None:
        raise ValueError("OPPORTUNITY normalization is missing")
    if (
        stats.channel_names != list(CHANNEL_NAMES)
        or stats.mean.shape != (len(CHANNEL_NAMES),)
        or stats.std.shape != (len(CHANNEL_NAMES),)
        or not np.all(np.isfinite(stats.mean))
        or not np.all(np.isfinite(stats.std))
        or np.any(stats.std <= 0)
    ):
        raise ValueError("OPPORTUNITY normalization arrays are inconsistent")
    contract = stats.contract
    expected = {
        "method": "q7_robust_symmetric",
        "fit_split": "train_only",
        "train_split_sha256": _split_sha256(data.split.train),
        "absolute_percentile": 99.9,
        "q7_target": 0.95,
        "representable_range": [-1.0, 127.0 / 128.0],
        "transform_sha256": normalization_transform_sha256(stats),
    }
    if contract != expected:
        raise ValueError("OPPORTUNITY normalization contract is inconsistent")


def _validate_common(data: SensorGraphData, expected_scope: str, subjects: tuple[int, ...]) -> None:
    metadata = data.metadata
    if not isinstance(metadata, dict):
        raise ValueError("OPPORTUNITY metadata must be a mapping")
    source = metadata.get("source")
    ranges = metadata.get("group_ranges")
    members = official_data_members(subjects)
    metadata_members = [
        "OpportunityUCIDataset/dataset/column_names.txt",
        "OpportunityUCIDataset/dataset/label_legend.txt",
    ]
    file_names = [Path(member).name for member in members]
    member_hashes = source.get("data_member_sha256") if isinstance(source, dict) else None
    if not isinstance(ranges, list) or len(ranges) != len(file_names):
        raise ValueError("OPPORTUNITY group ranges are incomplete")
    previous_stop = 0
    for group_id, (group, file_name) in enumerate(zip(ranges, file_names, strict=True)):
        if not isinstance(group, dict):
            raise ValueError("OPPORTUNITY group range must be a mapping")
        subject_text, run = file_name.removesuffix(".dat").split("-", 1)
        expected = {
            "group_id": group_id,
            "file_name": file_name,
            "subject": int(subject_text.removeprefix("S")),
            "run": run,
            "start": previous_stop,
            "stop": group.get("stop"),
        }
        if (
            group != expected
            or not isinstance(group.get("stop"), int)
            or int(group["stop"]) <= previous_stop
        ):
            raise ValueError("OPPORTUNITY group range changed")
        previous_stop = int(group["stop"])
    expected_resets = [int(group["start"]) for group in ranges]
    _validate_q7_normalization(data)
    if (
        previous_stop != int(data.x.shape[0])
        or metadata.get("dataset") != "uci_opportunity_upper_body_imu"
        or metadata.get("evidence_scope") != expected_scope
        or metadata.get("node_construction") != "five_native_upper_body_imu_locations"
        or metadata.get("node_column_mapping_1_based") != _expected_mapping()
        or metadata.get("actor_feature_columns_1_based") != list(ACTOR_FEATURE_COLUMNS)
        or metadata.get("label_columns_1_based") != LABEL_COLUMNS
        or metadata.get("split_strategy")
        != "subject_disjoint_s1_s2_train_s3_val_s4_test"
        or metadata.get("sequence_reset_indices") != expected_resets
        or metadata.get("allowed_subjects") != list(subjects)
        or not isinstance(source, dict)
        or source.get("archive") != f"_downloads/{ARCHIVE_NAME}"
        or source.get("archive_sha256") != ARCHIVE_SHA256
        or source.get("archive_size_bytes") != ARCHIVE_SIZE_BYTES
        or source.get("column_schema_sha256") != COLUMN_SCHEMA_SHA256
        or source.get("label_legend_sha256") != LABEL_LEGEND_SHA256
        or not isinstance(member_hashes, dict)
        or source.get("metadata_members") != metadata_members
        or source.get("metadata_member_sha256") != {
            "column_names.txt": COLUMN_SCHEMA_SHA256,
            "label_legend.txt": LABEL_LEGEND_SHA256,
        }
        or source.get("data_members") != members
        or source.get("opened_members") != metadata_members + members
        or source.get("opened_member_sha256") != {
            metadata_members[0]: COLUMN_SCHEMA_SHA256,
            metadata_members[1]: LABEL_LEGEND_SHA256,
            **{
                member: member_hashes.get(Path(member).name)
                for member in members
            },
        }
        or set(member_hashes) != set(file_names)
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in member_hashes.values()
        )
    ):
        raise ValueError("OPPORTUNITY data is not complete official source-bound evidence")
    if (
        tuple(data.node_ids) != NODE_IDS
        or tuple(data.channel_names) != CHANNEL_NAMES
        or data.x.ndim != 3
        or data.x.shape[1:] != (len(NODE_IDS), len(CHANNEL_NAMES))
        or data.mask.shape != data.x.shape
        or not np.all(np.isfinite(data.x))
        or not np.all(np.isfinite(data.mask))
        or np.any((data.mask != 0) & (data.mask != 1))
        or set(LABEL_COLUMNS) - set(data.labels)
        or set(ACTOR_FEATURE_COLUMNS) & set(LABEL_COLUMNS.values())
        or len(data.timestamps) != data.x.shape[0]
        or any(len(data.labels[name]) != data.x.shape[0] for name in LABEL_COLUMNS)
    ):
        raise ValueError("OPPORTUNITY actor and label schemas are inconsistent")
    expected_split, expected_groups = _expected_split(ranges)
    if metadata.get("split_groups") != expected_groups or any(
        not np.array_equal(getattr(data.split, name), expected_split[name])
        for name in ("train", "val", "test")
    ):
        raise ValueError("OPPORTUNITY subject/run split provenance is inconsistent")


def validate_official_opportunity_data(data: SensorGraphData) -> None:
    _validate_common(data, "official_archive_bound_complete", (1, 2, 3, 4))


def validate_opportunity_gate_data(data: SensorGraphData, phase: str) -> None:
    subjects = GATE_PHASE_SUBJECTS.get(phase)
    if subjects is None:
        raise ValueError("OPPORTUNITY gate phase is unsupported")
    scope = f"official_archive_bound_gate_{phase}"
    _validate_common(data, scope, subjects)
    split_counts = tuple(len(getattr(data.split, name)) for name in ("train", "val", "test"))
    if split_counts[0] == 0 or split_counts[2] != 0:
        raise ValueError("OPPORTUNITY gate split counts are unsafe")
    if phase == "train_design" and split_counts[1] != 0:
        raise ValueError("OPPORTUNITY design phase opened validation")
    if phase == "validation_execute" and split_counts[1] == 0:
        raise ValueError("OPPORTUNITY validation phase is empty")
    if data.metadata.get("gate_phase") != phase:
        raise ValueError("OPPORTUNITY gate phase metadata changed")
    if tuple(data.metadata.get("allowed_subjects", ())) != subjects:
        raise ValueError("OPPORTUNITY allowed subjects changed")
    if data.metadata.get("held_out_test_consulted") is not False:
        raise ValueError("OPPORTUNITY gate must keep held-out test closed")


__all__ = [
    "GATE_PHASE_SUBJECTS",
    "validate_official_opportunity_data",
    "validate_opportunity_gate_data",
]
