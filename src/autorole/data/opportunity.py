"""Source-bound OPPORTUNITY adapter for five native upper-body IMUs."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import stat
from typing import BinaryIO, Iterable, Iterator, TextIO
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData, SplitInfo


ARCHIVE_SHA256 = "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0"
ARCHIVE_SIZE_BYTES = 306_636_009
COLUMN_SCHEMA_SHA256 = "2f73963c79986b7bf896b259746e66dc72bb6690ebcc79aed6ea429fa2ab5baa"
LABEL_LEGEND_SHA256 = "840c8f47fa36216e91cd938ec7aab46b4355361ba7764edb8eae8236dfa60702"
ARCHIVE_NAME = "opportunity_activity_recognition.zip"
ARCHIVE_PREFIX = "OpportunityUCIDataset/dataset"
NORMALIZATION_METHOD = "q7_robust_symmetric"
NORMALIZATION_PERCENTILE = 99.9
NORMALIZATION_Q7_TARGET = 0.95
NODE_IDS = ("BACK", "RUA", "RLA", "LUA", "LLA")
CHANNEL_NAMES = (
    "accX",
    "accY",
    "accZ",
    "gyroX",
    "gyroY",
    "gyroZ",
    "magneticX",
    "magneticY",
    "magneticZ",
    "Quaternion1",
    "Quaternion2",
    "Quaternion3",
    "Quaternion4",
)
NODE_COLUMN_INDICES = tuple(
    tuple(range(37 + 13 * node, 50 + 13 * node)) for node in range(5)
)
ACTOR_FEATURE_COLUMNS = tuple(index + 1 for columns in NODE_COLUMN_INDICES for index in columns)
LABEL_COLUMNS = {
    "Locomotion": 244,
    "HL_Activity": 245,
    "LL_Left_Arm": 246,
    "LL_Left_Arm_Object": 247,
    "LL_Right_Arm": 248,
    "LL_Right_Arm_Object": 249,
    "ML_Both_Arms": 250,
}
_RUN_ORDER = {**{f"ADL{index}": index - 1 for index in range(1, 6)}, "Drill": 5}
_FILE_PATTERN = re.compile(r"S([1-4])-(ADL[1-5]|Drill)\.dat")
_IMU_PATTERN = re.compile(
    r"^Column: (\d+) InertialMeasurementUnit (\S+) (\S+);"
)
_LABEL_PATTERN = re.compile(r"^Column: (\d+) (\S+)$")
GATE_PHASE_SUBJECTS = {
    "train_design": (1, 2),
    "validation_execute": (1, 2, 3),
}


@dataclass(frozen=True)
class OpportunityColumnSchema:
    node_ids: tuple[str, ...]
    channel_names: tuple[str, ...]
    node_columns: tuple[tuple[int, ...], ...]
    label_columns: dict[str, int]


def opportunity_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "opportunity")


def _sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _verified_archive(path: Path) -> Iterator[tuple[zipfile.ZipFile, os.stat_result]]:
    """Keep archive validation and member reads on one no-follow descriptor."""

    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("OPPORTUNITY archive loading requires O_NOFOLLOW")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | nofollow)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("OPPORTUNITY archive must be a regular file")
        initial_sha256 = _sha256_stream(source)
        if initial_sha256 != ARCHIVE_SHA256 or before.st_size != ARCHIVE_SIZE_BYTES:
            raise ValueError("OPPORTUNITY archive hash or size mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            yield archive, before
        source.seek(0)
        final_sha256 = _sha256_stream(source)
        after = os.fstat(source.fileno())
        identity = lambda value: (
            value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns
        )
        if identity(after) != identity(before) or final_sha256 != initial_sha256:
            raise ValueError("OPPORTUNITY archive changed while loading")


def parse_opportunity_column_schema(text: str) -> OpportunityColumnSchema:
    """Parse and fail closed on the five official upper-body IMU blocks."""

    imu_columns: dict[tuple[str, str], int] = {}
    labels: dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        imu_match = _IMU_PATTERN.match(line)
        if imu_match:
            column, node, channel = imu_match.groups()
            if node in NODE_IDS:
                imu_columns[(node, channel)] = int(column) - 1
            continue
        label_match = _LABEL_PATTERN.match(line)
        if label_match:
            column, name = label_match.groups()
            if name in LABEL_COLUMNS:
                labels[name] = int(column)
    actual = tuple(
        tuple(imu_columns.get((node, channel), -1) for channel in CHANNEL_NAMES)
        for node in NODE_IDS
    )
    if actual != NODE_COLUMN_INDICES:
        raise ValueError("OPPORTUNITY upper-body IMU column mapping is unsupported")
    if labels != LABEL_COLUMNS:
        raise ValueError("OPPORTUNITY label column mapping is unsupported")
    return OpportunityColumnSchema(NODE_IDS, CHANNEL_NAMES, actual, dict(labels))


def _file_identity(name: str) -> tuple[int, str]:
    match = _FILE_PATTERN.fullmatch(Path(name).name)
    if match is None:
        raise ValueError(f"unsupported OPPORTUNITY run filename: {name}")
    return int(match.group(1)), match.group(2)


def _sort_key(name: str) -> tuple[int, int]:
    subject, run = _file_identity(name)
    return subject, _RUN_ORDER[run]


def official_data_members(subjects: tuple[int, ...] = (1, 2, 3, 4)) -> list[str]:
    if not subjects or any(subject not in (1, 2, 3, 4) for subject in subjects):
        raise ValueError("OPPORTUNITY subject allowlist is unsupported")
    return [
        f"{ARCHIVE_PREFIX}/S{subject}-{run}.dat"
        for subject in subjects
        for run in (*[f"ADL{index}" for index in range(1, 6)], "Drill")
    ]


def _selected_columns(schema: OpportunityColumnSchema) -> tuple[int, ...]:
    node_columns = tuple(index for columns in schema.node_columns for index in columns)
    labels = tuple(column - 1 for column in schema.label_columns.values())
    return (0, *node_columns, *labels)


def _read_selected(
    source: str | Path | BinaryIO | TextIO,
    schema: OpportunityColumnSchema,
    max_rows: int | None,
) -> np.ndarray:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows_per_file must be positive")
    values = np.loadtxt(
        source,
        dtype=np.float64,
        usecols=_selected_columns(schema),
        max_rows=max_rows,
        ndmin=2,
    )
    if values.shape[1] != 1 + len(NODE_IDS) * len(CHANNEL_NAMES) + len(LABEL_COLUMNS):
        raise ValueError("OPPORTUNITY selected-column matrix has an invalid shape")
    return values


def _split_indices(group_ranges: list[dict[str, object]]) -> tuple[SplitInfo, dict[str, list[str]]]:
    indices: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    names: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for group in group_ranges:
        subject = int(group["subject"])
        split_name = "train" if subject <= 2 else "val" if subject == 3 else "test"
        indices[split_name].append(
            np.arange(int(group["start"]), int(group["stop"]), dtype=np.int64)
        )
        names[split_name].append(str(group["file_name"]))
    arrays = {
        name: np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        for name, parts in indices.items()
    }
    return SplitInfo(**arrays), names


def _build_dataset(
    records: Iterable[tuple[str, np.ndarray]],
    schema: OpportunityColumnSchema,
    source: dict[str, object],
    evidence_scope: str,
) -> SensorGraphData:
    x_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    label_parts: dict[str, list[np.ndarray]] = {name: [] for name in LABEL_COLUMNS}
    group_ranges: list[dict[str, object]] = []
    offset = 0
    for name, selected in records:
        subject, run = _file_identity(name)
        timestamps = selected[:, 0]
        if not np.all(np.isfinite(timestamps)) or not np.all(timestamps == np.rint(timestamps)):
            raise ValueError(f"OPPORTUNITY timestamps must be finite integer milliseconds: {name}")
        sensor = selected[:, 1 : 1 + len(NODE_IDS) * len(CHANNEL_NAMES)]
        if np.any(np.isinf(sensor)):
            raise ValueError(f"OPPORTUNITY sensor values contain infinity: {name}")
        sensor = sensor.reshape(-1, len(NODE_IDS), len(CHANNEL_NAMES))
        observed = ~np.isnan(sensor)
        x_parts.append(np.where(observed, sensor, 0.0).astype(np.float32))
        mask_parts.append(observed.astype(np.float32))
        timestamp_parts.append(timestamps.astype(np.float64) / 1000.0)
        label_start = 1 + len(NODE_IDS) * len(CHANNEL_NAMES)
        for label_index, label_name in enumerate(LABEL_COLUMNS):
            values = selected[:, label_start + label_index]
            if not np.all(np.isfinite(values)) or not np.all(values == np.rint(values)):
                raise ValueError(f"OPPORTUNITY labels must be finite integers: {name}/{label_name}")
            label_parts[label_name].append(values.astype(np.int64))
        stop = offset + len(selected)
        group_ranges.append(
            {
                "group_id": len(group_ranges),
                "file_name": Path(name).name,
                "subject": subject,
                "run": run,
                "start": offset,
                "stop": stop,
            }
        )
        offset = stop
    if not x_parts:
        raise ValueError("no OPPORTUNITY runs were supplied")
    split, split_groups = _split_indices(group_ranges)
    data = SensorGraphData(
        x=np.concatenate(x_parts),
        mask=np.concatenate(mask_parts),
        timestamps=np.concatenate(timestamp_parts),
        node_ids=list(NODE_IDS),
        channel_names=list(CHANNEL_NAMES),
        coords=None,
        edge_index=None,
        labels={name: np.concatenate(parts) for name, parts in label_parts.items()},
        metadata={
            "dataset": "uci_opportunity_upper_body_imu",
            "source_page": "https://archive.ics.uci.edu/dataset/226/opportunity%2Bactivity%2Brecognition",
            "doi": "10.24432/C5M027",
            "license": "CC BY 4.0",
            "source": source,
            "evidence_scope": evidence_scope,
            "node_construction": "five_native_upper_body_imu_locations",
            "node_column_mapping_1_based": {
                node: [index + 1 for index in columns]
                for node, columns in zip(NODE_IDS, NODE_COLUMN_INDICES, strict=True)
            },
            "actor_feature_columns_1_based": list(ACTOR_FEATURE_COLUMNS),
            "label_columns_1_based": dict(LABEL_COLUMNS),
            "group_ranges": group_ranges,
            "sequence_reset_indices": [int(group["start"]) for group in group_ranges],
            "expected_period_seconds": 1.0 / 30.0,
            "timestamp_storage_unit": "second",
            "split_groups": split_groups,
            "split_strategy": "subject_disjoint_s1_s2_train_s3_val_s4_test",
            "missing_policy": "raw_nan_to_numeric_zero_with_separate_observed_mask",
            "label_provenance": "official_columns_244_to_250_excluded_from_actor_features",
            "coordinate_provenance": "absent",
            "physical_topology_provenance": "absent",
            "topology_claim": "body_locations_are_physical_nodes_but_no_radio_graph_is_measured",
        },
        split=split,
    )
    data.fit_normalization(
        method=NORMALIZATION_METHOD,
        percentile=NORMALIZATION_PERCENTILE,
        q7_target=NORMALIZATION_Q7_TARGET,
    )
    return data


def load_opportunity_fixture(
    files: Iterable[str | Path], column_schema: str | Path, *, max_rows_per_file: int | None = None
) -> SensorGraphData:
    """Load an explicit unbound fixture; this function cannot issue official evidence."""

    paths = sorted((Path(path) for path in files), key=lambda path: _sort_key(path.name))
    schema_path = Path(column_schema)
    schema = parse_opportunity_column_schema(schema_path.read_text(encoding="utf-8"))
    records = [
        (path.name, _read_selected(path, schema, max_rows_per_file)) for path in paths
    ]
    return _build_dataset(
        records,
        schema,
        {"kind": "explicit_fixture_paths", "column_schema": str(schema_path)},
        "in_memory_unbound_fixture",
    )


def _load_official_subjects(
    data_root: str | Path | None,
    subjects: tuple[int, ...],
    evidence_scope: str,
    max_rows_per_file: int | None = None,
) -> SensorGraphData:
    root = opportunity_root(data_root)
    archive_path = root / "_downloads" / ARCHIVE_NAME
    expected_files = official_data_members(subjects)
    member_sha256: dict[str, str] = {}
    opened_member_sha256: dict[str, str] = {}
    with _verified_archive(archive_path) as (archive, archive_stat):
        member_names = archive.namelist()
        if len(member_names) != len(set(member_names)):
            raise ValueError("OPPORTUNITY archive contains duplicate member names")
        members = set(member_names)
        schema_member = f"{ARCHIVE_PREFIX}/column_names.txt"
        legend_member = f"{ARCHIVE_PREFIX}/label_legend.txt"
        missing = sorted(set(expected_files + [schema_member, legend_member]) - members)
        if missing:
            raise ValueError(f"OPPORTUNITY archive is missing official members: {missing}")
        schema_bytes = archive.read(schema_member)
        legend_bytes = archive.read(legend_member)
        schema_sha256 = hashlib.sha256(schema_bytes).hexdigest()
        legend_sha256 = hashlib.sha256(legend_bytes).hexdigest()
        if schema_sha256 != COLUMN_SCHEMA_SHA256:
            raise ValueError("OPPORTUNITY column schema SHA-256 mismatch")
        if legend_sha256 != LABEL_LEGEND_SHA256:
            raise ValueError("OPPORTUNITY label legend SHA-256 mismatch")
        opened_member_sha256[schema_member] = schema_sha256
        opened_member_sha256[legend_member] = legend_sha256
        schema = parse_opportunity_column_schema(schema_bytes.decode("utf-8"))
        records = []
        for member in expected_files:
            member_bytes = archive.read(member)
            digest = hashlib.sha256(member_bytes).hexdigest()
            member_sha256[Path(member).name] = digest
            opened_member_sha256[member] = digest
            selected = _read_selected(io.BytesIO(member_bytes), schema, max_rows_per_file)
            timestamps = selected[:, 0]
            if (
                timestamps[0] != 0
                or (len(timestamps) > 1 and not np.all(np.isin(np.diff(timestamps), (33, 34))))
            ):
                raise ValueError(f"OPPORTUNITY timestamp cadence is unsupported: {member}")
            records.append((Path(member).name, selected))
    data = _build_dataset(
        records,
        schema,
        {
            "kind": "official_uci_archive",
            "archive": f"_downloads/{ARCHIVE_NAME}",
            "archive_size_bytes": archive_stat.st_size,
            "archive_sha256": ARCHIVE_SHA256,
            "column_schema_sha256": COLUMN_SCHEMA_SHA256,
            "label_legend_sha256": LABEL_LEGEND_SHA256,
            "metadata_members": [schema_member, legend_member],
            "metadata_member_sha256": {
                "column_names.txt": schema_sha256,
                "label_legend.txt": legend_sha256,
            },
            "data_members": expected_files,
            "data_member_sha256": member_sha256,
            "opened_members": [schema_member, legend_member, *expected_files],
            "opened_member_sha256": opened_member_sha256,
            "timestamp_column_1_based": 1,
            "timestamp_unit": "millisecond",
            "observed_timestamp_deltas_ms": [33, 34],
        },
        evidence_scope,
    )
    data.metadata["allowed_subjects"] = list(subjects)
    return data


def opportunity_archive_evidence(
    data_root: str | Path | None = None,
) -> dict[str, object]:
    """Revalidate the official archive as a regular file without opening a member."""

    path = opportunity_root(data_root) / "_downloads" / ARCHIVE_NAME
    with _verified_archive(path) as (_, status):
        return {
            "path": str(path.resolve()),
            "size_bytes": status.st_size,
            "sha256": ARCHIVE_SHA256,
        }


def load_opportunity_dataset(
    data_root: str | Path | None = None,
    *,
    max_rows_per_file: int | None = None,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_archive_size_bytes: int = ARCHIVE_SIZE_BYTES,
    normalization_method: str = NORMALIZATION_METHOD,
    normalization_percentile: float = NORMALIZATION_PERCENTILE,
    normalization_q7_target: float = NORMALIZATION_Q7_TARGET,
) -> SensorGraphData:
    """Load all 24 official runs directly from the hash-bound UCI archive."""

    if expected_archive_sha256 != ARCHIVE_SHA256:
        raise ValueError("OPPORTUNITY official archive SHA-256 is unsupported")
    if expected_archive_size_bytes != ARCHIVE_SIZE_BYTES:
        raise ValueError("OPPORTUNITY official archive size is unsupported")
    if (
        normalization_method != NORMALIZATION_METHOD
        or float(normalization_percentile) != NORMALIZATION_PERCENTILE
        or float(normalization_q7_target) != NORMALIZATION_Q7_TARGET
    ):
        raise ValueError("OPPORTUNITY normalization profile is unsupported")
    scope = (
        "official_archive_bound_complete"
        if max_rows_per_file is None
        else "official_archive_bound_row_limited_smoke"
    )
    data = _load_official_subjects(
        data_root, (1, 2, 3, 4), scope, max_rows_per_file=max_rows_per_file
    )
    if max_rows_per_file is None:
        from autorole.data.opportunity_validation import validate_official_opportunity_data

        validate_official_opportunity_data(data)
    return data


def load_opportunity_gate_data(
    data_root: str | Path | None = None, *, phase: str = "train_design"
) -> SensorGraphData:
    """Open only the archive members authorized by the frozen gate phase."""

    subjects = GATE_PHASE_SUBJECTS.get(phase)
    if subjects is None:
        raise ValueError("OPPORTUNITY gate phase is unsupported")
    data = _load_official_subjects(
        data_root, subjects, f"official_archive_bound_gate_{phase}"
    )
    data.metadata["gate_phase"] = phase
    data.metadata["held_out_test_consulted"] = False
    from autorole.data.opportunity_validation import validate_opportunity_gate_data

    validate_opportunity_gate_data(data, phase)
    return data


__all__ = [
    "ARCHIVE_SHA256",
    "ARCHIVE_SIZE_BYTES",
    "ACTOR_FEATURE_COLUMNS",
    "CHANNEL_NAMES",
    "LABEL_COLUMNS",
    "GATE_PHASE_SUBJECTS",
    "NORMALIZATION_METHOD",
    "NORMALIZATION_PERCENTILE",
    "NORMALIZATION_Q7_TARGET",
    "NODE_COLUMN_INDICES",
    "NODE_IDS",
    "OpportunityColumnSchema",
    "load_opportunity_dataset",
    "load_opportunity_fixture",
    "load_opportunity_gate_data",
    "opportunity_archive_evidence",
    "opportunity_root",
    "parse_opportunity_column_schema",
    "official_data_members",
]
