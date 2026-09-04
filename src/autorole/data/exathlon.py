"""Strict Exathlon loader for bounded multi-node calibration pilots."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
import zipfile

import numpy as np
import pandas as pd
import yaml


NODE_IDS = (5, 6, 7, 8)
CPU_COLUMNS = tuple(f"node{node}_CPU_ALL_Idle%" for node in NODE_IDS)
PROCESS_FAILURE_TYPES = frozenset({"driver_failure", "executor_failure"})
KNOWN_TARGET_TYPES = PROCESS_FAILURE_TYPES | {"cpu_contention"}


@dataclass(frozen=True)
class ExathlonInterval:
    anomaly_type: str
    start_s: int
    end_s: int

    def __post_init__(self) -> None:
        if self.anomaly_type not in KNOWN_TARGET_TYPES or self.end_s < self.start_s:
            raise ValueError("Exathlon target interval is invalid")


@dataclass(frozen=True)
class ExathlonCase:
    case_id: str
    trace_name: str
    timestamps_s: np.ndarray
    cpu_idle_percent: np.ndarray
    commissioning_mask: np.ndarray
    target_mask: np.ndarray
    unknown_mask: np.ndarray
    evaluation_mask: np.ndarray
    target_intervals: tuple[ExathlonInterval, ...]
    archive_sha256: str
    missing_sentinel_count: int
    timestamp_gap_count: int
    exact_duplicate_timestamp_count: int = 0

    def __post_init__(self) -> None:
        steps = len(self.timestamps_s)
        if self.cpu_idle_percent.shape != (steps, len(NODE_IDS)):
            raise ValueError("Exathlon CPU matrix shape is invalid")
        for mask in (
            self.commissioning_mask,
            self.target_mask,
            self.unknown_mask,
            self.evaluation_mask,
        ):
            if mask.shape != (steps,) or mask.dtype != np.bool_:
                raise ValueError("Exathlon mask shape or dtype is invalid")
        if np.any(self.commissioning_mask & (self.target_mask | self.unknown_mask)):
            raise ValueError("Exathlon commissioning interval intersects an official interval")
        if np.any(self.evaluation_mask & self.unknown_mask) or np.any(
            self.evaluation_mask & self.commissioning_mask
        ):
            raise ValueError("Exathlon evaluation mask leaks excluded rows")
        if not np.all(self.evaluation_mask[self.target_mask]):
            raise ValueError("Exathlon evaluation mask drops target rows")
        for value in (
            self.timestamps_s,
            self.cpu_idle_percent,
            self.commissioning_mask,
            self.target_mask,
            self.unknown_mask,
            self.evaluation_mask,
        ):
            value.setflags(write=False)


@dataclass(frozen=True)
class ExathlonData:
    cases: tuple[ExathlonCase, ...]
    source_manifest: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.cases or len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("Exathlon data must contain a nonempty unique case roster")


def exathlon_root(data_root: str | Path) -> Path:
    return Path(data_root).expanduser().resolve() / "exathlon"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    header = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(header + raw, usedforsecurity=False).hexdigest()


def _safe_member(archive: zipfile.ZipFile, basename: str) -> zipfile.ZipInfo:
    matches = []
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe Exathlon ZIP member: {member.filename}")
        if not member.is_dir() and path.name == basename:
            matches.append(member)
    if len(matches) != 1:
        raise ValueError(f"Exathlon ZIP must contain exactly one {basename}")
    return matches[0]


def _read_csv_from_zip(path: Path, basename: str, **kwargs: Any) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        member = _safe_member(archive, basename)
        with archive.open(member) as stream:
            return pd.read_csv(io.BytesIO(stream.read()), **kwargs)


def _source_rows(config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    source_path = Path(str(config["source"]["source_catalog"]))
    catalog = yaml.safe_load(source_path.read_text(encoding="utf-8"))["datasets"]["exathlon"]
    rows = {str(row["name"]): row for row in catalog["files"]}
    if len(rows) != len(catalog["files"]) or "ground_truth" not in rows:
        raise ValueError("Exathlon source catalog roster changed")
    return catalog, rows


def _as_integer_seconds(values: pd.Series, label: str) -> np.ndarray:
    raw = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
        raise ValueError(f"Exathlon {label} timestamps must be finite integer seconds")
    result = raw.astype(np.int64)
    if len(result) < 2 or np.any(np.diff(result) <= 0):
        raise ValueError(f"Exathlon {label} timestamps must be strictly increasing")
    return result


def _normalize_trace_rows(
    frame: pd.DataFrame,
    label: str,
) -> tuple[np.ndarray, pd.DataFrame, int]:
    raw_timestamps = pd.to_numeric(frame["t"], errors="raise").to_numpy(dtype=np.float64)
    if (
        len(raw_timestamps) < 2
        or not np.all(np.isfinite(raw_timestamps))
        or not np.all(raw_timestamps == np.floor(raw_timestamps))
    ):
        raise ValueError(f"Exathlon {label} timestamps must be finite integer seconds")
    deltas = np.diff(raw_timestamps)
    if np.any(deltas < 0):
        raise ValueError(f"Exathlon {label} timestamps move backwards")
    raw_cpu = frame.loc[:, CPU_COLUMNS].apply(pd.to_numeric, errors="raise")
    duplicate_rows = np.concatenate(([False], deltas == 0))
    payload = raw_cpu.to_numpy(dtype=np.float64)
    for index in np.flatnonzero(duplicate_rows):
        if not np.array_equal(payload[index], payload[index - 1], equal_nan=True):
            raise ValueError(f"Exathlon {label} duplicate timestamp payloads conflict")
    keep = ~duplicate_rows
    timestamps = _as_integer_seconds(pd.Series(raw_timestamps[keep]), label)
    return timestamps, raw_cpu.iloc[keep].reset_index(drop=True), int(np.sum(duplicate_rows))


def _interval_rows(
    labels: pd.DataFrame,
    trace_name: str,
    target_types: frozenset[str],
) -> tuple[tuple[ExathlonInterval, ...], tuple[tuple[int, int], ...]]:
    rows = labels.loc[labels["trace_name"].eq(trace_name)]
    if (
        not target_types
        or not target_types <= KNOWN_TARGET_TYPES
        or rows.empty
        or not set(rows["anomaly_type"]).issubset(target_types | {"unknown"})
    ):
        raise ValueError(f"Exathlon labels for {trace_name} are missing or unexpected")
    targets: list[ExathlonInterval] = []
    unknown: list[tuple[int, int]] = []
    for row in rows.itertuples(index=False):
        start = int(row.root_cause_start)
        end_value = row.extended_effect_end
        end = int(row.root_cause_end if pd.isna(end_value) else end_value)
        if end < start:
            raise ValueError("Exathlon interval ends before it starts")
        if row.anomaly_type in target_types:
            targets.append(ExathlonInterval(str(row.anomaly_type), start, end))
        else:
            unknown.append((start, end))
    if not targets:
        raise ValueError(f"Exathlon trace {trace_name} lacks target failures")
    return tuple(sorted(targets, key=lambda row: row.start_s)), tuple(sorted(unknown))


def _mask(timestamps: np.ndarray, intervals: tuple[tuple[int, int], ...]) -> np.ndarray:
    result = np.zeros(len(timestamps), dtype=bool)
    for start, end in intervals:
        result |= (timestamps >= start) & (timestamps <= end)
    return result


def _load_case(
    root: Path,
    case_cfg: Mapping[str, Any],
    source_row: Mapping[str, Any],
    labels: pd.DataFrame,
    commissioning_seconds: int,
    target_types: frozenset[str],
) -> ExathlonCase:
    trace_name = str(case_cfg["trace"])
    archive = root / str(source_row["destination"])
    if not archive.is_file() or archive.is_symlink():
        raise FileNotFoundError(archive)
    digest = _sha256(archive)
    expected_sha256 = case_cfg.get("archive_sha256")
    expected_git_blob = case_cfg.get("archive_git_blob_sha1")
    if (expected_sha256 is None) == (expected_git_blob is None):
        raise ValueError(f"Exathlon case must bind one archive identity: {trace_name}")
    case_identity_matches = (
        digest == expected_sha256
        if expected_sha256 is not None
        else _git_blob_sha1(archive) == expected_git_blob
    )
    if not case_identity_matches or digest != source_row["sha256"]:
        raise ValueError(f"Exathlon archive identity changed: {trace_name}")
    if archive.stat().st_size != int(source_row["bytes"]):
        raise ValueError(f"Exathlon archive size changed: {trace_name}")
    frame = _read_csv_from_zip(
        archive,
        f"{trace_name}.csv",
        usecols=["t", *CPU_COLUMNS],
    )
    timestamps, raw_cpu, duplicate_count = _normalize_trace_rows(frame, trace_name)
    missing = raw_cpu.eq(-1.0)
    cpu = raw_cpu.mask(missing).ffill()
    values = cpu.to_numpy(dtype=np.float64)
    if (
        values.shape != (len(timestamps), 4)
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or np.any(values > 100.0)
    ):
        raise ValueError(f"Exathlon CPU values remain missing or invalid: {trace_name}")
    targets, unknown_intervals = _interval_rows(labels, trace_name, target_types)
    target_pairs = tuple((row.start_s, row.end_s) for row in targets)
    target_mask = _mask(timestamps, target_pairs)
    unknown_mask = _mask(timestamps, unknown_intervals)
    commissioning = timestamps < timestamps[0] + commissioning_seconds
    if not np.any(commissioning) or np.any(commissioning & (target_mask | unknown_mask)):
        raise ValueError(f"Exathlon commissioning boundary is not clean: {trace_name}")
    if np.any(target_mask & unknown_mask) or not np.any(target_mask):
        raise ValueError(f"Exathlon target and unknown labels overlap or vanish: {trace_name}")
    evaluation = ~commissioning & ~unknown_mask
    return ExathlonCase(
        case_id=str(case_cfg["case_id"]),
        trace_name=trace_name,
        timestamps_s=timestamps,
        cpu_idle_percent=values,
        commissioning_mask=commissioning,
        target_mask=target_mask,
        unknown_mask=unknown_mask,
        evaluation_mask=evaluation,
        target_intervals=targets,
        archive_sha256=digest,
        missing_sentinel_count=int(missing.to_numpy().sum()),
        timestamp_gap_count=int(np.sum(np.diff(timestamps) != 1)),
        exact_duplicate_timestamp_count=duplicate_count,
    )


def load_exathlon_cases(
    data_root: str | Path,
    config: Mapping[str, Any],
) -> ExathlonData:
    root = exathlon_root(data_root)
    catalog, source_rows = _source_rows(config)
    truth_row = source_rows["ground_truth"]
    truth_archive = root / str(truth_row["destination"])
    if _sha256(truth_archive) != truth_row["sha256"]:
        raise ValueError("Exathlon ground-truth archive identity changed")
    labels = _read_csv_from_zip(truth_archive, "ground_truth.csv")
    required_labels = {
        "trace_name",
        "anomaly_type",
        "root_cause_start",
        "root_cause_end",
        "extended_effect_end",
    }
    if not required_labels <= set(labels):
        raise ValueError("Exathlon ground-truth columns changed")
    rows_by_trace = {
        Path(str(row["destination"])).stem: row
        for name, row in source_rows.items()
        if name != "ground_truth"
    }
    target_types = frozenset(map(str, config["data_semantics"]["target_anomaly_types"]))
    cases = []
    for case_cfg in config["cases"]:
        trace_name = str(case_cfg["trace"])
        if trace_name not in rows_by_trace:
            raise ValueError(f"Exathlon source catalog lacks {trace_name}")
        cases.append(
            _load_case(
                root,
                case_cfg,
                rows_by_trace[trace_name],
                labels,
                int(config["data_semantics"]["commissioning_duration_seconds"]),
                target_types,
            )
        )
    return ExathlonData(
        tuple(cases),
        {
            "title": catalog["title"],
            "source_page": catalog["source_page"],
            "rights_note": catalog["rights_note"],
            "ground_truth_sha256": truth_row["sha256"],
        },
    )


def load_exathlon_process_failure_cases(
    data_root: str | Path,
    config: Mapping[str, Any],
) -> ExathlonData:
    data = load_exathlon_cases(data_root, config)
    target_types = frozenset(map(str, config["data_semantics"]["target_anomaly_types"]))
    if target_types != PROCESS_FAILURE_TYPES or len(data.cases) != 6:
        raise ValueError("Exathlon process-failure pilot roster changed")
    return data


__all__ = [
    "CPU_COLUMNS",
    "KNOWN_TARGET_TYPES",
    "NODE_IDS",
    "PROCESS_FAILURE_TYPES",
    "ExathlonCase",
    "ExathlonData",
    "ExathlonInterval",
    "exathlon_root",
    "load_exathlon_cases",
    "load_exathlon_process_failure_cases",
]
