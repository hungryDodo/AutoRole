"""Read-only real-source audit for the N1 v3 acquisition/time-grid design."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Final, Mapping

import numpy as np

from autorole.data.n1_prepared_v3 import INDOOR_NODE_IDS, canonical_sha256
from autorole.data.n1_real_sources import BoundRawRoster, validate_gzip_mirror
from autorole.data.paths import resolve_data_root
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import (
    EXPECTED_CONFIG_RAW_SHA256,
    EXPECTED_CONFIG_SEMANTIC_SHA256,
    GRID_PERIOD_US,
    grid_index,
    intel_split_name,
    load_contract,
    split_name,
)


_INTEL_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_INTEL_TIME = re.compile(r"[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?\Z")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_INT64_MISSING: Final[int] = -1


def _utc_microseconds(value: datetime) -> int:
    delta = value - _EPOCH
    result = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    if result < 0:
        raise ValueError("source timestamp must not precede the Unix epoch")
    return result


def parse_indoor_utc_us(text: str) -> int:
    if not isinstance(text, str) or not text:
        raise ValueError("Indoor timestamp must be non-empty text")
    try:
        value = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError("Indoor timestamp is not RFC3339") from error
    if value.tzinfo is None or value.utcoffset() is None or value.utcoffset().total_seconds() != 0:
        raise ValueError("Indoor timestamp must carry an explicit UTC offset")
    return _utc_microseconds(value.astimezone(timezone.utc))


def parse_intel_utc_us(date: str, time: str) -> int:
    if (
        not isinstance(date, str) or not isinstance(time, str)
        or _INTEL_DATE.fullmatch(date) is None or _INTEL_TIME.fullmatch(time) is None
    ):
        raise ValueError("Intel timestamp must use the frozen ASCII date/time grammar")
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in time else "%Y-%m-%d %H:%M:%S"
    try:
        value = datetime.strptime(f"{date} {time}", fmt).replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise ValueError("Intel timestamp is outside the Gregorian UTC calendar") from error
    return _utc_microseconds(value)


def _decimal(raw: bytes, label: str, *, minimum: int = 0) -> int:
    if not raw or any(byte < 48 or byte > 57 for byte in raw):
        raise ValueError(f"{label} must be canonical unsigned decimal")
    if len(raw) > 1 and raw[0] == 48:
        raise ValueError(f"{label} cannot have leading zeroes")
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{label} is below its frozen minimum")
    return value


def _text(raw: bytes, label: str) -> str:
    import unicodedata

    try:
        value = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} is not UTF-8") from error
    if not value or "\x00" in value or unicodedata.normalize("NFC", value) != value:
        raise ValueError(f"{label} must be non-empty NFC text")
    return value


def _anchor(dataset_id: str) -> Mapping[str, Any]:
    contract = load_contract()
    for anchor in contract["anchors"]:
        if anchor["dataset_id"] == dataset_id:
            return anchor
    raise ValueError("unknown N1 v3 dataset")


def _audit_indoor(roster: BoundRawRoster, anchor: Mapping[str, Any]) -> dict[str, Any]:
    source = roster[anchor["raw_relative_path"]]
    iterator = iter(source.iter_lines())
    try:
        header = next(iterator)
    except StopIteration as error:
        raise ValueError("Indoor source is empty") from error
    if header.sha256 != anchor["header_line_bytes_sha256"]:
        raise ValueError("Indoor header bytes changed")
    columns = header.data.rstrip(b"\r\n").split(b",")
    names = [value.decode("utf-8-sig") for value in columns]
    expected = ["" if name == "Unnamed: 0" else name for name in anchor["metadata_fields"]]
    try:
        timestamp_index, acquisition_index, node_index = (names.index(name) for name in expected)
    except ValueError as error:
        raise ValueError("Indoor metadata columns changed") from error

    by_acquisition: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    timestamp_owners: dict[int, set[str]] = defaultdict(set)
    cells: set[tuple[str, int, str]] = set()
    nodes: set[str] = set()
    row_count = 0
    for physical in iterator:
        fields = physical.data.rstrip(b"\r\n").split(b",")
        if len(fields) != len(columns):
            raise ValueError("Indoor CSV row width changed")
        timestamp = parse_indoor_utc_us(_text(fields[timestamp_index], "Indoor timestamp"))
        acquisition = _text(fields[acquisition_index], "Indoor acquisition")
        node = _text(fields[node_index], "Indoor node")
        if node not in INDOOR_NODE_IDS:
            raise ValueError("Indoor source contains a node outside the frozen roster")
        cell = (acquisition, timestamp, node)
        if cell in cells:
            raise ValueError("Indoor source contains a duplicate acquisition/time/node cell")
        cells.add(cell)
        nodes.add(node)
        by_acquisition[acquisition][timestamp] += 1
        timestamp_owners[timestamp].add(acquisition)
        row_count += 1
    if tuple(sorted(nodes)) != INDOOR_NODE_IDS:
        raise ValueError("Indoor real node roster changed")
    ambiguous = {timestamp for timestamp, owners in timestamp_owners.items() if len(owners) > 1}
    ambiguous_rows = sum(
        count for time_rows in by_acquisition.values()
        for timestamp, count in time_rows.items() if timestamp in ambiguous
    )
    groups: list[tuple[str, int]] = []
    ordinal = 0
    for acquisition in sorted(by_acquisition):
        current: list[int] = []
        for timestamp in sorted(by_acquisition[acquisition]):
            if timestamp in ambiguous:
                if current:
                    group_id = f"{anchor['raw_relative_path']}\x1f{acquisition}\x1f{ordinal}"
                    groups.append((group_id, len(current))); ordinal += 1; current = []
                continue
            if current and timestamp - current[-1] != 10_000_000:
                group_id = f"{anchor['raw_relative_path']}\x1f{acquisition}\x1f{ordinal}"
                groups.append((group_id, len(current))); ordinal += 1; current = []
            current.append(timestamp)
        if current:
            group_id = f"{anchor['raw_relative_path']}\x1f{acquisition}\x1f{ordinal}"
            groups.append((group_id, len(current))); ordinal += 1
    summary = {
        "structural_row_count": row_count,
        "ambiguous_cross_acquisition_timestamp_count": len(ambiguous),
        "ambiguous_row_count": ambiguous_rows,
        "retained_row_count": row_count - ambiguous_rows,
        "group_count": len(groups),
        "groups_with_windows": sum(length >= 32 for _, length in groups),
        "window_count": sum(max(0, (length - 32) // 8 + 1) for _, length in groups),
    }
    if summary != anchor["source_audit"]:
        raise ValueError("Indoor real metadata audit differs from the frozen v3 contract")
    return {
        "source_audit": summary,
        "split_group_counts": dict(sorted(Counter(split_name(group) for group, _ in groups).items())),
        "split_window_counts": {
            split: sum(max(0, (length - 32) // 8 + 1) for group, length in groups
                       if split_name(group) == split)
            for split in ("train", "val", "test")
        },
    }


def _intel_structural(fields: list[bytes]) -> tuple[int, int, int] | None:
    if len(fields) != 8:
        return None
    try:
        timestamp = parse_intel_utc_us(fields[0].decode("ascii"), fields[1].decode("ascii"))
        epoch = _decimal(fields[2], "Intel epoch")
        mote = _decimal(fields[3], "Intel mote", minimum=1)
    except (UnicodeDecodeError, ValueError):
        return None
    return (timestamp, epoch, mote) if mote <= 54 else None


def _intel_grid_summary(occupied: list[int], counts: Mapping[int, int]) -> dict[str, Any]:
    if not occupied or occupied != sorted(set(occupied)):
        raise ValueError("occupied Intel bins must be unique ascending")
    segments: list[list[int]] = []
    for index in occupied:
        if type(index) is not int or index < 0 or index not in counts:
            raise ValueError("occupied Intel bin/count roster is malformed")
        count = counts[index]
        if type(count) is not int or count <= 0 or count > 54:
            raise ValueError("Intel occupied-bin cell count is invalid")
        if not segments or index != segments[-1][-1] + 1:
            segments.append([])
        segments[-1].append(index)
    retained_cells = sum(
        counts[index]
        for segment in segments
        for index in segment[:(len(segment) // 512) * 512]
    )
    blocks = sum(len(segment) // 512 for segment in segments)
    return {
        "occupied_bin_count": len(occupied),
        "contiguous_segment_count": len(segments),
        "segment_bin_counts": [len(segment) for segment in segments],
        "complete_block_count": blocks,
        "retained_bin_count": blocks * 512,
        "retained_cell_count": retained_cells,
        "dropped_tail_bin_count": sum(len(segment) % 512 for segment in segments),
        "window_count": blocks * 29,
    }


def _audit_intel(roster: BoundRawRoster, anchor: Mapping[str, Any]) -> dict[str, Any]:
    source = roster["data.txt"]
    physical = eligible = excluded = 0
    minimum_bin: int | None = None
    maximum_bin: int | None = None
    for row in source.iter_lines():
        physical += 1
        parsed = _intel_structural(row.data.split())
        if parsed is None:
            excluded += 1
            continue
        eligible += 1
        index = grid_index(parsed[0])
        minimum_bin = index if minimum_bin is None else min(minimum_bin, index)
        maximum_bin = index if maximum_bin is None else max(maximum_bin, index)
    if minimum_bin is None or maximum_bin is None:
        raise ValueError("Intel v3 source has no structurally eligible rows")
    shape = (maximum_bin - minimum_bin + 1, 54)
    with tempfile.TemporaryDirectory(prefix="autorole-n1-v3-grid-") as temporary:
        base = Path(temporary)
        residual = np.memmap(base / "residual.i4", mode="w+", dtype=np.int32, shape=shape)
        offset = np.memmap(base / "offset.i8", mode="w+", dtype=np.int64, shape=shape)
        residual.fill(0); offset.fill(_INT64_MISSING)
        duplicates = 0
        for row in source.iter_lines():
            parsed = _intel_structural(row.data.split())
            if parsed is None:
                continue
            timestamp, _, mote = parsed
            index = grid_index(timestamp)
            position = (index - minimum_bin, mote - 1)
            candidate_residual = timestamp - index * GRID_PERIOD_US
            prior_offset = int(offset[position])
            if prior_offset == _INT64_MISSING:
                residual[position] = candidate_residual
                offset[position] = row.offset
                continue
            duplicates += 1
            old_residual = int(residual[position])
            old_score = (abs(old_residual - GRID_PERIOD_US // 2), old_residual, prior_offset)
            new_score = (
                abs(candidate_residual - GRID_PERIOD_US // 2), candidate_residual, row.offset,
            )
            if new_score < old_score:
                residual[position] = candidate_residual
                offset[position] = row.offset
        counts_array = np.zeros(shape[0], dtype=np.uint8)
        selected_cells = 0
        for start in range(0, shape[0], 4096):
            stop = min(start + 4096, shape[0])
            chunk_counts = np.count_nonzero(offset[start:stop] >= 0, axis=1)
            counts_array[start:stop] = chunk_counts
            selected_cells += int(chunk_counts.sum())
        occupied_local = np.flatnonzero(counts_array).tolist()
        occupied = [minimum_bin + int(index) for index in occupied_local]
        counts = {minimum_bin + int(index): int(counts_array[index]) for index in occupied_local}
        grid = _intel_grid_summary(occupied, counts)
        spool_bytes = int(residual.size * residual.dtype.itemsize + offset.size * offset.dtype.itemsize)
        del counts_array, residual, offset
    group_ids = [
        (segment, f"data.txt\x1ftime_grid_30s\x1f{segment}\x1f{block}")
        for segment, length in enumerate(grid["segment_bin_counts"])
        for block in range(length // 512)
    ]
    split_groups = Counter(intel_split_name(segment) for segment, _ in group_ids)
    split_windows = {
        split: split_groups[split] * 29 for split in ("train", "val", "test")
    }
    summary = {
        "physical_row_count": physical,
        "structurally_eligible_row_count": eligible,
        "structurally_excluded_row_count": excluded,
        "selected_cell_count": selected_cells,
        "duplicate_rows_dropped": duplicates,
        **{key: grid[key] for key in (
            "occupied_bin_count", "contiguous_segment_count", "complete_block_count",
            "retained_bin_count", "dropped_tail_bin_count", "retained_cell_count", "window_count",
        )},
        "split_complete_block_counts": {
            split: split_groups[split] for split in ("train", "val", "test")
        },
        "split_window_counts": split_windows,
    }
    if summary != anchor["source_audit"]:
        raise ValueError("Intel real metadata audit differs from the frozen v3 contract")
    return {
        "source_audit": summary,
        "split_group_counts": dict(sorted(split_groups.items())),
        "split_window_counts": split_windows,
        "temporary_grid_spool_bytes": spool_bytes,
        "temporary_grid_spools_deleted_before_return": True,
        "gzip_mirror": validate_gzip_mirror(roster["data.txt.gz"], source),
    }


def audit_real_timebase_v3(dataset_id: str, *, data_root: Path | None = None) -> dict[str, Any]:
    """Audit canonical raw metadata and return a deterministic, write-free report."""

    anchor = _anchor(dataset_id)
    configured = resolve_data_root().resolve()
    if data_root is not None and Path(data_root).resolve() != configured:
        raise ValueError("N1 v3 audit accepts only the configured canonical data root")
    raw_root = configured / anchor["raw_root_name"]
    entries = (
        [{"relative_path": anchor["raw_relative_path"], "sha256": anchor["raw_sha256"]}]
        if dataset_id == "indoor_fire" else anchor["raw_files"]
    )
    with BoundRawRoster(raw_root, entries) as roster:
        detail = _audit_indoor(roster, anchor) if dataset_id == "indoor_fire" else _audit_intel(roster, anchor)
        roster.verify()
        report: dict[str, Any] = {
            "schema": "autorole.n1.real-timebase-v3-audit.v1",
            "dataset_id": dataset_id,
            "evidence_class": "canonical_descriptor_bound_real_source_metadata_audit",
            "real_source_bound": True,
            "preparation_plan_emitted": False,
            "materialization_authorized": False,
            "training_authorized": False,
            "mode": "source_read_only_with_deleted_temporary_metadata_spool",
            "execute_authorized": False,
            "payload_values_parsed": False,
            "labels_parsed": False,
            "test_semantics_accessed": False,
            "persistent_writes_performed": False,
            "contract_raw_sha256": EXPECTED_CONFIG_RAW_SHA256,
            "contract_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
            "source_identities": roster.identity_manifest(),
            **detail,
            "claim": "real_timebase_metadata_matches_frozen_v3_design",
        }
        report["report_sha256"] = canonical_sha256(report)
        return report


__all__ = [
    "_intel_grid_summary", "audit_real_timebase_v3", "parse_indoor_utc_us",
    "parse_intel_utc_us",
]
