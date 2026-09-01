"""Strict source-bound FlockLab SKY traces for cross-month link evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import io
from pathlib import Path, PurePosixPath
import stat
from typing import Mapping
import zipfile

import numpy as np

from autorole.data.source_file import verified_regular_file


CSV_FIELDS = (
    "date_time", "test_number", "rf_channel", "tx_power", "payload", "host_id",
    "random_seed", "snd_id", "rcv_id", "rcv_total", "rcv_stream",
)
JULY_NODE_IDS = (
    1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 22,
    23, 24, 25, 26, 27, 28, 32, 33,
)
OCTOBER_NODE_IDS = (
    1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 22,
    23, 24, 25, 26, 27, 28, 31, 32, 33,
)
# Nodes present in every complete October test and in July. Nodes 7 and 14 occur in
# only two October tests; node 31 is new in October. This roster uses structure only.
JULY_OCTOBER_COMMON_NODE_IDS = (
    1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24,
    25, 26, 27, 28, 32, 33,
)


@dataclass(frozen=True)
class FlockLabArchiveSpec:
    month: str
    archive_name: str
    archive_sha256: str
    archive_bytes: int
    member_sizes: Mapping[str, int]
    sky_member: str
    other_member: str
    full_node_ids: tuple[int, ...]
    raw_tests: int
    blank_rows: int
    partial_rows: int
    duplicate_edge_rows: int
    stream_total_disagreements: int


JULY_SPEC = FlockLabArchiveSpec(
    month="2019-07",
    archive_name="2019-07_preprocessed_all.zip",
    archive_sha256="bb1f4d2f7a58c70b2a83c43d10ff24e100bcead0fd1684c650dffc83573b7298",
    archive_bytes=13_660_728,
    member_sizes={
        "2019-07/": 0,
        "2019-07/2019-07_FlockLab_dpp-cc430.csv": 134_252_842,
        "2019-07/2019-07_FlockLab_sky.csv": 145_618_333,
    },
    sky_member="2019-07/2019-07_FlockLab_sky.csv",
    other_member="2019-07/2019-07_FlockLab_dpp-cc430.csv",
    full_node_ids=JULY_NODE_IDS,
    raw_tests=223,
    blank_rows=1_300,
    partial_rows=0,
    duplicate_edge_rows=792_350,
    stream_total_disagreements=0,
)
OCTOBER_SPEC = FlockLabArchiveSpec(
    month="2019-10",
    archive_name="2019-10_preprocessed_all.zip",
    archive_sha256="33ab7b3ade093e5203ede956f695ff1cb2314876f3f5bff4ca7a93d1ad40208b",
    archive_bytes=4_332_269,
    member_sizes={
        "2019-10/": 0,
        "2019-10/2019-10_FlockLab_dpp-cc430.csv": 40_206_813,
        "2019-10/2019-10_FlockLab_sky.csv": 40_591_266,
    },
    sky_member="2019-10/2019-10_FlockLab_sky.csv",
    other_member="2019-10/2019-10_FlockLab_dpp-cc430.csv",
    full_node_ids=OCTOBER_NODE_IDS,
    raw_tests=131,
    blank_rows=0,
    partial_rows=21_178,
    duplicate_edge_rows=175_512,
    stream_total_disagreements=11,
)
NOVEMBER_SPEC = FlockLabArchiveSpec(
    month="2019-11",
    archive_name="2019-11_preprocessed_all.zip",
    archive_sha256="6f6c2a75e1f20c61adc8e3b704b655079fa1d6cf3ae5ed0bb55e7e065300ec71",
    archive_bytes=2_819_619,
    member_sizes={
        "2019-11/": 0,
        "2019-11/2019-11_FlockLab_dpp-cc430.csv": 25_681_307,
        "2019-11/2019-11_FlockLab_sky.csv": 26_184_219,
    },
    sky_member="2019-11/2019-11_FlockLab_sky.csv",
    other_member="2019-11/2019-11_FlockLab_dpp-cc430.csv",
    full_node_ids=OCTOBER_NODE_IDS,
    raw_tests=109,
    blank_rows=0,
    partial_rows=11_606,
    duplicate_edge_rows=97_576,
    stream_total_disagreements=0,
)
DECEMBER_SPEC = FlockLabArchiveSpec(
    month="2019-12",
    archive_name="2019-12_preprocessed_all.zip",
    archive_sha256="ac2eea03abcb8ccfc68827c62856d4d5fed3eef83dcd392d72c12c9918e1fb82",
    archive_bytes=2_820_597,
    member_sizes={
        "2019-12/": 0,
        "2019-12/2019-12_FlockLab_dpp-cc430.csv": 27_236_961,
        "2019-12/2019-12_FlockLab_sky.csv": 27_039_277,
    },
    sky_member="2019-12/2019-12_FlockLab_sky.csv",
    other_member="2019-12/2019-12_FlockLab_dpp-cc430.csv",
    full_node_ids=OCTOBER_NODE_IDS,
    raw_tests=101,
    blank_rows=0,
    partial_rows=80,
    duplicate_edge_rows=103_088,
    stream_total_disagreements=0,
)


@dataclass(frozen=True)
class FlockLabSkyTrace:
    timestamps: tuple[datetime, ...]
    test_ids: tuple[int, ...]
    node_ids: tuple[int, ...]
    prr: np.ndarray
    audit: dict[str, object]

    def __post_init__(self) -> None:
        expected = (len(self.test_ids), len(self.node_ids), len(self.node_ids))
        if self.prr.shape != expected or len(self.timestamps) != len(self.test_ids):
            raise ValueError("FlockLab SKY trace arrays are not aligned")
        if not np.all(np.isfinite(self.prr)) or np.any((self.prr < 0) | (self.prr > 1)):
            raise ValueError("FlockLab SKY PRR values are invalid")
        self.prr.setflags(write=False)


def _audit_members(archive: zipfile.ZipFile, expected: Mapping[str, int]) -> None:
    members = archive.infolist()
    names = [member.filename for member in members]
    if len(names) != len(set(names)) or set(names) != set(expected):
        raise ValueError("FlockLab archive member roster mismatch")
    for member in members:
        path = PurePosixPath(member.filename)
        mode = member.external_attr >> 16
        if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(mode):
            raise ValueError(f"unsafe FlockLab member: {member.filename}")
        if member.file_size != int(expected[member.filename]):
            raise ValueError(f"FlockLab member size mismatch: {member.filename}")


def _required_int(row: dict[str, str | None], field: str, line: int) -> int:
    raw = row.get(field)
    if raw in (None, ""):
        raise ValueError(f"missing {field} on FlockLab line {line}")
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"invalid {field} on FlockLab line {line}") from error


def _timestamp(raw: str, line: int) -> datetime:
    try:
        return datetime.strptime(raw, "%Y-%m-%dT%H:%M:%S%z")
    except ValueError as error:
        raise ValueError(f"invalid FlockLab timestamp on line {line}") from error


def _parse_sky(
    stream: io.TextIOBase,
    spec: FlockLabArchiveSpec,
    required_node_ids: tuple[int, ...],
    *,
    expected_retained_tests: int,
) -> FlockLabSkyTrace:
    reader = csv.DictReader(stream)
    if tuple(reader.fieldnames or ()) != CSV_FIELDS:
        raise ValueError("FlockLab SKY CSV header mismatch")
    rows: dict[int, dict[tuple[int, int], tuple[int, str]]] = {}
    metadata: dict[int, tuple[datetime, int, int, int, int]] = {}
    all_nodes: set[int] = set()
    blank_rows = partial_rows = duplicate_rows = disagreements = valid_rows = 0
    partial_tests: set[int] = set()
    blank_tests: set[int] = set()
    edge_fields = ("snd_id", "rcv_id", "rcv_total", "rcv_stream")
    for line, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(f"extra columns on FlockLab line {line}")
        test = _required_int(row, "test_number", line)
        edge_values = [row.get(field) for field in edge_fields]
        if all(value in (None, "") for value in edge_values):
            blank_rows += 1
            blank_tests.add(test)
            continue
        if any(value in (None, "") for value in edge_values):
            partial_rows += 1
            partial_tests.add(test)
            continue
        bits = str(row["rcv_stream"])
        if len(bits) < 100:
            partial_rows += 1
            partial_tests.add(test)
            continue
        if len(bits) != 100 or set(bits) - {"0", "1"}:
            raise ValueError(f"invalid FlockLab stream on line {line}")
        row_metadata = (
            _timestamp(str(row["date_time"]), line),
            _required_int(row, "rf_channel", line),
            _required_int(row, "tx_power", line),
            _required_int(row, "payload", line),
            _required_int(row, "random_seed", line),
        )
        if row_metadata[1:4] != (26, 0, 8):
            raise ValueError(f"unexpected FlockLab SKY configuration on line {line}")
        if metadata.setdefault(test, row_metadata) != row_metadata:
            raise ValueError(f"inconsistent FlockLab metadata for test {test}")
        source = _required_int(row, "snd_id", line)
        receiver = _required_int(row, "rcv_id", line)
        total = _required_int(row, "rcv_total", line)
        unique_total = bits.count("1")
        if source == receiver or not unique_total <= total <= 100:
            raise ValueError(f"invalid FlockLab edge outcome on line {line}")
        disagreements += int(total != unique_total)
        edge = (source, receiver)
        value = (total, bits)
        prior = rows.setdefault(test, {}).setdefault(edge, value)
        if prior != value:
            raise ValueError(f"conflicting duplicate FlockLab edge {test}/{edge}")
        duplicate_rows += int(prior is not value)
        all_nodes.update(edge)
        valid_rows += 1
    actual_counts = (
        len(rows), blank_rows, partial_rows, duplicate_rows, disagreements,
    )
    expected_counts = (
        spec.raw_tests, spec.blank_rows, spec.partial_rows,
        spec.duplicate_edge_rows, spec.stream_total_disagreements,
    )
    if actual_counts != expected_counts or tuple(sorted(all_nodes)) != spec.full_node_ids:
        raise ValueError("FlockLab source audit does not match the frozen archive spec")
    if blank_tests - set(rows) or partial_tests - set(rows) or set(rows) != set(metadata):
        raise ValueError("FlockLab test accounting is inconsistent")
    if (
        tuple(required_node_ids) != tuple(sorted(required_node_ids))
        or len(required_node_ids) != len(set(required_node_ids))
        or not set(required_node_ids) <= all_nodes
    ):
        raise ValueError("FlockLab required node roster is invalid")
    ordered_all = sorted(rows, key=lambda test: metadata[test][0])
    all_times = tuple(metadata[test][0] for test in ordered_all)
    if len(set(all_times)) != len(all_times) or any(
        right <= left for left, right in zip(all_times, all_times[1:])
    ):
        raise ValueError("FlockLab timestamps are not strictly increasing")
    expected_edges = {
        (source, receiver)
        for source in required_node_ids
        for receiver in required_node_ids
        if source != receiver
    }
    retained = tuple(test for test in ordered_all if expected_edges <= set(rows[test]))
    dropped = tuple(test for test in ordered_all if test not in set(retained))
    if len(retained) != expected_retained_tests:
        raise ValueError("FlockLab retained complete-test count mismatch")
    node_index = {node: index for index, node in enumerate(required_node_ids)}
    prr = np.empty((len(retained), len(required_node_ids), len(required_node_ids)))
    for time_index, test in enumerate(retained):
        prr[time_index].fill(1.0)
        for (source, receiver), (total, _) in rows[test].items():
            if source in node_index and receiver in node_index:
                prr[time_index, node_index[source], node_index[receiver]] = total / 100.0
    timestamps = tuple(metadata[test][0] for test in retained)
    gaps = [int((right - left).total_seconds()) for left, right in zip(timestamps, timestamps[1:])]
    return FlockLabSkyTrace(
        timestamps=timestamps,
        test_ids=retained,
        node_ids=required_node_ids,
        prr=prr,
        audit={
            "month": spec.month,
            "archive_sha256": spec.archive_sha256,
            "archive_bytes": spec.archive_bytes,
            "opened_member": spec.sky_member,
            "unopened_member": spec.other_member,
            "full_archive_node_ids": list(spec.full_node_ids),
            "node_ids": list(required_node_ids),
            "raw_tests": spec.raw_tests,
            "retained_tests": len(retained),
            "dropped_incomplete_test_ids": list(dropped),
            "directed_edges_per_test": len(expected_edges),
            "valid_csv_rows": valid_rows,
            "blank_rows": blank_rows,
            "partial_rows": partial_rows,
            "duplicate_edge_rows": duplicate_rows,
            "stream_total_disagreement_rows": disagreements,
            "tests_with_blank_rows": sorted(blank_tests),
            "tests_with_partial_rows": sorted(partial_tests),
            "gap_seconds": gaps,
            "rights": "CC BY 4.0; Zenodo record 3731498",
        },
    )


def load_flocklab_sky_trace(
    data_root: str | Path,
    spec: FlockLabArchiveSpec,
    required_node_ids: tuple[int, ...],
    *,
    expected_retained_tests: int,
) -> FlockLabSkyTrace:
    archive_path = Path(data_root) / "flocklab_link_quality" / "_downloads" / spec.archive_name
    with verified_regular_file(
        archive_path,
        expected_sha256=spec.archive_sha256,
        expected_size_bytes=spec.archive_bytes,
        label=f"FlockLab {spec.month} archive",
    ) as (source, _):
        with zipfile.ZipFile(source) as archive:
            _audit_members(archive, spec.member_sizes)
            with archive.open(spec.sky_member) as raw:
                return _parse_sky(
                    io.TextIOWrapper(raw, encoding="utf-8", newline=""),
                    spec,
                    required_node_ids,
                    expected_retained_tests=expected_retained_tests,
                )


__all__ = [
    "DECEMBER_SPEC", "FlockLabArchiveSpec", "FlockLabSkyTrace", "JULY_NODE_IDS",
    "JULY_OCTOBER_COMMON_NODE_IDS", "JULY_SPEC", "OCTOBER_NODE_IDS",
    "NOVEMBER_SPEC", "OCTOBER_SPEC", "load_flocklab_sky_trace",
]
