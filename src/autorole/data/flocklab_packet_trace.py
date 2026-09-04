"""Strict packet-outcome views of the verified FlockLab SKY archives."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
from pathlib import Path
from typing import Iterator
import zipfile

import numpy as np

from autorole.data.flocklab_sky_trace import (
    CSV_FIELDS,
    FlockLabArchiveSpec,
    FlockLabSkyTrace,
    _audit_members,
)
from autorole.data.source_file import verified_regular_file


@dataclass(frozen=True)
class FlockLabPacketTrace:
    """One hundred recorded packet outcomes for every retained directed edge."""

    test_ids: tuple[int, ...]
    node_ids: tuple[int, ...]
    streams: np.ndarray
    audit: dict[str, object]

    def __post_init__(self) -> None:
        expected = (
            len(self.test_ids), len(self.node_ids), len(self.node_ids), 100,
        )
        if self.streams.shape != expected or self.streams.dtype != np.uint8:
            raise ValueError("FlockLab packet-stream array is not canonical")
        if np.any(self.streams > 1):
            raise ValueError("FlockLab packet outcomes must be binary")
        self.streams.setflags(write=False)

    @property
    def month(self) -> str:
        return str(self.audit["month"])

    def edge(self, source: int, receiver: int) -> np.ndarray:
        positions = {node: index for index, node in enumerate(self.node_ids)}
        if source == receiver or source not in positions or receiver not in positions:
            raise ValueError("requested FlockLab packet edge is invalid")
        return self.streams[:, positions[source], positions[receiver], :]


def _target_rows(
    stream: io.TextIOBase,
    *,
    tests: set[int],
    nodes: set[int],
) -> Iterator[tuple[int, int, int, int, str]]:
    reader = csv.DictReader(stream)
    if tuple(reader.fieldnames or ()) != CSV_FIELDS:
        raise ValueError("FlockLab SKY CSV header mismatch")
    for line, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(f"extra columns on FlockLab line {line}")
        raw_test = row.get("test_number")
        if raw_test in (None, ""):
            raise ValueError(f"missing test_number on FlockLab line {line}")
        try:
            test = int(raw_test)
        except ValueError as error:
            raise ValueError(f"invalid test_number on FlockLab line {line}") from error
        if test not in tests:
            continue
        fields = tuple(row.get(name) for name in ("snd_id", "rcv_id", "rcv_total", "rcv_stream"))
        if any(value in (None, "") for value in fields):
            continue
        try:
            source, receiver, total = (int(str(value)) for value in fields[:3])
        except ValueError as error:
            raise ValueError(f"invalid FlockLab edge on line {line}") from error
        if source not in nodes or receiver not in nodes:
            continue
        bits = str(fields[3])
        if source == receiver or len(bits) != 100 or set(bits) - {"0", "1"}:
            raise ValueError(f"invalid FlockLab packet stream on line {line}")
        yield test, source, receiver, total, bits


def load_flocklab_packet_trace(
    data_root: str | Path,
    spec: FlockLabArchiveSpec,
    aggregate: FlockLabSkyTrace,
) -> FlockLabPacketTrace:
    """Reopen the same verified archive and retain native packet outcomes.

    The aggregate trace is the retained-test authority. This keeps historical PRR
    experiments unchanged while making packet order available to new diagnostics.
    """

    if (
        aggregate.audit.get("month") != spec.month
        or aggregate.audit.get("archive_sha256") != spec.archive_sha256
        or len(aggregate.test_ids) == 0
    ):
        raise ValueError("FlockLab aggregate trace does not bind the requested archive")
    tests = set(aggregate.test_ids)
    nodes = set(aggregate.node_ids)
    test_position = {test: index for index, test in enumerate(aggregate.test_ids)}
    node_position = {node: index for index, node in enumerate(aggregate.node_ids)}
    streams = np.full(
        (len(tests), len(nodes), len(nodes), 100), 255, dtype=np.uint8,
    )
    for index in range(len(nodes)):
        streams[:, index, index, :] = 1
    seen: set[tuple[int, int, int]] = set()
    duplicates = disagreements = 0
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
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                for test, sender, receiver, total, bits in _target_rows(
                    text, tests=tests, nodes=nodes,
                ):
                    key = (test, sender, receiver)
                    values = np.fromiter((value == "1" for value in bits), dtype=np.uint8)
                    target = streams[
                        test_position[test], node_position[sender], node_position[receiver]
                    ]
                    if key in seen:
                        if not np.array_equal(target, values):
                            raise ValueError(f"conflicting FlockLab packet stream: {key}")
                        duplicates += 1
                        continue
                    target[:] = values
                    seen.add(key)
                    disagreements += int(total != int(values.sum()))
    expected_edges = len(tests) * len(nodes) * (len(nodes) - 1)
    if len(seen) != expected_edges or np.any(streams == 255):
        raise ValueError("FlockLab packet trace is incomplete")
    stream_prr = streams.mean(axis=-1)
    mask = ~np.eye(len(nodes), dtype=bool)
    aggregate_disagreements = int(np.count_nonzero(
        ~np.isclose(stream_prr[:, mask], aggregate.prr[:, mask], atol=0.0, rtol=0.0)
    ))
    if aggregate_disagreements != disagreements:
        raise ValueError("FlockLab packet and aggregate disagreement accounting diverged")
    return FlockLabPacketTrace(
        test_ids=aggregate.test_ids,
        node_ids=aggregate.node_ids,
        streams=streams,
        audit={
            "month": spec.month,
            "archive_sha256": spec.archive_sha256,
            "opened_member": spec.sky_member,
            "retained_tests": len(tests),
            "directed_edges_per_test": len(nodes) * (len(nodes) - 1),
            "packet_count_per_edge": 100,
            "duplicate_target_rows": duplicates,
            "stream_total_disagreement_rows": disagreements,
            "aggregate_trace_bound": True,
            "synthetic_diagonal_excluded_from_tasks": True,
            "rights": "CC BY 4.0; Zenodo record 3731498",
        },
    )


__all__ = ["FlockLabPacketTrace", "load_flocklab_packet_trace"]
