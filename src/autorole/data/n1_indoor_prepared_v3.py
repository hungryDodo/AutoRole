"""Acquisition-first caller-metadata fixtures for the Indoor Fire N1 v3 design."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from autorole.data.n1_prepared_v3 import (
    GroupPlanV3,
    INDOOR_NODE_IDS,
    PlannedRowV3,
    MetadataFixturePlanV3,
    canonical_sha256,
    exact_int,
    exact_text,
    _seal_fixture_plan_v3,
    _validate_fixture_plan_manifest_v3,
)
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import split_name


RAW_RELATIVE_PATH: Final[str] = (
    "Indoor Fire Dataset with Distributed Multi-Sensor/"
    "indoor_fire_detection_multisensornodes_dataset.csv"
)
CADENCE_US: Final[int] = 10_000_000


@dataclass(frozen=True)
class IndoorMetadataRowV3:
    row_id: str
    timestamp_us: int
    acquisition_id: str
    node_id: str
    source_offset: int = 0


def _checked_rows(rows: tuple[IndoorMetadataRowV3, ...]) -> tuple[IndoorMetadataRowV3, ...]:
    if not isinstance(rows, tuple) or not rows:
        raise ValueError("Indoor v3 metadata rows must be a non-empty tuple")
    checked: list[IndoorMetadataRowV3] = []
    row_ids: set[str] = set()
    source_offsets: set[int] = set()
    cells: set[tuple[str, int, str]] = set()
    allowed_nodes = set(INDOOR_NODE_IDS)
    for index, row in enumerate(rows):
        if type(row) is not IndoorMetadataRowV3:
            raise ValueError("Indoor v3 accepts only exact metadata records")
        row_id = exact_text(row.row_id, f"Indoor row {index} ID")
        timestamp = exact_int(row.timestamp_us, f"Indoor row {index} timestamp")
        acquisition = exact_text(
            row.acquisition_id, f"Indoor row {index} acquisition", forbid_separator=True,
        )
        node = exact_text(row.node_id, f"Indoor row {index} node", forbid_separator=True)
        source_offset = exact_int(row.source_offset, f"Indoor row {index} source offset")
        if node not in allowed_nodes:
            raise ValueError("Indoor node is outside the frozen nine-node roster")
        if row_id in row_ids:
            raise ValueError("Indoor row IDs must be globally unique")
        if source_offset in source_offsets:
            raise ValueError("Indoor source offsets must be globally unique")
        cell = (acquisition, timestamp, node)
        if cell in cells:
            raise ValueError("duplicate Indoor acquisition/time/node cell")
        row_ids.add(row_id)
        source_offsets.add(source_offset)
        cells.add(cell)
        checked.append(IndoorMetadataRowV3(row_id, timestamp, acquisition, node, source_offset))
    return tuple(checked)


def _build_indoor_fixture(rows: tuple[IndoorMetadataRowV3, ...]) -> MetadataFixturePlanV3:
    checked = _checked_rows(rows)
    owners: dict[int, set[str]] = defaultdict(set)
    for row in checked:
        owners[row.timestamp_us].add(row.acquisition_id)
    ambiguous_times = {timestamp for timestamp, values in owners.items() if len(values) > 1}
    dropped = tuple(sorted(row.row_id for row in checked if row.timestamp_us in ambiguous_times))
    retained = tuple(row for row in checked if row.timestamp_us not in ambiguous_times)
    if not retained:
        raise ValueError("Indoor ambiguity filter removed every metadata row")

    by_acquisition: dict[str, dict[int, list[IndoorMetadataRowV3]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in retained:
        by_acquisition[row.acquisition_id][row.timestamp_us].append(row)

    groups: list[GroupPlanV3] = []
    global_ordinal = 0
    for acquisition in sorted(by_acquisition):
        time_rows = by_acquisition[acquisition]
        segments: list[list[int]] = []
        for timestamp in sorted(time_rows):
            if not segments or timestamp - segments[-1][-1] != CADENCE_US:
                segments.append([])
            segments[-1].append(timestamp)
        for segment in segments:
            group_id = f"{RAW_RELATIVE_PATH}\x1f{acquisition}\x1f{global_ordinal}"
            node_index = {node: index for index, node in enumerate(INDOOR_NODE_IDS)}
            planned: list[PlannedRowV3] = []
            for time_index, timestamp in enumerate(segment):
                for row in sorted(time_rows[timestamp], key=lambda item: item.node_id):
                    planned.append(PlannedRowV3(
                        row.row_id, row.source_offset, time_index, node_index[row.node_id],
                        timestamp, None,
                    ))
            groups.append(GroupPlanV3(
                group_id=group_id,
                reset_id=group_id,
                split=split_name(group_id),
                segment_ordinal=global_ordinal,
                block_ordinal=0,
                acquisition_id=acquisition,
                timestamps_us=tuple(segment),
                step_ids=None,
                rows=tuple(planned),
                window_starts=tuple(range(0, len(segment) - 32 + 1, 8)),
            ))
            global_ordinal += 1
    summary = {
        "schema": "autorole.n1.indoor-source-summary.v3",
        "raw_relative_path": RAW_RELATIVE_PATH,
        "structural_row_count": len(checked),
        "node_ids": list(INDOOR_NODE_IDS),
        "ambiguous_cross_acquisition_timestamp_count": len(ambiguous_times),
        "ambiguous_timestamp_sha256": canonical_sha256(sorted(ambiguous_times)),
        "ambiguous_row_count": len(dropped),
        "ambiguous_row_ids_sha256": canonical_sha256(dropped),
        "retained_row_count": len(retained),
        "group_count": len(groups),
        "groups_with_windows": sum(bool(group.window_starts) for group in groups),
        "window_count": sum(len(group.window_starts) for group in groups),
    }
    return _seal_fixture_plan_v3(
        dataset_id="indoor_fire",
        channel_count=5,
        node_ids=INDOOR_NODE_IDS,
        groups=tuple(groups),
        caller_metadata_summary=summary,
    )


def build_indoor_metadata_fixture_v3(
    rows: tuple[IndoorMetadataRowV3, ...],
) -> MetadataFixturePlanV3:
    """Build an untrusted design fixture; no value or label field is accepted."""

    return _build_indoor_fixture(rows)


def validate_indoor_metadata_fixture_v3(
    plan: MetadataFixturePlanV3,
    rows: tuple[IndoorMetadataRowV3, ...],
) -> MetadataFixturePlanV3:
    _validate_fixture_plan_manifest_v3(plan)
    expected = _build_indoor_fixture(rows)
    if plan != expected:
        raise ValueError("Indoor v3 fixture does not recompute from caller metadata")
    return plan


__all__ = [
    "CADENCE_US", "IndoorMetadataRowV3", "RAW_RELATIVE_PATH",
    "build_indoor_metadata_fixture_v3", "validate_indoor_metadata_fixture_v3",
]
