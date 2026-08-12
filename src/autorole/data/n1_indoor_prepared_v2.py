"""Pure metadata planner for the N1 Indoor Fire prepared-v2 anchor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from autorole.data.n1_prepared_v2 import (
    GroupPlan,
    PlannedRow,
    PreparationPlan,
    _exact_int,
    _text,
    build_graph_manifest,
    seal_plan,
    split_for_group,
)


RAW_RELATIVE_PATH: Final[str] = (
    "Indoor Fire Dataset with Distributed Multi-Sensor/"
    "indoor_fire_detection_multisensornodes_dataset.csv"
)
HEADER_LINE_BYTES_SHA256: Final[str] = (
    "e1115c1b80f708458f7b415b1ff27be9a60bfcef5ec38f1fea5cdab7a79450af"
)
CADENCE_US: Final[int] = 10_000_000


@dataclass(frozen=True)
class IndoorMetadataRow:
    """Parsed structural fields only; payload values and fire label are absent."""

    row_id: str
    timestamp_us: int
    acquisition_id: str
    node_id: str


def build_indoor_preparation_plan(
    rows: tuple[IndoorMetadataRow, ...],
    *,
    header_line_sha256: str,
    raw_relative_path: str = RAW_RELATIVE_PATH,
) -> PreparationPlan:
    """Group/split parsed rows without accepting any outcome or progress field."""

    if not isinstance(rows, tuple) or not rows:
        raise ValueError("Indoor metadata rows must be a non-empty tuple")
    if header_line_sha256 != HEADER_LINE_BYTES_SHA256:
        raise ValueError("Indoor header line identity does not match the frozen source bytes")
    if raw_relative_path != RAW_RELATIVE_PATH:
        raise ValueError("Indoor raw relative path changed")

    checked: list[IndoorMetadataRow] = []
    seen_row_ids: set[str] = set()
    seen_nodes: set[str] = set()
    previous_timestamp: int | None = None
    previous_node: str | None = None
    timestamp_acquisition: str | None = None
    for index, row in enumerate(rows):
        if type(row) is not IndoorMetadataRow:
            raise ValueError("Indoor planner accepts only IndoorMetadataRow")
        row_id = _text(row.row_id, f"Indoor row {index} ID")
        timestamp = _exact_int(row.timestamp_us, f"Indoor row {index} timestamp")
        acquisition = _text(row.acquisition_id, f"Indoor row {index} acquisition", forbid_separator=True)
        node = _text(row.node_id, f"Indoor row {index} node", forbid_separator=True)
        if row_id in seen_row_ids:
            raise ValueError("Indoor row IDs must be globally unique")
        if previous_timestamp is not None:
            if timestamp < previous_timestamp:
                raise ValueError("Indoor timestamps must be in ascending source order")
            if timestamp == previous_timestamp:
                if acquisition != timestamp_acquisition:
                    raise ValueError("one Indoor timestamp cannot contain multiple acquisitions")
                if previous_node is not None and node <= previous_node:
                    raise ValueError("Indoor nodes at one timestamp must be unique lexicographic")
            else:
                previous_node = None
                timestamp_acquisition = acquisition
        else:
            timestamp_acquisition = acquisition
        seen_row_ids.add(row_id)
        seen_nodes.add(node)
        checked.append(IndoorMetadataRow(row_id, timestamp, acquisition, node))
        previous_timestamp, previous_node = timestamp, node

    node_ids = tuple(sorted(seen_nodes))
    node_index = {node: index for index, node in enumerate(node_ids)}
    grouped_rows: list[list[IndoorMetadataRow]] = []
    grouped_times: list[list[int]] = []
    grouped_acquisitions: list[str] = []
    for row in checked:
        new_time = not grouped_times or row.timestamp_us != grouped_times[-1][-1]
        if new_time:
            start = not grouped_times
            if not start:
                prior_time = grouped_times[-1][-1]
                prior_acquisition = grouped_acquisitions[-1]
                start = row.acquisition_id != prior_acquisition or row.timestamp_us - prior_time > CADENCE_US
            if start:
                grouped_rows.append([])
                grouped_times.append([])
                grouped_acquisitions.append(row.acquisition_id)
            grouped_times[-1].append(row.timestamp_us)
        grouped_rows[-1].append(row)

    groups: list[GroupPlan] = []
    for ordinal, (members, times, acquisition) in enumerate(
        zip(grouped_rows, grouped_times, grouped_acquisitions, strict=True)
    ):
        group_id = f"{raw_relative_path}\x1f{acquisition}\x1f{ordinal}"
        time_index = {timestamp: index for index, timestamp in enumerate(times)}
        planned = tuple(
            PlannedRow(row.row_id, time_index[row.timestamp_us], node_index[row.node_id])
            for row in members
        )
        windows = tuple(
            start
            for start in range(0, len(times) - 32 + 1, 8)
            if all(times[index + 1] - times[index] == CADENCE_US for index in range(start, start + 31))
        )
        groups.append(GroupPlan(
            group_id, group_id, split_for_group(group_id), ordinal, 0, acquisition,
            tuple(times), None, planned, windows,
        ))

    graph = build_graph_manifest("indoor_fire", node_ids)
    source_structure = {
        "raw_relative_path": raw_relative_path,
        "header_line_bytes_sha256": HEADER_LINE_BYTES_SHA256,
        "metadata_row_count": len(rows),
        "group_rule": "acquisition_change_or_forward_gap_gt_10_seconds",
        "label_rule": "not_accepted_by_metadata_planner_attached_only_after_split",
    }
    return seal_plan(
        dataset_id="indoor_fire",
        channel_count=5,
        node_ids=node_ids,
        groups=tuple(groups),
        graph_manifest=graph,
        source_structure=source_structure,
    )


__all__ = [
    "CADENCE_US", "HEADER_LINE_BYTES_SHA256", "IndoorMetadataRow", "RAW_RELATIVE_PATH",
    "build_indoor_preparation_plan",
]
