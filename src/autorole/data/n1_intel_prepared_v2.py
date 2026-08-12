"""Pure epoch-first metadata planner for the N1 Intel prepared-v2 anchor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from autorole.data.n1_anchor_manifests import INTEL_NODE_IDS
from autorole.data.n1_prepared_v2 import (
    GroupPlan,
    PlannedRow,
    PreparationPlan,
    _exact_int,
    _text,
    build_graph_manifest,
    canonical_sha256,
    seal_plan,
    split_for_group,
)


DATA_RELATIVE_PATH: Final[str] = "data.txt"
MAXIMUM_GAP_US: Final[int] = 900_000_000
BLOCK_STEPS: Final[int] = 512


@dataclass(frozen=True)
class IntelMetadataRow:
    """One already-parsed Intel row without numeric sensor payload."""

    row_id: str
    epoch: int
    timestamp_us: int
    mote_id: int


@dataclass(frozen=True)
class _Epoch:
    epoch: int
    timestamp_us: int
    rows: tuple[IntelMetadataRow, ...]


def _aggregate_epochs(rows: tuple[IntelMetadataRow, ...]) -> tuple[_Epoch, ...]:
    if not isinstance(rows, tuple) or not rows:
        raise ValueError("Intel metadata rows must be a non-empty tuple")
    buckets: dict[int, list[IntelMetadataRow]] = {}
    distinct_order: list[int] = []
    seen_rows: set[str] = set()
    for index, row in enumerate(rows):
        if type(row) is not IntelMetadataRow:
            raise ValueError("Intel planner accepts only IntelMetadataRow")
        row_id = _text(row.row_id, f"Intel row {index} ID")
        epoch = _exact_int(row.epoch, f"Intel row {index} epoch")
        timestamp = _exact_int(row.timestamp_us, f"Intel row {index} timestamp")
        mote = _exact_int(row.mote_id, f"Intel row {index} mote", 1)
        if mote > 54:
            raise ValueError("Intel mote must be in official 1--54 roster")
        if row_id in seen_rows:
            raise ValueError("Intel row IDs must be globally unique")
        if epoch not in buckets:
            if distinct_order and epoch <= distinct_order[-1]:
                raise ValueError("Intel distinct epochs must be strictly increasing in source order")
            buckets[epoch] = []
            distinct_order.append(epoch)
        buckets[epoch].append(IntelMetadataRow(row_id, epoch, timestamp, mote))
        seen_rows.add(row_id)

    epochs: list[_Epoch] = []
    prior_timestamp: int | None = None
    for epoch in distinct_order:
        members = buckets[epoch]
        timestamps = {row.timestamp_us for row in members}
        if len(timestamps) != 1:
            raise ValueError("all rows of one Intel epoch must have one exact timestamp")
        timestamp = next(iter(timestamps))
        if prior_timestamp is not None and timestamp <= prior_timestamp:
            raise ValueError("Intel distinct epoch timestamps must be strictly increasing")
        ordered = tuple(sorted(members, key=lambda row: row.mote_id))
        motes = [row.mote_id for row in ordered]
        if len(motes) != len(set(motes)):
            raise ValueError("duplicate Intel epoch/mote cell")
        epochs.append(_Epoch(ordered[0].epoch, timestamp, ordered))
        prior_timestamp = timestamp
    return tuple(epochs)


def build_intel_preparation_plan(
    rows: tuple[IntelMetadataRow, ...],
    *,
    header_line_bytes: None = None,
    data_relative_path: str = DATA_RELATIVE_PATH,
) -> PreparationPlan:
    """Aggregate epochs, split at gaps, retain complete 512-epoch blocks, and seal."""

    if header_line_bytes is not None:
        raise ValueError("Intel data.txt is headerless")
    if data_relative_path != DATA_RELATIVE_PATH:
        raise ValueError("Intel data relative path changed")
    epochs = _aggregate_epochs(rows)
    segments: list[list[_Epoch]] = []
    for epoch in epochs:
        if not segments or epoch.timestamp_us - segments[-1][-1].timestamp_us > MAXIMUM_GAP_US:
            segments.append([])
        segments[-1].append(epoch)

    groups: list[GroupPlan] = []
    dropped = 0
    node_index = {int(node): index for index, node in enumerate(INTEL_NODE_IDS)}
    for segment_ordinal, segment in enumerate(segments):
        complete = len(segment) // BLOCK_STEPS
        dropped += len(segment) % BLOCK_STEPS
        for block_ordinal in range(complete):
            block = segment[block_ordinal * BLOCK_STEPS:(block_ordinal + 1) * BLOCK_STEPS]
            group_id = f"{data_relative_path}\x1f{segment_ordinal}\x1f{block_ordinal}"
            planned = tuple(
                PlannedRow(row.row_id, time_index, node_index[row.mote_id])
                for time_index, epoch in enumerate(block)
                for row in epoch.rows
            )
            groups.append(GroupPlan(
                group_id,
                group_id,
                split_for_group(group_id),
                segment_ordinal,
                block_ordinal,
                None,
                tuple(epoch.timestamp_us for epoch in block),
                tuple(epoch.epoch for epoch in block),
                planned,
                tuple(range(0, BLOCK_STEPS - 64 + 1, 16)),
            ))
    if not groups:
        raise ValueError("Intel prepared-v2 requires at least one complete 512-epoch block")
    graph = build_graph_manifest("intel_lab", INTEL_NODE_IDS)
    source_structure = {
        "data_relative_path": data_relative_path,
        "header_line_bytes_sha256": None,
        "metadata_row_count": len(rows),
        "distinct_epoch_count": len(epochs),
        "segment_count": len(segments),
        "segment_distinct_epoch_counts": [len(segment) for segment in segments],
        "segment_metadata_row_counts": [
            sum(len(epoch.rows) for epoch in segment) for segment in segments
        ],
        "complete_block_count": len(groups),
        "dropped_tail_distinct_epoch_count": dropped,
        "dropped_tail_metadata_sha256": canonical_sha256(tuple([
            {
                "segment_ordinal": segment_ordinal,
                "epoch": epoch.epoch,
                "timestamp_us": epoch.timestamp_us,
                "rows": [{"row_id": row.row_id, "mote_id": row.mote_id} for row in epoch.rows],
            }
            for segment_ordinal, segment in enumerate(segments)
            for epoch in segment[(len(segment) // BLOCK_STEPS) * BLOCK_STEPS:]
        ])),
        "epoch_rule": "integer_epoch_first_then_exact_timestamp_and_mote_canonicalization",
    }
    dropped_tail_metadata = tuple(
        {
            "segment_ordinal": segment_ordinal,
            "epoch": epoch.epoch,
            "timestamp_us": epoch.timestamp_us,
            "rows": [{"row_id": row.row_id, "mote_id": row.mote_id} for row in epoch.rows],
        }
        for segment_ordinal, segment in enumerate(segments)
        for epoch in segment[(len(segment) // BLOCK_STEPS) * BLOCK_STEPS:]
    )
    return seal_plan(
        dataset_id="intel_lab",
        channel_count=4,
        node_ids=INTEL_NODE_IDS,
        groups=tuple(groups),
        graph_manifest=graph,
        source_structure=source_structure,
        dropped_tail_step_count=dropped,
        dropped_tail_metadata=dropped_tail_metadata,
    )


__all__ = [
    "BLOCK_STEPS", "DATA_RELATIVE_PATH", "IntelMetadataRow", "MAXIMUM_GAP_US",
    "build_intel_preparation_plan",
]
