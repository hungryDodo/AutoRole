"""UTC-grid caller-metadata fixtures for the Intel Lab N1 v3 design."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from autorole.data.n1_anchor_manifests import INTEL_NODE_IDS
from autorole.data.n1_prepared_v3 import (
    GroupPlanV3,
    PlannedRowV3,
    MetadataFixturePlanV3,
    canonical_sha256,
    exact_int,
    exact_text,
    _seal_fixture_plan_v3,
    _validate_fixture_plan_manifest_v3,
)
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import (
    GRID_PERIOD_US,
    grid_center_us,
    grid_index,
    intel_split_name,
)


DATA_RELATIVE_PATH: Final[str] = "data.txt"
BLOCK_STEPS: Final[int] = 512


@dataclass(frozen=True)
class IntelMetadataRowV3:
    row_id: str
    timestamp_us: int
    epoch: int
    mote_id: int
    source_offset: int = 0


def _checked_rows(rows: tuple[IntelMetadataRowV3, ...]) -> tuple[IntelMetadataRowV3, ...]:
    if not isinstance(rows, tuple) or not rows:
        raise ValueError("Intel v3 metadata rows must be a non-empty tuple")
    checked: list[IntelMetadataRowV3] = []
    row_ids: set[str] = set()
    source_offsets: set[int] = set()
    for index, row in enumerate(rows):
        if type(row) is not IntelMetadataRowV3:
            raise ValueError("Intel v3 accepts only exact metadata records")
        row_id = exact_text(row.row_id, f"Intel row {index} ID")
        timestamp = exact_int(row.timestamp_us, f"Intel row {index} timestamp")
        epoch = exact_int(row.epoch, f"Intel row {index} diagnostic epoch")
        mote = exact_int(row.mote_id, f"Intel row {index} mote", 1)
        source_offset = exact_int(row.source_offset, f"Intel row {index} source offset")
        if mote > 54:
            raise ValueError("Intel mote is outside the official 1--54 roster")
        if row_id in row_ids:
            raise ValueError("Intel row IDs must be globally unique")
        if source_offset in source_offsets:
            raise ValueError("Intel source offsets must be globally unique")
        row_ids.add(row_id)
        source_offsets.add(source_offset)
        checked.append(IntelMetadataRowV3(row_id, timestamp, epoch, mote, source_offset))
    return tuple(checked)


def _build_intel_fixture(rows: tuple[IntelMetadataRowV3, ...]) -> MetadataFixturePlanV3:
    checked = _checked_rows(rows)
    selected: dict[tuple[int, int], IntelMetadataRowV3] = {}
    selected_score: dict[tuple[int, int], tuple[int, int, int]] = {}
    discarded: list[str] = []
    for row in checked:
        index = grid_index(row.timestamp_us)
        key = (index, row.mote_id)
        score = (abs(row.timestamp_us - grid_center_us(index)), row.timestamp_us, row.source_offset)
        previous = selected.get(key)
        if previous is None:
            selected[key] = row
            selected_score[key] = score
        elif score < selected_score[key]:
            discarded.append(previous.row_id)
            selected[key] = row
            selected_score[key] = score
        else:
            discarded.append(row.row_id)

    by_bin: dict[int, list[IntelMetadataRowV3]] = {}
    for (index, _), row in selected.items():
        by_bin.setdefault(index, []).append(row)
    occupied = sorted(by_bin)
    segments: list[list[int]] = []
    for index in occupied:
        if not segments or index != segments[-1][-1] + 1:
            segments.append([])
        segments[-1].append(index)

    groups: list[GroupPlanV3] = []
    tail_bins: list[int] = []
    retained_cells = 0
    node_index = {int(node): index for index, node in enumerate(INTEL_NODE_IDS)}
    for segment_ordinal, segment in enumerate(segments):
        complete = len(segment) // BLOCK_STEPS
        tail_bins.extend(segment[complete * BLOCK_STEPS:])
        for block_ordinal in range(complete):
            block = segment[block_ordinal * BLOCK_STEPS:(block_ordinal + 1) * BLOCK_STEPS]
            group_id = (
                f"{DATA_RELATIVE_PATH}\x1ftime_grid_30s\x1f"
                f"{segment_ordinal}\x1f{block_ordinal}"
            )
            planned: list[PlannedRowV3] = []
            for time_index, bin_index in enumerate(block):
                members = sorted(by_bin[bin_index], key=lambda item: item.mote_id)
                retained_cells += len(members)
                for row in members:
                    planned.append(PlannedRowV3(
                        row.row_id,
                        row.source_offset,
                        time_index,
                        node_index[row.mote_id],
                        row.timestamp_us,
                        row.epoch,
                    ))
            groups.append(GroupPlanV3(
                group_id=group_id,
                reset_id=group_id,
                split=intel_split_name(segment_ordinal),
                segment_ordinal=segment_ordinal,
                block_ordinal=block_ordinal,
                acquisition_id=None,
                timestamps_us=tuple(grid_center_us(index) for index in block),
                step_ids=None,
                rows=tuple(planned),
                window_starts=tuple(range(0, BLOCK_STEPS - 64 + 1, 16)),
            ))
    if not groups:
        raise ValueError("Intel v3 requires at least one complete contiguous 512-bin block")
    summary = {
        "schema": "autorole.n1.intel-source-summary.v3",
        "data_relative_path": DATA_RELATIVE_PATH,
        "structurally_eligible_row_count": len(checked),
        "selected_cell_count": len(selected),
        "selected_row_ids_sha256": canonical_sha256(sorted(row.row_id for row in selected.values())),
        "duplicate_rows_dropped": len(discarded),
        "duplicate_row_ids_sha256": canonical_sha256(sorted(discarded)),
        "occupied_bin_count": len(occupied),
        "occupied_bin_indices_sha256": canonical_sha256(occupied),
        "contiguous_segment_count": len(segments),
        "segment_bin_counts": [len(segment) for segment in segments],
        "complete_block_count": len(groups),
        "retained_bin_count": len(groups) * BLOCK_STEPS,
        "retained_cell_count": retained_cells,
        "dropped_tail_bin_count": len(tail_bins),
        "dropped_tail_bin_indices_sha256": canonical_sha256(tail_bins),
        "window_count": sum(len(group.window_starts) for group in groups),
        "epoch_role": "source_diagnostic_only_not_clock_not_order_not_alignment",
        "grid_period_us": GRID_PERIOD_US,
    }
    return _seal_fixture_plan_v3(
        dataset_id="intel_lab",
        channel_count=4,
        node_ids=INTEL_NODE_IDS,
        groups=tuple(groups),
        caller_metadata_summary=summary,
    )


def build_intel_metadata_fixture_v3(
    rows: tuple[IntelMetadataRowV3, ...],
) -> MetadataFixturePlanV3:
    """Build an untrusted fixed-grid design fixture from caller metadata."""

    return _build_intel_fixture(rows)


def validate_intel_metadata_fixture_v3(
    plan: MetadataFixturePlanV3,
    rows: tuple[IntelMetadataRowV3, ...],
) -> MetadataFixturePlanV3:
    _validate_fixture_plan_manifest_v3(plan)
    expected = _build_intel_fixture(rows)
    if plan != expected:
        raise ValueError("Intel v3 fixture does not recompute from caller metadata")
    return plan


__all__ = [
    "BLOCK_STEPS", "DATA_RELATIVE_PATH", "IntelMetadataRowV3",
    "build_intel_metadata_fixture_v3", "validate_intel_metadata_fixture_v3",
]
