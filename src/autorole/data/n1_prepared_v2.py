"""Pure N1 prepared-v2 plans, observable materialization, and evidence manifests.

This module deliberately has no filesystem interface.  A caller first supplies only
parsed metadata to an anchor-specific planner.  Payload values and labels are then
requested through an auditable reader *after* the plan has assigned whole groups to
splits.  The observable materializer never requests test payloads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Protocol

import numpy as np

from autorole.data.n1_anchor_manifests import INTEL_EDGE_ROSTER_SHA256, INTEL_NODE_IDS
from autorole.experiment.n1_indoor_intel_prepared_v2_contract import (
    build_indoor_virtual_edges,
    build_intel_coordinate_k4_edges,
    split_bucket,
)
from autorole.experiment import n1_indoor_intel_prepared_v2_contract as _frozen_contract


CONTRACT_ID = "autorole_n1_indoor_intel_prepared_v2_contract_v1"
SPLIT_SEED = 20260812
_SPLIT_RANGES = {"train": range(0, 14), "val": range(14, 17), "test": range(17, 20)}


def canonical_sha256(value: object) -> str:
    """Hash one JSON-compatible evidence value with canonical encoding."""

    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def split_for_group(group_id: str) -> str:
    bucket = split_bucket(CONTRACT_ID, SPLIT_SEED, group_id)
    return next(name for name, buckets in _SPLIT_RANGES.items() if bucket in buckets)


def _exact_int(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be a non-boolean integer >= {minimum}")
    return value


def _text(value: object, label: str, *, forbid_separator: bool = False) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"{label} must be non-empty NUL-free text")
    import unicodedata

    if unicodedata.normalize("NFC", value) != value:
        raise ValueError(f"{label} must already be Unicode NFC")
    if forbid_separator and "\x1f" in value:
        raise ValueError(f"{label} cannot contain the group separator")
    return value


@dataclass(frozen=True)
class PlannedRow:
    """One retained observed source row after metadata-only grouping."""

    row_id: str
    time_index: int
    node_index: int


@dataclass(frozen=True)
class GroupPlan:
    """One split-atomic recurrent reset group."""

    group_id: str
    reset_id: str
    split: str
    segment_ordinal: int
    block_ordinal: int
    acquisition_id: str | None
    timestamps_us: tuple[int, ...]
    step_ids: tuple[int, ...] | None
    rows: tuple[PlannedRow, ...]
    window_starts: tuple[int, ...]


@dataclass(frozen=True)
class PreparationPlan:
    """Metadata-only, hash-bound transformation plan."""

    dataset_id: str
    channel_count: int
    node_ids: tuple[str, ...]
    groups: tuple[GroupPlan, ...]
    graph_manifest: Mapping[str, Any]
    source_structure: Mapping[str, Any]
    dropped_tail_step_count: int
    dropped_tail_metadata: tuple[Mapping[str, Any], ...]
    plan_manifest: Mapping[str, Any]


class PayloadReader(Protocol):
    """External audit seam for payload access.

    Tests and execution wrappers can record or poison every call.  ``split`` is
    supplied for audit readability but is always re-derived from the sealed plan.
    """

    def read_values(self, row_id: str, *, split: str, purpose: str) -> Sequence[object]: ...

    def read_label(self, row_id: str, *, split: str, purpose: str) -> object: ...


@dataclass(frozen=True)
class AccessRecord:
    row_id: str
    split: str
    kind: str
    purpose: str


@dataclass(frozen=True)
class PreparedGroup:
    group_id: str
    reset_id: str
    split: str
    timestamps_us: tuple[int, ...]
    values: np.ndarray
    mask: np.ndarray
    labels: tuple[tuple[object | None, ...], ...] | None
    window_starts: tuple[int, ...]


@dataclass(frozen=True)
class ObservablePreparedV2:
    """Train/validation-only payload plus complete metadata/test membership."""

    plan: PreparationPlan
    groups: tuple[PreparedGroup, ...]
    normalization_manifest: Mapping[str, Any]
    diagnostics_manifest: Mapping[str, Any]
    artifact_manifest: Mapping[str, Any]
    access_log: tuple[AccessRecord, ...]


def _array_manifest(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    return {
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "sha256": sha256(contiguous.tobytes(order="C")).hexdigest(),
    }


def _freeze_array(array: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(array)
    frozen = np.frombuffer(contiguous.tobytes(order="C"), dtype=contiguous.dtype)
    return frozen.reshape(contiguous.shape)


def _group_payload(group: GroupPlan) -> dict[str, Any]:
    return {
        "group_id": group.group_id,
        "reset_id": group.reset_id,
        "split": group.split,
        "segment_ordinal": group.segment_ordinal,
        "block_ordinal": group.block_ordinal,
        "acquisition_id": group.acquisition_id,
        "timestamps_us": list(group.timestamps_us),
        "step_ids": list(group.step_ids) if group.step_ids is not None else None,
        "rows": [
            {"row_id": row.row_id, "time_index": row.time_index, "node_index": row.node_index}
            for row in group.rows
        ],
        "window_starts": list(group.window_starts),
    }


def _plan_payload(plan: PreparationPlan) -> dict[str, Any]:
    return {
        "schema": "autorole.n1.prepared-v2-plan.v1",
        "contract_id": CONTRACT_ID,
        "contract_raw_sha256": _frozen_contract.EXPECTED_CONFIG_RAW_SHA256,
        "contract_semantic_sha256": _frozen_contract.EXPECTED_CONFIG_SEMANTIC_SHA256,
        "split_seed": SPLIT_SEED,
        "dataset_id": plan.dataset_id,
        "channel_count": plan.channel_count,
        "node_ids": list(plan.node_ids),
        "groups": [_group_payload(group) for group in plan.groups],
        "graph_manifest": dict(plan.graph_manifest),
        "source_structure": dict(plan.source_structure),
        "dropped_tail_step_count": plan.dropped_tail_step_count,
        "dropped_tail_metadata": [dict(item) for item in plan.dropped_tail_metadata],
        "test_payload_policy": "membership_only_values_and_labels_not_requested",
    }


def seal_plan(
    *,
    dataset_id: str,
    channel_count: int,
    node_ids: tuple[str, ...],
    groups: tuple[GroupPlan, ...],
    graph_manifest: Mapping[str, Any],
    source_structure: Mapping[str, Any],
    dropped_tail_step_count: int = 0,
    dropped_tail_metadata: tuple[Mapping[str, Any], ...] = (),
) -> PreparationPlan:
    """Seal an anchor planner's metadata-only result."""

    _frozen_contract.load_contract()
    draft = PreparationPlan(
        dataset_id=dataset_id,
        channel_count=channel_count,
        node_ids=node_ids,
        groups=groups,
        graph_manifest=dict(graph_manifest),
        source_structure=dict(source_structure),
        dropped_tail_step_count=dropped_tail_step_count,
        dropped_tail_metadata=tuple(dict(item) for item in dropped_tail_metadata),
        plan_manifest={},
    )
    payload = _plan_payload(draft)
    payload["plan_sha256"] = canonical_sha256(payload)
    result = PreparationPlan(**{**draft.__dict__, "plan_manifest": payload})
    validate_preparation_plan(result)
    return result


def _expected_graph(plan: PreparationPlan) -> dict[str, Any]:
    if plan.dataset_id == "indoor_fire":
        edges = build_indoor_virtual_edges(plan.node_ids)
        payload: dict[str, Any] = {
            "schema": "autorole.n1.prepared-v2-graph.v1",
            "dataset_id": "indoor_fire",
            "semantics": "seeded_static_virtual_policy_graph_not_physical_or_native_geometry",
            "node_ids": list(plan.node_ids),
            "edges": edges,
            "directed": False,
            "seed": SPLIT_SEED,
            "edge_roster_sha256": canonical_sha256({"edges": edges}),
            "dynamic_neighbors": False,
        }
    elif plan.dataset_id == "intel_lab":
        edges = build_intel_coordinate_k4_edges()
        payload = {
            "schema": "autorole.n1.prepared-v2-graph.v1",
            "dataset_id": "intel_lab",
            "semantics": "static_coordinate_derived_policy_graph_not_physical_radio",
            "node_ids": list(INTEL_NODE_IDS),
            "edges": edges,
            "directed": True,
            "seed": None,
            "edge_roster_sha256": INTEL_EDGE_ROSTER_SHA256,
            "dynamic_neighbors": False,
        }
    else:
        raise ValueError("prepared-v2 plan supports only Indoor and Intel")
    payload["manifest_sha256"] = canonical_sha256(payload)
    return payload


def build_graph_manifest(dataset_id: str, node_ids: tuple[str, ...]) -> dict[str, Any]:
    _frozen_contract.load_contract()
    if dataset_id == "indoor_fire":
        if not isinstance(node_ids, tuple) or len(node_ids) < 2:
            raise ValueError("Indoor graph requires at least two native node IDs")
        for index, node_id in enumerate(node_ids):
            _text(node_id, f"Indoor node {index}", forbid_separator=True)
        if tuple(sorted(node_ids)) != node_ids or len(set(node_ids)) != len(node_ids):
            raise ValueError("Indoor graph node roster must be unique lexicographic text")
    elif dataset_id == "intel_lab" and node_ids != INTEL_NODE_IDS:
        raise ValueError("Intel graph requires the exact official text node roster")
    placeholder = PreparationPlan(dataset_id, 1, node_ids, (), {}, {}, 0, (), {})
    return _expected_graph(placeholder)


def validate_preparation_plan(plan: PreparationPlan) -> PreparationPlan:
    """Recompute split, graph, shape, windows, and every manifest byte."""

    _frozen_contract.load_contract()
    if type(plan) is not PreparationPlan:
        raise ValueError("prepared-v2 plan has wrong type")
    if (
        not isinstance(plan.groups, tuple) or not isinstance(plan.graph_manifest, Mapping)
        or not isinstance(plan.source_structure, Mapping)
    ):
        raise ValueError("prepared-v2 plan containers are malformed")
    expected_channels = {"indoor_fire": 5, "intel_lab": 4}
    if plan.dataset_id not in expected_channels or plan.channel_count != expected_channels[plan.dataset_id]:
        raise ValueError("prepared-v2 dataset/channel identity changed")
    if not isinstance(plan.node_ids, tuple) or not plan.node_ids or len(set(plan.node_ids)) != len(plan.node_ids):
        raise ValueError("prepared-v2 node roster must be unique")
    if not plan.groups:
        raise ValueError("prepared-v2 plan requires at least one retained group")
    if plan.dataset_id == "indoor_fire":
        for index, node_id in enumerate(plan.node_ids):
            _text(node_id, f"Indoor node {index}", forbid_separator=True)
        if tuple(sorted(plan.node_ids)) != plan.node_ids:
            raise ValueError("Indoor node roster must be lexicographic")
        length, stride, cadence = 32, 8, 10_000_000
    else:
        if plan.node_ids != INTEL_NODE_IDS:
            raise ValueError("Intel node roster must be official 1--54")
        length, stride, cadence = 64, 16, None
    seen_groups: set[str] = set()
    seen_rows: set[str] = set()
    prior_last_timestamp: int | None = None
    prior_last_step: int | None = None
    prior_acquisition: str | None = None
    prior_segment = -1
    prior_block = -1
    for group in plan.groups:
        if type(group) is not GroupPlan:
            raise ValueError("prepared-v2 groups must be exact GroupPlan records")
        _text(group.group_id, "group ID")
        _text(group.reset_id, "reset ID")
        if group.group_id in seen_groups or group.reset_id != group.group_id:
            raise ValueError("group/reset IDs must be unique and identical")
        seen_groups.add(group.group_id)
        segment = _exact_int(group.segment_ordinal, "segment ordinal")
        block = _exact_int(group.block_ordinal, "block ordinal")
        if group.split != split_for_group(group.group_id):
            raise ValueError("group split does not match exact split bytes")
        if not group.timestamps_us:
            raise ValueError("group timestamps are malformed")
        for timestamp in group.timestamps_us:
            _exact_int(timestamp, "group timestamp")
        if any(right <= left for left, right in zip(group.timestamps_us, group.timestamps_us[1:])):
            raise ValueError("group timestamps must be strictly increasing")
        if plan.dataset_id == "indoor_fire":
            acquisition = _text(group.acquisition_id, "Indoor acquisition", forbid_separator=True)
            if block != 0 or segment != prior_segment + 1:
                raise ValueError("Indoor segment ordinals must be contiguous and block zero")
            if prior_last_timestamp is not None:
                gap = group.timestamps_us[0] - prior_last_timestamp
                if gap <= 0 or (acquisition == prior_acquisition and gap <= cadence):
                    raise ValueError("Indoor group boundary violates source chronology/gap/acquisition rule")
            if segment != len(seen_groups) - 1:
                raise ValueError("Indoor source group order changed")
            prior_acquisition = acquisition
            if group.step_ids is not None:
                raise ValueError("Indoor groups use timestamps rather than epoch step IDs")
        else:
            if group.acquisition_id is not None:
                raise ValueError("Intel groups do not carry an acquisition ID")
            if group.step_ids is not None:
                for step_id in group.step_ids:
                    _exact_int(step_id, "Intel epoch ID")
            if segment == prior_segment:
                if block != prior_block + 1:
                    raise ValueError("Intel block ordinals must be contiguous within segment")
                if prior_last_timestamp is None or group.timestamps_us[0] - prior_last_timestamp > 900_000_000:
                    raise ValueError("Intel same-segment block boundary exceeds maximum gap")
                if prior_last_step is None or group.step_ids is None or group.step_ids[0] <= prior_last_step:
                    raise ValueError("Intel same-segment epoch order changed")
            elif segment <= prior_segment or block != 0:
                raise ValueError("Intel segment ordinals must increase and new blocks start at zero")
            if (
                group.step_ids is None or len(group.step_ids) != len(group.timestamps_us)
                or any(type(item) is not int for item in group.step_ids)
                or any(right <= left for left, right in zip(group.step_ids, group.step_ids[1:]))
            ):
                raise ValueError("Intel group must bind strictly increasing integer epoch IDs")
            if any(right - left > 900_000_000 for left, right in zip(group.timestamps_us, group.timestamps_us[1:])):
                raise ValueError("Intel retained block crosses the 900-second segment boundary")
        occupied: set[tuple[int, int]] = set()
        row_positions: list[tuple[int, int]] = []
        for row in group.rows:
            if type(row) is not PlannedRow:
                raise ValueError("planned rows must be exact PlannedRow records")
            _text(row.row_id, "row ID")
            if row.row_id in seen_rows:
                raise ValueError("row IDs must be globally unique")
            seen_rows.add(row.row_id)
            _exact_int(row.time_index, "time index")
            _exact_int(row.node_index, "node index")
            if row.time_index >= len(group.timestamps_us) or row.node_index >= len(plan.node_ids):
                raise ValueError("planned row index outside tensor")
            if (row.time_index, row.node_index) in occupied:
                raise ValueError("duplicate time/node cell")
            occupied.add((row.time_index, row.node_index))
            row_positions.append((row.time_index, row.node_index))
        if row_positions != sorted(row_positions):
            raise ValueError("planned rows must be canonical time then node order")
        if {time_index for time_index, _ in occupied} != set(range(len(group.timestamps_us))):
            raise ValueError("every retained timestamp/epoch requires at least one observed source row")
        expected_starts = tuple(
            start
            for start in range(0, len(group.timestamps_us) - length + 1, stride)
            if cadence is None
            or all(
                group.timestamps_us[index + 1] - group.timestamps_us[index] == cadence
                for index in range(start, start + length - 1)
            )
        )
        if group.window_starts != expected_starts:
            raise ValueError("window roster does not match reset-safe cadence contract")
        if plan.dataset_id == "intel_lab" and len(group.timestamps_us) != 512:
            raise ValueError("Intel retained groups must contain exactly 512 distinct epochs")
        prior_last_timestamp = group.timestamps_us[-1]
        prior_last_step = group.step_ids[-1] if group.step_ids is not None else None
        prior_segment, prior_block = segment, block
    _exact_int(plan.dropped_tail_step_count, "dropped tail step count")
    if not isinstance(plan.dropped_tail_metadata, tuple):
        raise ValueError("dropped-tail metadata must be an immutable tuple")
    if plan.dataset_id == "indoor_fire":
        expected_source = {
            "raw_relative_path": "Indoor Fire Dataset with Distributed Multi-Sensor/indoor_fire_detection_multisensornodes_dataset.csv",
            "header_line_bytes_sha256": "e1115c1b80f708458f7b415b1ff27be9a60bfcef5ec38f1fea5cdab7a79450af",
            "metadata_row_count": sum(len(group.rows) for group in plan.groups),
            "group_rule": "acquisition_change_or_forward_gap_gt_10_seconds",
            "label_rule": "not_accepted_by_metadata_planner_attached_only_after_split",
        }
        for ordinal, group in enumerate(plan.groups):
            parts = group.group_id.split("\x1f")
            if (
                len(parts) != 3 or parts[0] != expected_source["raw_relative_path"]
                or parts[1] != group.acquisition_id or parts[2] != str(ordinal)
                or group.segment_ordinal != ordinal or group.block_ordinal != 0
            ):
                raise ValueError("Indoor group ID does not match source/acquisition/ordinal rule")
        if plan.dropped_tail_step_count != 0:
            raise ValueError("Indoor planner cannot report dropped tails")
        if plan.dropped_tail_metadata:
            raise ValueError("Indoor planner cannot retain Intel tail metadata")
    else:
        segment_steps = plan.source_structure.get("segment_distinct_epoch_counts")
        segment_rows = plan.source_structure.get("segment_metadata_row_counts")
        if (
            not isinstance(segment_steps, list) or not isinstance(segment_rows, list)
            or len(segment_steps) != len(segment_rows)
            or not segment_steps
        ):
            raise ValueError("Intel segment count vectors are malformed")
        checked_steps = [_exact_int(item, "Intel segment distinct epochs", 1) for item in segment_steps]
        checked_rows = [_exact_int(item, "Intel segment metadata rows", 1) for item in segment_rows]
        if any(rows < steps for rows, steps in zip(checked_rows, checked_steps, strict=True)):
            raise ValueError("Intel segment cannot contain fewer rows than epochs")
        expected_group_ids = [
            f"data.txt\x1f{segment}\x1f{block}"
            for segment, steps in enumerate(checked_steps)
            for block in range(steps // 512)
        ]
        expected_source = {
            "data_relative_path": "data.txt", "header_line_bytes_sha256": None,
            "metadata_row_count": plan.source_structure.get("metadata_row_count"),
            "distinct_epoch_count": plan.source_structure.get("distinct_epoch_count"),
            "segment_count": plan.source_structure.get("segment_count"),
            "segment_distinct_epoch_counts": checked_steps,
            "segment_metadata_row_counts": checked_rows,
            "complete_block_count": len(plan.groups),
            "dropped_tail_distinct_epoch_count": plan.dropped_tail_step_count,
            "dropped_tail_metadata_sha256": canonical_sha256(plan.dropped_tail_metadata),
            "epoch_rule": "integer_epoch_first_then_exact_timestamp_and_mote_canonicalization",
        }
        for group in plan.groups:
            parts = group.group_id.split("\x1f")
            if len(parts) != 3 or parts[0] != "data.txt" or not all(part.isdecimal() for part in parts[1:]):
                raise ValueError("Intel group ID does not match data/segment/block rule")
        metadata_rows = plan.source_structure.get("metadata_row_count")
        distinct_epochs = plan.source_structure.get("distinct_epoch_count")
        segments = plan.source_structure.get("segment_count")
        for value, name, minimum in ((metadata_rows, "metadata row count", 1), (distinct_epochs, "distinct epoch count", 1), (segments, "segment count", 1)):
            _exact_int(value, f"Intel {name}", minimum)
        tail_rows = 0
        tail_by_segment: dict[int, list[Mapping[str, Any]]] = {}
        tail_seen_rows: set[str] = set()
        tail_segment_order: list[int] = []
        for index, item in enumerate(plan.dropped_tail_metadata):
            if not isinstance(item, Mapping) or set(item) != {"segment_ordinal", "epoch", "timestamp_us", "rows"}:
                raise ValueError("Intel dropped-tail metadata item shape changed")
            tail_segment = _exact_int(item["segment_ordinal"], f"Intel tail {index} segment")
            if tail_segment >= len(checked_steps):
                raise ValueError("Intel dropped-tail segment outside source roster")
            tail_segment_order.append(tail_segment)
            _exact_int(item["epoch"], f"Intel tail {index} epoch")
            _exact_int(item["timestamp_us"], f"Intel tail {index} timestamp")
            tail_rows_list = item["rows"]
            if not isinstance(tail_rows_list, list) or not tail_rows_list:
                raise ValueError("Intel dropped-tail rows are malformed")
            tail_motes: list[int] = []
            for row in tail_rows_list:
                if not isinstance(row, Mapping) or set(row) != {"row_id", "mote_id"}:
                    raise ValueError("Intel dropped-tail row shape changed")
                row_id = _text(row["row_id"], "Intel dropped-tail row ID")
                if row_id in seen_rows or row_id in tail_seen_rows:
                    raise ValueError("Intel dropped-tail row IDs must be globally unique")
                tail_seen_rows.add(row_id)
                mote = _exact_int(row["mote_id"], "Intel dropped-tail mote", 1)
                if mote > 54:
                    raise ValueError("Intel dropped-tail mote outside official roster")
                tail_motes.append(mote)
            if tail_motes != sorted(tail_motes) or len(tail_motes) != len(set(tail_motes)):
                raise ValueError("Intel dropped-tail motes must be unique ascending")
            tail_rows += len(tail_rows_list)
            tail_by_segment.setdefault(tail_segment, []).append(item)
        if tail_segment_order != sorted(tail_segment_order):
            raise ValueError("Intel dropped-tail segments must retain source order")
        groups_by_segment = {
            segment: [group for group in plan.groups if group.segment_ordinal == segment]
            for segment in range(len(checked_steps))
        }
        prior_source_epoch: int | None = None
        prior_source_timestamp: int | None = None
        for segment, steps in enumerate(checked_steps):
            segment_groups = groups_by_segment[segment]
            segment_tail = tail_by_segment.get(segment, [])
            if len(segment_groups) != steps // 512 or len(segment_tail) != steps % 512:
                raise ValueError("Intel segment block/tail roster does not match counts")
            actual_segment_rows = sum(len(group.rows) for group in segment_groups) + sum(
                len(item["rows"]) for item in segment_tail
            )
            if checked_rows[segment] != actual_segment_rows:
                raise ValueError("Intel per-segment metadata row count does not recompute")
            sequence = [
                (epoch, timestamp)
                for group in segment_groups
                for epoch, timestamp in zip(group.step_ids or (), group.timestamps_us, strict=True)
            ] + [(int(item["epoch"]), int(item["timestamp_us"])) for item in segment_tail]
            if len(sequence) != steps:
                raise ValueError("Intel reconstructed segment length changed")
            if any(right[0] <= left[0] or right[1] <= left[1] or right[1] - left[1] > 900_000_000 for left, right in zip(sequence, sequence[1:])):
                raise ValueError("Intel reconstructed segment epoch/timestamp chronology changed")
            if prior_source_epoch is not None and (
                sequence[0][0] <= prior_source_epoch or sequence[0][1] - int(prior_source_timestamp) <= 900_000_000
            ):
                raise ValueError("Intel segment boundary does not follow epoch order and >900-second gap")
            prior_source_epoch, prior_source_timestamp = sequence[-1]
        if (
            [group.group_id for group in plan.groups] != expected_group_ids
            or segments != len(checked_steps)
            or distinct_epochs != sum(checked_steps)
            or metadata_rows != sum(checked_rows)
            or plan.dropped_tail_step_count != sum(steps % 512 for steps in checked_steps)
            or len(plan.dropped_tail_metadata) != plan.dropped_tail_step_count
            or tail_rows != metadata_rows - sum(len(group.rows) for group in plan.groups)
        ):
            raise ValueError("Intel source counts do not match complete blocks and tails")
    if dict(plan.source_structure) != expected_source:
        raise ValueError("prepared-v2 source structure changed")
    if dict(plan.graph_manifest) != _expected_graph(plan):
        raise ValueError("prepared-v2 graph manifest changed")
    expected = _plan_payload(plan)
    expected["plan_sha256"] = canonical_sha256(expected)
    if dict(plan.plan_manifest) != expected:
        raise ValueError("prepared-v2 plan manifest changed")
    return plan


__all__ = [
    "AccessRecord", "CONTRACT_ID", "GroupPlan", "ObservablePreparedV2", "PayloadReader",
    "PlannedRow", "PreparationPlan", "PreparedGroup", "SPLIT_SEED", "build_graph_manifest",
    "canonical_sha256", "seal_plan", "split_for_group",
    "validate_preparation_plan",
]
