"""Untrusted metadata fixtures for the real-timebase N1 prepared-v3 design.

These records exercise deterministic grouping and window semantics on caller-supplied
metadata.  They are deliberately not canonical-source evidence and cannot authorize
materialization or training.  Real-source evidence is emitted only by the descriptor-
bound audit in :mod:`autorole.data.n1_real_timebase_v3`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any

from autorole.data.n1_anchor_manifests import (
    INTEL_EDGE_ROSTER_SHA256,
    INTEL_NODE_IDS,
    build_static_graph_manifest,
)
from autorole.experiment import n1_indoor_intel_prepared_v3_contract as _contract
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import intel_split_name, split_name


INDOOR_NODE_IDS = (
    "sensornode0008", "sensornode0009", "sensornode0010", "sensornode0011",
    "sensornode0012", "sensornode0013", "sensornode0014", "sensornode0015",
    "sensornode0016",
)


def canonical_sha256(value: object) -> str:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("prepared-v3 evidence must be finite JSON") from error
    return sha256(encoded).hexdigest()


def exact_int(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be a non-boolean integer >= {minimum}")
    return value


def exact_text(value: object, label: str, *, forbid_separator: bool = False) -> str:
    import unicodedata

    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"{label} must be non-empty NUL-free text")
    if unicodedata.normalize("NFC", value) != value:
        raise ValueError(f"{label} must already use Unicode NFC")
    if forbid_separator and "\x1f" in value:
        raise ValueError(f"{label} cannot contain the group separator")
    return value


@dataclass(frozen=True)
class PlannedRowV3:
    row_id: str
    source_offset: int
    time_index: int
    node_index: int
    source_timestamp_us: int
    source_step_id: int | None


@dataclass(frozen=True)
class GroupPlanV3:
    group_id: str
    reset_id: str
    split: str
    segment_ordinal: int
    block_ordinal: int
    acquisition_id: str | None
    timestamps_us: tuple[int, ...]
    step_ids: None
    rows: tuple[PlannedRowV3, ...]
    window_starts: tuple[int, ...]


@dataclass(frozen=True)
class MetadataFixturePlanV3:
    dataset_id: str
    channel_count: int
    node_ids: tuple[str, ...]
    groups: tuple[GroupPlanV3, ...]
    graph_manifest: Mapping[str, Any]
    caller_metadata_summary: Mapping[str, Any]
    evidence_class: str
    real_source_bound: bool
    materialization_authorized: bool
    training_authorized: bool
    plan_manifest: Mapping[str, Any]


def build_graph_manifest_v3(dataset_id: str) -> dict[str, Any]:
    """Reuse the independently frozen static policy graphs, never a radio claim."""

    _contract.load_contract()
    if dataset_id == "indoor_fire":
        source = build_static_graph_manifest(
            "indoor_fire", node_ids=INDOOR_NODE_IDS, seed=_contract.SPLIT_SEED,
        )
        expected_edge_hash = "16a0a7f723c4f0a5c43580f8327be2592bd3201d069dd991d33159c4bd364e2b"
        payload: dict[str, Any] = {
            "schema": "autorole.n1.prepared-v3-graph.v1",
            "dataset_id": dataset_id,
            "semantics": "seeded_static_virtual_policy_graph_not_physical_or_native_geometry",
            "node_ids": list(INDOOR_NODE_IDS),
            "edges": source["edges"],
            "directed": False,
            "seed": _contract.SPLIT_SEED,
            "edge_roster_sha256": expected_edge_hash,
            "dynamic_neighbors": False,
        }
        if canonical_sha256({"edges": payload["edges"]}) != expected_edge_hash:
            raise ValueError("Indoor v3 edge roster changed")
    elif dataset_id == "intel_lab":
        source = build_static_graph_manifest("intel_lab", node_ids=INTEL_NODE_IDS)
        payload = {
            "schema": "autorole.n1.prepared-v3-graph.v1",
            "dataset_id": dataset_id,
            "semantics": "static_coordinate_derived_policy_graph_not_physical_radio",
            "node_ids": list(INTEL_NODE_IDS),
            "edges": source["edges"],
            "directed": True,
            "seed": None,
            "edge_roster_sha256": INTEL_EDGE_ROSTER_SHA256,
            "dynamic_neighbors": False,
        }
    else:
        raise ValueError("prepared-v3 supports only Indoor and Intel")
    payload["manifest_sha256"] = canonical_sha256(payload)
    return payload


def _row_payload(row: PlannedRowV3) -> dict[str, Any]:
    return {
        "row_id": row.row_id,
        "source_offset": row.source_offset,
        "time_index": row.time_index,
        "node_index": row.node_index,
        "source_timestamp_us": row.source_timestamp_us,
        "source_step_id": row.source_step_id,
    }


def _group_payload(group: GroupPlanV3) -> dict[str, Any]:
    return {
        "group_id": group.group_id,
        "reset_id": group.reset_id,
        "split": group.split,
        "segment_ordinal": group.segment_ordinal,
        "block_ordinal": group.block_ordinal,
        "acquisition_id": group.acquisition_id,
        "timestamps_us": list(group.timestamps_us),
        "step_ids": None,
        "rows": [_row_payload(row) for row in group.rows],
        "window_starts": list(group.window_starts),
    }


def _fixture_payload(plan: MetadataFixturePlanV3) -> dict[str, Any]:
    return {
        "schema": "autorole.n1.prepared-v3-untrusted-metadata-fixture.v1",
        "design_contract_id_reference": _contract.CONTRACT_ID,
        "evidence_class": plan.evidence_class,
        "real_source_bound": plan.real_source_bound,
        "source_audit_receipt_sha256": None,
        "materialization_authorized": plan.materialization_authorized,
        "training_authorized": plan.training_authorized,
        "dataset_id": plan.dataset_id,
        "channel_count": plan.channel_count,
        "node_ids": list(plan.node_ids),
        "groups": [_group_payload(group) for group in plan.groups],
        "graph_manifest": dict(plan.graph_manifest),
        "caller_metadata_summary": dict(plan.caller_metadata_summary),
        "test_payload_policy": "membership_and_raw_row_identity_only_no_value_or_label_decode",
    }


def _seal_fixture_plan_v3(
    *,
    dataset_id: str,
    channel_count: int,
    node_ids: tuple[str, ...],
    groups: tuple[GroupPlanV3, ...],
    caller_metadata_summary: Mapping[str, Any],
) -> MetadataFixturePlanV3:
    draft = MetadataFixturePlanV3(
        dataset_id, channel_count, node_ids, groups, build_graph_manifest_v3(dataset_id),
        dict(caller_metadata_summary),
        "untrusted_caller_supplied_metadata_fixture",
        False,
        False,
        False,
        {},
    )
    manifest = _fixture_payload(draft)
    manifest["fixture_sha256"] = canonical_sha256(manifest)
    result = MetadataFixturePlanV3(**{**draft.__dict__, "plan_manifest": manifest})
    _validate_fixture_plan_manifest_v3(result)
    return result


def _validate_fixture_plan_manifest_v3(
    plan: MetadataFixturePlanV3,
) -> MetadataFixturePlanV3:
    """Recompute one explicitly untrusted caller-metadata fixture."""

    _contract.load_contract()
    if type(plan) is not MetadataFixturePlanV3:
        raise ValueError("prepared-v3 metadata fixture has the wrong type")
    if (
        plan.evidence_class != "untrusted_caller_supplied_metadata_fixture"
        or plan.real_source_bound is not False
        or plan.materialization_authorized is not False
        or plan.training_authorized is not False
    ):
        raise ValueError("prepared-v3 metadata fixture authority changed")
    expected = {"indoor_fire": (5, INDOOR_NODE_IDS), "intel_lab": (4, INTEL_NODE_IDS)}
    if plan.dataset_id not in expected:
        raise ValueError("prepared-v3 dataset changed")
    channels, nodes = expected[plan.dataset_id]
    if type(plan.channel_count) is not int or plan.channel_count != channels or plan.node_ids != nodes:
        raise ValueError("prepared-v3 channel or node roster changed")
    if not isinstance(plan.groups, tuple) or not plan.groups:
        raise ValueError("prepared-v3 requires an immutable non-empty group roster")
    if not isinstance(plan.caller_metadata_summary, Mapping):
        raise ValueError("prepared-v3 caller metadata summary must be a mapping")
    seen_groups: set[str] = set()
    seen_rows: set[str] = set()
    prior_pair: tuple[int, int] | None = None
    for group in plan.groups:
        if type(group) is not GroupPlanV3:
            raise ValueError("prepared-v3 groups must be exact records")
        exact_text(group.group_id, "group ID")
        exact_text(group.reset_id, "reset ID")
        if group.group_id in seen_groups or group.reset_id != group.group_id:
            raise ValueError("group/reset IDs must be unique and identical")
        seen_groups.add(group.group_id)
        segment = exact_int(group.segment_ordinal, "segment ordinal")
        block = exact_int(group.block_ordinal, "block ordinal")
        pair = (segment, block)
        if prior_pair is not None and pair <= prior_pair:
            raise ValueError("prepared-v3 group order changed")
        prior_pair = pair
        expected_split = (
            split_name(group.group_id)
            if plan.dataset_id == "indoor_fire"
            else intel_split_name(segment)
        )
        if group.split != expected_split:
            raise ValueError("prepared-v3 group split bytes changed")
        if group.step_ids is not None or not isinstance(group.timestamps_us, tuple):
            raise ValueError("prepared-v3 uses canonical timestamps, not shared epoch IDs")
        timestamps = tuple(exact_int(value, "group timestamp") for value in group.timestamps_us)
        if not timestamps or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("prepared-v3 group timestamps must be strictly increasing")
        if plan.dataset_id == "indoor_fire":
            exact_text(group.acquisition_id, "Indoor acquisition", forbid_separator=True)
            cadence, length, stride = 10_000_000, 32, 8
            if block != 0:
                raise ValueError("Indoor groups have block ordinal zero")
        else:
            if group.acquisition_id is not None or len(timestamps) != 512:
                raise ValueError("Intel groups are fixed 512-bin blocks without acquisition IDs")
            cadence, length, stride = _contract.GRID_PERIOD_US, 64, 16
            if any(value != _contract.grid_center_us(_contract.grid_index(value)) for value in timestamps):
                raise ValueError("Intel group timestamps must be exact grid centers")
        if any(b - a != cadence for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("prepared-v3 group cadence changed")
        expected_windows = tuple(range(0, len(timestamps) - length + 1, stride))
        if group.window_starts != expected_windows:
            raise ValueError("prepared-v3 window roster changed")
        positions: list[tuple[int, int]] = []
        for row in group.rows:
            if type(row) is not PlannedRowV3:
                raise ValueError("prepared-v3 planned row has wrong type")
            exact_text(row.row_id, "row ID")
            if row.row_id in seen_rows:
                raise ValueError("prepared-v3 row IDs must be globally unique")
            seen_rows.add(row.row_id)
            exact_int(row.source_offset, "row source offset")
            time_index = exact_int(row.time_index, "row time index")
            node_index = exact_int(row.node_index, "row node index")
            source_time = exact_int(row.source_timestamp_us, "row source timestamp")
            if time_index >= len(timestamps) or node_index >= len(nodes):
                raise ValueError("prepared-v3 row index is outside its tensor")
            if plan.dataset_id == "indoor_fire":
                if source_time != timestamps[time_index] or row.source_step_id is not None:
                    raise ValueError("Indoor source row time/step identity changed")
            else:
                exact_int(row.source_step_id, "Intel diagnostic epoch")
                if _contract.grid_index(source_time) != _contract.grid_index(timestamps[time_index]):
                    raise ValueError("Intel selected row left its frozen UTC bin")
            positions.append((time_index, node_index))
        if positions != sorted(positions) or len(positions) != len(set(positions)):
            raise ValueError("prepared-v3 rows must be unique canonical time/node cells")
        if {time for time, _ in positions} != set(range(len(timestamps))):
            raise ValueError("each retained time bin needs at least one source row")
    if dict(plan.graph_manifest) != build_graph_manifest_v3(plan.dataset_id):
        raise ValueError("prepared-v3 static graph changed")
    manifest = _fixture_payload(plan)
    manifest["fixture_sha256"] = canonical_sha256(manifest)
    if dict(plan.plan_manifest) != manifest:
        raise ValueError("prepared-v3 metadata fixture manifest changed")
    return plan


def require_real_source_bound_plan_v3(plan: MetadataFixturePlanV3) -> None:
    """Reject fixtures at any future real-source materialization ingress."""

    _validate_fixture_plan_manifest_v3(plan)
    raise PermissionError(
        "caller-supplied metadata fixtures are not real-source evidence or materialization inputs"
    )


__all__ = [
    "GroupPlanV3", "INDOOR_NODE_IDS", "MetadataFixturePlanV3", "PlannedRowV3",
    "build_graph_manifest_v3", "canonical_sha256", "exact_int", "exact_text",
    "require_real_source_bound_plan_v3",
]
