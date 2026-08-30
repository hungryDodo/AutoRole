"""Frozen, data-free contract for the real N1 Indoor/Intel v3 time bases."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
import struct
from typing import Any, Final
import unicodedata


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CONFIG_PATH: Final[Path] = (
    PROJECT_ROOT
    / "evidence/archive/configs/experiments/n1_indoor_intel_prepared_v3_contract.json"
)
CONTRACT_ID: Final[str] = "autorole_n1_indoor_intel_prepared_v3_contract_v1"
SPLIT_SEED: Final[int] = 20260812
GRID_PERIOD_US: Final[int] = 30_000_000
INTEL_SEGMENT_SPLITS: Final[dict[int, tuple[int, str]]] = {
    0: (63, "train"), 1: (24, "val"), 2: (10, "test"), 4: (62, "train"),
    5: (2, "val"), 6: (5, "test"), 7: (11, "test"),
}
EXPECTED_CONFIG_RAW_SHA256: Final[str] = (
    "5e5be999461a72aef6f3644b9aabeea43bb7d7568da3ad93abe91191f546f580"
)
EXPECTED_CONFIG_SEMANTIC_SHA256: Final[str] = (
    "df3fa8a9fc6d42e76b8b5341574cb56f9fb263a3040d0c05920b1a692bb7a363"
)
_SECTION_SHA256: Final[dict[str, str]] = {
    "execution": "786ad4a80fa8c49471aab658888f0273198bc4ecdafe5e8fc1aac5368b7f4c36",
    "shared_rules": "4a6e2708fee83c98654c15ac1d4f6c1c40a628a4487fae53d7bd29aef71e7668",
    "indoor_fire": "60b16aed452339ff838724c693f51d9960afe7275cb52e980d1b7941bfbfd36a",
    "intel_lab": "078a44368421be6daf5247de6ce1a26073b48da42d11b9d5e745399c7c205118",
    "claims": "f4e7fdcaee73170b4fa10183b5d09864907911e39f6cb94cdd5363e1b6c101e8",
}
_TOP_KEYS = frozenset({
    "schema", "schema_version", "contract_id", "status", "execution", "shared_rules",
    "anchors", "claims",
})


def _canonical_sha256(value: object) -> str:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("contract must contain finite JSON values only") from error
    return sha256(encoded).hexdigest()


def _duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _exact_mapping(value: object, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(
            f"{label} keys mismatch; missing={sorted(keys - actual)} extra={sorted(actual - keys)}"
        )
    return value


def _exact_int(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be a non-boolean integer >= {minimum}")
    return value


def split_payload(group_id: str) -> bytes:
    """Return the exact outcome-blind split payload."""

    if not isinstance(group_id, str) or not group_id or "\x00" in group_id:
        raise ValueError("group ID must be non-empty NUL-free text")
    if unicodedata.normalize("NFC", group_id) != group_id:
        raise ValueError("group ID must already use Unicode NFC")
    return (
        CONTRACT_ID.encode("utf-8")
        + b"\x00"
        + struct.pack("<Q", SPLIT_SEED)
        + b"\x00"
        + group_id.encode("utf-8")
    )


def split_bucket(group_id: str) -> int:
    return int.from_bytes(sha256(split_payload(group_id)).digest()[:8], "little") % 20


def split_name(group_id: str) -> str:
    bucket = split_bucket(group_id)
    return "train" if bucket <= 13 else "val" if bucket <= 16 else "test"


def intel_split_name(segment_ordinal: int) -> str:
    """Return the frozen metadata-only, segment-disjoint Intel split."""

    segment = _exact_int(segment_ordinal, "Intel segment ordinal")
    try:
        return INTEL_SEGMENT_SPLITS[segment][1]
    except KeyError as error:
        raise ValueError("Intel segment has no frozen complete-block split assignment") from error


def grid_index(timestamp_us: int) -> int:
    """Map one non-negative UTC timestamp to its fixed 30-second bin."""

    return _exact_int(timestamp_us, "UTC timestamp") // GRID_PERIOD_US


def grid_center_us(index: int) -> int:
    return _exact_int(index, "grid index") * GRID_PERIOD_US + GRID_PERIOD_US // 2


def _validate_critical_semantics(record: Mapping[str, Any]) -> None:
    execution = record["execution"]
    if execution != {
        "mode": "design_and_metadata_audit_only",
        "execute_authorized": False,
        "ready_to_materialize": False,
        "ready_to_train": False,
        "output_root": None,
    }:
        raise ValueError("v3 execution authority changed")
    shared = record["shared_rules"]
    if (
        shared.get("split_seed") != SPLIT_SEED
        or shared.get("split_before_payload") is not True
        or shared.get("test_policy")
        != "membership_and_raw_row_identity_only_no_value_or_label_decode"
        or shared.get("topology") != "fixed_per_dataset_policy_graph_dynamic_neighbors_false"
        or shared.get("caller_metadata_fixture_policy")
        != "untrusted_design_fixture_only_never_real_source_evidence_or_materialization_input"
        or shared.get("real_source_evidence_policy")
        != "canonical_descriptor_bound_audit_report_only_no_preparation_plan_emitted"
    ):
        raise ValueError("v3 split, test, topology, or provenance boundary changed")
    anchors = record["anchors"]
    if not isinstance(anchors, list) or len(anchors) != 2:
        raise ValueError("v3 contract requires exactly Indoor and Intel anchors")
    indoor, intel = anchors
    if not isinstance(indoor, Mapping) or not isinstance(intel, Mapping):
        raise ValueError("v3 anchor records must be mappings")
    if (
        indoor.get("dataset_id") != "indoor_fire"
        or indoor.get("grouping", {}).get("acquisition_first") is not True
        or indoor.get("grouping", {}).get("outcome_fields_allowed") is not False
        or indoor.get("grouping", {}).get("ambiguous_timestamp")
        != "drop_all_rows_if_one_utc_timestamp_occurs_in_multiple_acquisition_ids_before_split"
        or indoor.get("graph", {}).get("dynamic_neighbors") is not False
    ):
        raise ValueError("Indoor acquisition-first or fixed-graph semantics changed")
    time_grid = intel.get("time_grid", {})
    structural = intel.get("structural_filter", {})
    if (
        intel.get("dataset_id") != "intel_lab"
        or time_grid.get("period_us") != GRID_PERIOD_US
        or type(time_grid.get("period_us")) is not int
        or time_grid.get("interpolation") != "forbidden"
        or time_grid.get("split_unit")
        != "whole_contiguous_segment_all_complete_blocks_share_one_split"
        or structural.get("epoch_role")
        != "source_diagnostic_only_not_clock_not_order_not_alignment"
        or intel.get("graph", {}).get("dynamic_neighbors") is not False
    ):
        raise ValueError("Intel time-grid, epoch, or fixed-graph semantics changed")


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate all contract bytes plus independent section identities."""

    record = _exact_mapping(value, _TOP_KEYS, "v3 contract")
    if (
        record["schema"] != "autorole.n1.indoor-intel-prepared-v3.contract"
        or _exact_int(record["schema_version"], "schema version", 1) != 1
        or record["contract_id"] != CONTRACT_ID
        or record["status"] != "frozen_design_metadata_audited_not_materialized"
    ):
        raise ValueError("v3 contract identity changed")
    _validate_critical_semantics(record)
    anchors = record["anchors"]
    sections = {
        "execution": record["execution"],
        "shared_rules": record["shared_rules"],
        "indoor_fire": anchors[0],
        "intel_lab": anchors[1],
        "claims": record["claims"],
    }
    for name, section in sections.items():
        if _canonical_sha256(section) != _SECTION_SHA256[name]:
            raise ValueError(f"v3 {name} section identity changed")
    if _canonical_sha256(record) != EXPECTED_CONFIG_SEMANTIC_SHA256:
        raise ValueError("v3 canonical contract identity changed")
    return json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False))


def load_contract(path: Path = CONFIG_PATH) -> dict[str, Any]:
    candidate = Path(path)
    if candidate.is_symlink() or candidate.resolve() != CONFIG_PATH.resolve():
        raise ValueError("v3 contract must use the canonical non-symlink path")
    try:
        raw = candidate.read_bytes()
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_duplicates)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("v3 contract must be strict readable JSON") from error
    if sha256(raw).hexdigest() != EXPECTED_CONFIG_RAW_SHA256 or not isinstance(value, Mapping):
        raise ValueError("v3 raw contract identity changed")
    return validate_contract(value)


__all__ = [
    "CONFIG_PATH", "CONTRACT_ID", "EXPECTED_CONFIG_RAW_SHA256",
    "EXPECTED_CONFIG_SEMANTIC_SHA256", "GRID_PERIOD_US", "INTEL_SEGMENT_SPLITS", "SPLIT_SEED",
    "grid_center_us", "grid_index", "intel_split_name", "load_contract", "split_bucket",
    "split_name", "split_payload",
    "validate_contract",
]
