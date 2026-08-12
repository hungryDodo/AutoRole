"""Explicit, fail-closed cross-dataset shared-core parent lineage for N1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from typing import Any


LINEAGE_SCHEMA = "autorole.n1-cross-dataset-parent-lineage.v1"
ANCHOR_DATASETS = ("uci_hydraulic_ps1", "indoor_fire", "intel_lab")
MANIFEST_KEYS = (
    "source_manifest_sha256", "split_manifest_sha256", "graph_manifest_sha256",
    "normalization_manifest_sha256",
)


def _canonical_sha(value: Mapping[str, Any]) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a 64-character SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be a hexadecimal SHA-256") from error
    if value != value.lower():
        raise ValueError(f"{label} must use lowercase SHA-256")
    return value


def _exact(value: object, expected: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(f"{label} has unexpected keys; missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    return value


def _manifests(value: object, label: str) -> dict[str, str]:
    record = _exact(value, frozenset(MANIFEST_KEYS), label)
    return {key: _sha(record[key], f"{label}.{key}") for key in MANIFEST_KEYS}


def _initialization_id(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise ValueError("child initialization ID must be a non-empty bounded string")
    return value


def _validate_lineage_structure(lineage: Mapping[str, Any]) -> Mapping[str, Any]:
    record = _exact(lineage, frozenset({
        "schema", "parent_kind", "transfer_scope", "parent_anchor_ids",
        "parent_contract_sha256", "parent_n0_roster_sha256", "parent_checkpoint_sha256",
        "parent_source_contract_sha256", "parent_config_sha256", "parent_training_fingerprint",
        "parent_manifest_hashes", "child_dataset_id", "child_data_fingerprint",
        "child_manifest_hashes", "child_initialization_id", "lineage_sha256",
    }), "cross-dataset parent lineage")
    if (
        record["schema"] != LINEAGE_SCHEMA
        or record["parent_kind"] != "n1_cross_dataset_shared_core"
        or record["transfer_scope"] != "shared_core_only"
    ):
        raise ValueError("ordinary same-dataset checkpoint is not an N1 cross-dataset parent")
    anchors = record["parent_anchor_ids"]
    if not isinstance(anchors, Sequence) or isinstance(anchors, (str, bytes)) or list(anchors) != list(ANCHOR_DATASETS):
        raise ValueError("cross-dataset parent anchor roster changed")
    for key in (
        "parent_contract_sha256", "parent_n0_roster_sha256", "parent_checkpoint_sha256",
        "parent_source_contract_sha256", "parent_config_sha256", "parent_training_fingerprint",
        "child_data_fingerprint", "lineage_sha256",
    ):
        _sha(record[key], key)
    _manifests(record["parent_manifest_hashes"], "parent manifest hashes")
    _manifests(record["child_manifest_hashes"], "child manifest hashes")
    _initialization_id(record["child_initialization_id"])
    if record["child_dataset_id"] not in ANCHOR_DATASETS:
        raise ValueError("N1 child dataset must be one of the three anchors")
    if record["child_data_fingerprint"] == record["parent_training_fingerprint"]:
        raise ValueError("cross-dataset parent cannot bypass ordinary same-dataset fingerprint binding")
    unsigned = dict(record)
    declared = unsigned.pop("lineage_sha256")
    if declared != _canonical_sha(unsigned):
        raise ValueError("cross-dataset parent lineage SHA-256 is invalid")
    return record


def build_cross_dataset_parent_lineage(
    *,
    parent_contract_sha256: str,
    parent_n0_roster_sha256: str,
    parent_checkpoint_sha256: str,
    parent_source_contract_sha256: str,
    parent_config_sha256: str,
    parent_training_fingerprint: str,
    parent_manifest_hashes: Mapping[str, str],
    child_dataset_id: str,
    child_data_fingerprint: str,
    child_manifest_hashes: Mapping[str, str],
    child_initialization_id: str,
) -> dict[str, Any]:
    """Bind a cross-dataset shared-core edge without loading either checkpoint or data."""

    if child_dataset_id not in ANCHOR_DATASETS:
        raise ValueError("N1 child dataset must be one of the three anchors")
    parent_fingerprint = _sha(parent_training_fingerprint, "parent training fingerprint")
    child_fingerprint = _sha(child_data_fingerprint, "child data fingerprint")
    if child_fingerprint == parent_fingerprint:
        raise ValueError("cross-dataset parent cannot bypass ordinary same-dataset fingerprint binding")
    record: dict[str, Any] = {
        "schema": LINEAGE_SCHEMA,
        "parent_kind": "n1_cross_dataset_shared_core",
        "transfer_scope": "shared_core_only",
        "parent_anchor_ids": list(ANCHOR_DATASETS),
        "parent_contract_sha256": _sha(parent_contract_sha256, "parent contract"),
        "parent_n0_roster_sha256": _sha(parent_n0_roster_sha256, "parent N0 roster"),
        "parent_checkpoint_sha256": _sha(parent_checkpoint_sha256, "parent checkpoint"),
        "parent_source_contract_sha256": _sha(parent_source_contract_sha256, "parent source contract"),
        "parent_config_sha256": _sha(parent_config_sha256, "parent config"),
        "parent_training_fingerprint": parent_fingerprint,
        "parent_manifest_hashes": _manifests(parent_manifest_hashes, "parent manifest hashes"),
        "child_dataset_id": child_dataset_id,
        "child_data_fingerprint": child_fingerprint,
        "child_manifest_hashes": _manifests(child_manifest_hashes, "child manifest hashes"),
        "child_initialization_id": _initialization_id(child_initialization_id),
    }
    record["lineage_sha256"] = _canonical_sha(record)
    _validate_lineage_structure(record)
    return record


def validate_cross_dataset_parent_lineage(
    lineage: Mapping[str, Any],
    *,
    expected_parent_bindings: Mapping[str, Any],
    expected_child_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a N1-only parent edge against caller-owned parent and child bindings."""

    record = _validate_lineage_structure(lineage)
    expected = _exact(expected_parent_bindings, frozenset({
        "parent_contract_sha256", "parent_n0_roster_sha256", "parent_checkpoint_sha256",
        "parent_source_contract_sha256", "parent_config_sha256", "parent_training_fingerprint",
        "parent_manifest_hashes",
    }), "expected parent bindings")
    for key in (
        "parent_contract_sha256", "parent_n0_roster_sha256", "parent_checkpoint_sha256",
        "parent_source_contract_sha256", "parent_config_sha256", "parent_training_fingerprint",
    ):
        _sha(expected[key], f"expected parent bindings.{key}")
    _manifests(expected["parent_manifest_hashes"], "expected parent bindings.parent manifests")
    if any(record[key] != expected[key] for key in expected):
        raise ValueError("cross-dataset parent binding was substituted")
    child_expected = _exact(expected_child_bindings, frozenset({
        "child_dataset_id", "child_data_fingerprint", "child_manifest_hashes", "child_initialization_id",
    }), "expected child bindings")
    _sha(child_expected["child_data_fingerprint"], "expected child bindings.child data fingerprint")
    _manifests(child_expected["child_manifest_hashes"], "expected child bindings.child manifests")
    _initialization_id(child_expected["child_initialization_id"])
    if child_expected["child_dataset_id"] not in ANCHOR_DATASETS:
        raise ValueError("expected child binding dataset is not an N1 anchor")
    if any(record[key] != child_expected[key] for key in child_expected):
        raise ValueError("cross-dataset child binding was substituted")
    return json.loads(json.dumps(record))


def check_child_initialization_reservation_snapshot(
    lineage: Mapping[str, Any],
    *,
    expected_parent_bindings: Mapping[str, Any],
    expected_child_bindings: Mapping[str, Any],
    reserved_child_initialization_ids: Sequence[str],
) -> None:
    """Check a caller-owned reservation snapshot; it neither writes nor persists consumption."""

    checked = validate_cross_dataset_parent_lineage(
        lineage,
        expected_parent_bindings=expected_parent_bindings,
        expected_child_bindings=expected_child_bindings,
    )
    if checked["child_initialization_id"] in reserved_child_initialization_ids:
        raise ValueError("child initialization ID is present in the caller reservation snapshot")


__all__ = [
    "ANCHOR_DATASETS", "LINEAGE_SCHEMA", "MANIFEST_KEYS", "build_cross_dataset_parent_lineage",
    "check_child_initialization_reservation_snapshot", "validate_cross_dataset_parent_lineage",
]
