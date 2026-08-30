"""Source-bound six-node UCI Hydraulic materialization for prospective tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from autorole.data.types import SensorGraphData, load_sensor_graph, save_sensor_graph
from autorole.data.uci_hydraulic import (
    PRESSURE_SENSORS,
    discover_hydraulic_files,
    load_uci_hydraulic_dataset,
)


ARCHIVE_SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
EXPECTED_CYCLES = 2_205
STEPS_PER_CYCLE = 60
EXPECTED_GROUPS = 194


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _split_name_by_row(data: SensorGraphData) -> np.ndarray:
    if data.split is None:
        raise ValueError("UCI Hydraulic materialization requires a declared split")
    owners = np.full(data.x.shape[0], "", dtype="<U5")
    for name in ("train", "val", "test"):
        indices = np.asarray(getattr(data.split, name), dtype=np.int64)
        if np.any(owners[indices] != ""):
            raise ValueError("UCI Hydraulic split rows overlap")
        owners[indices] = name
    if np.any(owners == ""):
        raise ValueError("UCI Hydraulic split does not cover every row")
    return owners


def audit_native_split(data: SensorGraphData) -> dict[str, Any]:
    """Validate source groups and cycle boundaries without scoring test outcomes."""

    expected_shape = (EXPECTED_CYCLES * STEPS_PER_CYCLE, len(PRESSURE_SENSORS), 1)
    if data.x.shape != expected_shape or data.mask.shape != expected_shape:
        raise ValueError(f"UCI Hydraulic native tensor shape changed: {data.x.shape}")
    if tuple(data.node_ids) != PRESSURE_SENSORS or data.channel_names != ["pressure_bar"]:
        raise ValueError("UCI Hydraulic native node/channel identity changed")
    if not np.all(data.mask == 1.0):
        raise ValueError("UCI Hydraulic pressure source unexpectedly contains missing values")
    if data.metadata.get("split_strategy") != "binary_stratified_complete_groups":
        raise ValueError("UCI Hydraulic split is not stratified over complete groups")
    groups = np.asarray(data.metadata.get("groups_by_time"), dtype=np.int64)
    resets = np.asarray(data.metadata.get("sequence_reset_indices"), dtype=np.int64)
    if groups.shape != (expected_shape[0],) or np.unique(groups).size != EXPECTED_GROUPS:
        raise ValueError("UCI Hydraulic source-group ledger changed")
    if not np.array_equal(resets, np.arange(0, expected_shape[0], STEPS_PER_CYCLE)):
        raise ValueError("UCI Hydraulic cycle reset ledger changed")
    owners = _split_name_by_row(data)
    split_groups: dict[str, list[int]] = {}
    split_cycle_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    cycle_rows: list[tuple[int, int, int, str]] = []
    for cycle, start in enumerate(resets.tolist()):
        end = start + STEPS_PER_CYCLE
        row_owners = np.unique(owners[start:end])
        row_groups = np.unique(groups[start:end])
        if row_owners.size != 1 or row_groups.size != 1:
            raise ValueError("UCI Hydraulic cycle crosses a split or source-group boundary")
        owner = str(row_owners[0])
        split_cycle_counts[owner] += 1
        cycle_rows.append((cycle, start, int(row_groups[0]), owner))
    for name in ("train", "val", "test"):
        member_groups = sorted(set(int(value) for value in groups[owners == name]))
        if not member_groups:
            raise ValueError(f"UCI Hydraulic {name} split has no source groups")
        split_groups[name] = member_groups
    if any(
        set(split_groups[left]) & set(split_groups[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("UCI Hydraulic source groups overlap across splits")
    if {name: len(values) for name, values in split_groups.items()} != {
        "train": 135,
        "val": 29,
        "test": 30,
    }:
        raise ValueError("UCI Hydraulic split-group counts changed")
    if split_cycle_counts != {"train": 1_705, "val": 236, "test": 264}:
        raise ValueError("UCI Hydraulic split-cycle counts changed")
    return {
        "shape": list(expected_shape),
        "node_ids": list(PRESSURE_SENSORS),
        "steps_per_cycle": STEPS_PER_CYCLE,
        "cycle_count": EXPECTED_CYCLES,
        "group_count": EXPECTED_GROUPS,
        "split_group_counts": {name: len(values) for name, values in split_groups.items()},
        "split_cycle_counts": split_cycle_counts,
        "split_groups_sha256": _canonical_sha256(split_groups),
        "cycle_assignment_sha256": _canonical_sha256(cycle_rows),
        "test_policy": "identity_materialized_but_model_outputs_not_scored",
    }


def validate_materialized_child(path: str | Path) -> dict[str, Any]:
    child = Path(path)
    data = load_sensor_graph(child, normalize=False)
    audit = audit_native_split(data)
    if data.normalization is None:
        raise ValueError("UCI Hydraulic materialization lacks sealed normalization")
    contract = data.normalization.contract
    if (
        contract.get("method") != "q7_robust_symmetric"
        or contract.get("fit_split") != "train_only"
        or not isinstance(contract.get("train_split_sha256"), str)
        or not isinstance(contract.get("transform_sha256"), str)
    ):
        raise ValueError("UCI Hydraulic normalization contract is not prospectively sealed")
    normalized = load_sensor_graph(child, normalize=True)
    if not np.isfinite(normalized.x).all():
        raise ValueError("UCI Hydraulic normalized tensor is not finite")
    audit.update(
        {
            "data_npz_sha256": _sha256(child / "data.npz"),
            "metadata_sha256": _sha256(child / "metadata.json"),
            "normalization_transform_sha256": contract["transform_sha256"],
        }
    )
    return audit


def materialize(data_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Create one immutable child from the seven native source text files."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    data = load_uci_hydraulic_dataset(
        data_root,
        steps_per_cycle=STEPS_PER_CYCLE,
        expected_archive_sha256=ARCHIVE_SHA256,
    )
    split_audit = audit_native_split(data)
    data.metadata = {
        **data.metadata,
        "materialization_schema": "autorole.uci-hydraulic-six-native-q7.v1",
        "prospective_task_scope": [
            "train_validation_native_pump_leakage_multiclass",
            "train_validation_native_pressure_masked_reconstruction",
        ],
        "test_outcome_policy": "materialize_identity_only_do_not_score_or_select",
        "split_audit": split_audit,
    }
    data.fit_normalization(
        method="q7_robust_symmetric",
        percentile=99.9,
        q7_target=0.95,
    )
    child = output / "uci_hydraulic_six_pressure_q7"
    save_sensor_graph(data, child)
    validation = validate_materialized_child(child)
    sources = discover_hydraulic_files(data_root)
    result = {
        "schema": "autorole.uci-hydraulic-native-materialization.result.v1",
        "schema_version": 1,
        "archive_sha256": ARCHIVE_SHA256,
        "raw_source_sha256": {
            name: _sha256(path) for name, path in sorted(sources.items())
        },
        "child": {
            "relative_path": child.relative_to(output).as_posix(),
            **validation,
        },
        "claim_boundary": [
            "The six nodes are native pressure sensors with a homogeneous scalar interface.",
            "No physical sensor coordinates or radio topology are available; later virtual graphs are communication stress tests only.",
            "The test child is materialized for immutable identity but no model output is scored against test outcomes in this phase.",
            "Materialization and split eligibility do not make a later experiment paper-eligible by themselves.",
        ],
    }
    result_path = output / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


__all__ = [
    "ARCHIVE_SHA256",
    "audit_native_split",
    "materialize",
    "validate_materialized_child",
]
