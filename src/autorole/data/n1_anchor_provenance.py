"""Read-only, fail-closed N1 anchor provenance readiness reconstruction.

This module deliberately does not change a prepared artifact, create a manifest on
disk, or authorize N1 training.  It merely derives a UCI evidence bundle from the
already pinned official raw/prepared bytes.  Indoor Fire and Intel remain explicit
``NOT_READY`` records where their stored metadata cannot prove the required window
and reset identities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np

from autorole.data.n1_anchor_manifests import (
    PREPARED_ROOTS,
    PROJECT_DATA_ROOT,
    RAW_ROOT_NAMES,
    SplitSpan,
    build_fold_local_q7_normalization_manifest,
    build_source_manifest,
    build_split_manifest,
    build_static_graph_manifest,
    canonical_sha256,
    sha256_file,
    validate_anchor_manifest_bundle,
)
from autorole.data.paths import resolve_data_root


_ANCHORS = ("uci_hydraulic_ps1", "indoor_fire", "intel_lab")
_UCI = "uci_hydraulic_ps1"
_SCHEMA = "autorole.n1.anchor-provenance-readiness.v1"
_BUNDLE_SCHEMA = "autorole.n1.uci-hydraulic-anchor-bundle.v1"
_HEX = frozenset("0123456789abcdef")


def _exact(value: object, keys: frozenset[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(f"{name} keys mismatch; missing={sorted(keys - actual)} extra={sorted(actual - keys)}")
    return value


def _sha(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - _HEX:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _canonical_project_root(value: Path) -> Path:
    if value.resolve() != PROJECT_DATA_ROOT.resolve():
        raise ValueError("data root must be the canonical project data root")
    return PROJECT_DATA_ROOT


def _configured_raw_root(value: Path | None) -> Path:
    configured = resolve_data_root().resolve()
    candidate = configured if value is None else value.resolve()
    if candidate != configured:
        raise ValueError("external raw root is not the configured read-only data root")
    return configured


def _safe_regular(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("source roster relative path is unsafe")
    candidate = root / path
    try:
        candidate.resolve(strict=False).relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("source roster path escapes root") from error
    cursor = candidate
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError("source roster contains symlink")
        cursor = cursor.parent
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("source roster requires regular files")
    return candidate


def _verify_roster(root: Path, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    verified: list[dict[str, str]] = []
    for row in rows:
        item = _exact(row, frozenset({"relative_path", "sha256"}), "source roster row")
        relative, expected = item["relative_path"], _sha(item["sha256"], "source roster SHA-256")
        if not isinstance(relative, str) or not relative:
            raise ValueError("source roster relative path is invalid")
        actual = sha256_file(_safe_regular(root, relative))
        if actual != expected:
            raise ValueError("source roster hash mismatch")
        verified.append({"relative_path": relative, "sha256": actual})
    return verified


def _load_json(path: Path) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise ValueError(f"duplicate JSON key: {key!r}")
            output[key] = value
        return output

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("prepared metadata must be readable strict JSON") from error
    if not isinstance(value, dict):
        raise ValueError("prepared metadata must be an object")
    return value


def _load_uci_prepared(root: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str, str]:
    data_path = _safe_regular(root, "data.npz")
    metadata_path = _safe_regular(root, "metadata.json")
    data_sha, metadata_sha = sha256_file(data_path), sha256_file(metadata_path)
    expected = {
        row["relative_path"]: row["sha256"]
        for row in build_source_manifest(_UCI)["prepared_files"]
    }
    if data_sha != expected["data.npz"] or metadata_sha != expected["metadata.json"]:
        raise ValueError("UCI prepared bytes do not match the code-bound source manifest")
    try:
        with np.load(data_path, allow_pickle=False) as archive:
            values = np.asarray(archive["x"])
            mask = np.asarray(archive["mask"])
    except (OSError, KeyError, ValueError) as error:
        raise ValueError("UCI prepared tensor must expose safe x/mask arrays") from error
    return values, mask, _load_json(metadata_path), data_sha, metadata_sha


def _complete_partition(split: object, length: int) -> dict[int, str]:
    if not isinstance(split, Mapping) or set(split) != {"train", "val", "test"}:
        raise ValueError("UCI prepared split must name exactly train/val/test")
    assignment: dict[int, str] = {}
    for name in ("train", "val", "test"):
        indices = split[name]
        if not isinstance(indices, list) or not indices:
            raise ValueError("UCI prepared split indices are malformed")
        if any(type(index) is not int or index < 0 or index >= length for index in indices):
            raise ValueError("UCI prepared split index is outside tensor")
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError("UCI prepared split indices must be unique and sorted")
        for index in indices:
            if index in assignment:
                raise ValueError("UCI prepared split overlaps")
            assignment[index] = name
    if set(assignment) != set(range(length)):
        raise ValueError("UCI prepared split must cover every tensor time")
    return assignment


def _uci_spans(metadata: Mapping[str, Any], length: int) -> list[SplitSpan]:
    nested = metadata.get("metadata")
    if not isinstance(nested, Mapping):
        raise ValueError("UCI prepared metadata lacks nested source metadata")
    required = {
        "dataset", "node_construction", "downsample", "expected_period_seconds",
        "groups_by_time", "sequence_reset_indices", "split_groups", "split_strategy",
        "group_id_schema", "label_provenance", "source",
    }
    if not required.issubset(nested):
        raise ValueError("UCI prepared metadata lacks group/reset/source evidence")
    if (
        nested["dataset"] != "uci_hydraulic_pressure"
        or nested["node_construction"] != "native_homogeneous_pressure_sensors"
        or nested["downsample"] != "block_mean_to_60_steps_per_60s_cycle"
        or nested["expected_period_seconds"] != 1.0
        or nested["group_id_schema"] != "zero_based_contiguous_profile_run"
        or nested["label_provenance"] != "profile.txt:pump_leakage>0"
        or nested["split_strategy"] != "binary_stratified_complete_groups"
    ):
        raise ValueError("UCI prepared metadata identity changed")
    groups = nested["groups_by_time"]
    resets = nested["sequence_reset_indices"]
    if not isinstance(groups, list) or len(groups) != length or any(type(value) is not int for value in groups):
        raise ValueError("UCI groups_by_time must bind every prepared time step")
    expected_resets = list(range(0, length, 60))
    if resets != expected_resets or length % 60:
        raise ValueError("UCI reset evidence must bind each complete 60-step cycle")
    assignment = _complete_partition(metadata.get("split"), length)
    split_groups = nested["split_groups"]
    if not isinstance(split_groups, Mapping) or set(split_groups) != {"train", "val", "test"}:
        raise ValueError("UCI split group evidence is malformed")
    group_assignment: dict[int, str] = {}
    for name in ("train", "val", "test"):
        members = split_groups[name]
        if not isinstance(members, list) or any(type(value) is not int for value in members):
            raise ValueError("UCI split group evidence must be integer profile runs")
        for profile in members:
            if profile in group_assignment:
                raise ValueError("UCI profile run leaks across split groups")
            group_assignment[profile] = name
    if set(group_assignment) != set(groups):
        raise ValueError("UCI split groups must cover exactly the prepared profile runs")
    spans: list[SplitSpan] = []
    for cycle, start in enumerate(expected_resets):
        stop = start + 60
        profile = groups[start]
        if any(value != profile for value in groups[start:stop]):
            raise ValueError("UCI acquisition-cycle window crosses a profile group")
        split = group_assignment.get(profile)
        if split is None or any(assignment[index] != split for index in range(start, stop)):
            raise ValueError("UCI cycle split does not match source group assignment")
        spans.append(SplitSpan(f"cycle_{cycle:04d}:profile_{profile}", split, start, stop, f"cycle_{cycle:04d}"))
    return spans


def _array_sha(array: np.ndarray) -> str:
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return sha256(array.tobytes()).hexdigest()


def _saturation_diagnostics(
    values: np.ndarray, mask: np.ndarray, split_manifest: Mapping[str, Any], normalization: Mapping[str, Any],
) -> dict[str, Any]:
    split_rows = {row["split"]: [] for row in split_manifest["spans"]}
    for row in split_manifest["spans"]:
        split_rows[row["split"]].extend(range(row["start"], row["stop"]))
    center = float(normalization["center"][0])
    denominator = float(normalization["denominator"][0])
    diagnostics: dict[str, Any] = {"fit_scope": "train_only", "clip_abs": 1.0, "q7_scale": 127, "splits": {}}
    # Test spans stay bound in the split manifest, but no test tensor value is
    # selected, summarized, or emitted by this readiness child.
    for name in ("train", "val"):
        indices = np.asarray(split_rows[name], dtype=np.int64)
        selected = values[indices][mask[indices].astype(bool)]
        normalized = (selected.astype(np.float64) - center) / denominator
        saturated = np.abs(normalized) > 1.0
        diagnostics["splits"][name] = {
            "observed_count": int(selected.size), "saturated_count": int(saturated.sum()),
            "saturation_fraction": float(saturated.mean()) if selected.size else 0.0,
        }
    return diagnostics


def _normalization_evidence(
    values: np.ndarray, mask: np.ndarray, split_manifest: Mapping[str, Any], data_sha: str,
) -> dict[str, Any]:
    normalization = build_fold_local_q7_normalization_manifest(_UCI, values, mask, split_manifest, fold_id="uci_official_v1")
    indices = {
        name: np.asarray([index for row in split_manifest["spans"] if row["split"] == name for index in range(row["start"], row["stop"])], dtype=np.int64)
        for name in ("train", "val")
    }
    record: dict[str, Any] = {
        "schema": "autorole.n1.uci-q7-normalization-evidence.v1",
        "prepared_data_sha256": data_sha,
        "train_values_sha256": _array_sha(values[indices["train"]]),
        "train_observed_mask_sha256": _array_sha(mask[indices["train"]]),
        "validation_values_sha256": _array_sha(values[indices["val"]]),
        "validation_observed_mask_sha256": _array_sha(mask[indices["val"]]),
        "normalization_manifest": normalization,
        "saturation_diagnostics": _saturation_diagnostics(values, mask, split_manifest, normalization),
    }
    record["evidence_sha256"] = canonical_sha256(record)
    return record


def build_uci_hydraulic_anchor_bundle(
    data_root: Path = PROJECT_DATA_ROOT, external_raw_root: Path | None = None,
) -> dict[str, Any]:
    """Reconstruct the sole N1 anchor whose current bytes prove all prerequisites."""

    project_root, raw_root = _canonical_project_root(data_root), _configured_raw_root(external_raw_root)
    source = build_source_manifest(_UCI)
    _verify_roster(raw_root / source["raw_root_name"], source["raw_files"])
    _verify_roster(project_root / source["prepared_relative_root"], source["prepared_files"])
    values, mask, metadata, data_sha, metadata_sha = _load_uci_prepared(project_root / source["prepared_relative_root"])
    if values.dtype != np.float32 or values.ndim != 3 or values.shape[1:] != (6, 1) or mask.shape != values.shape:
        raise ValueError("UCI prepared tensor shape/type does not bind six native one-dimensional nodes")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("UCI prepared mask/value evidence is malformed")
    split = build_split_manifest(_UCI, _uci_spans(metadata, len(values)))
    observable_indices = np.asarray([
        index for row in split["spans"] if row["split"] in {"train", "val"}
        for index in range(row["start"], row["stop"])
    ], dtype=np.int64)
    if not np.isfinite(values[observable_indices][mask[observable_indices].astype(bool)]).all():
        raise ValueError("UCI train/validation prepared values must be finite where observed")
    graph = build_static_graph_manifest(_UCI, node_ids=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6"))
    normalization_evidence = _normalization_evidence(values, mask, split, data_sha)
    bundle: dict[str, Any] = {
        "schema": _BUNDLE_SCHEMA, "source_manifest": source, "split_manifest": split,
        "graph_manifest": graph, "normalization_manifest": normalization_evidence["normalization_manifest"],
        "normalization_evidence": normalization_evidence,
        "prepared_metadata_sha256": metadata_sha,
    }
    bundle["bundle_sha256"] = canonical_sha256(bundle)
    validate_uci_hydraulic_anchor_bundle(bundle, data_root=project_root, external_raw_root=raw_root)
    return bundle


def _validate_normalization_evidence(
    evidence: Mapping[str, Any], values: np.ndarray, mask: np.ndarray, split: Mapping[str, Any], data_sha: str,
) -> None:
    item = _exact(evidence, frozenset({
        "schema", "prepared_data_sha256", "train_values_sha256", "train_observed_mask_sha256",
        "validation_values_sha256", "validation_observed_mask_sha256", "normalization_manifest",
        "saturation_diagnostics", "evidence_sha256",
    }), "normalization evidence")
    if item["schema"] != "autorole.n1.uci-q7-normalization-evidence.v1" or item["prepared_data_sha256"] != data_sha:
        raise ValueError("normalization evidence source binding changed")
    indices = {
        name: np.asarray([index for row in split["spans"] if row["split"] == name for index in range(row["start"], row["stop"])], dtype=np.int64)
        for name in ("train", "val")
    }
    if (
        item["train_values_sha256"] != _array_sha(values[indices["train"]])
        or item["train_observed_mask_sha256"] != _array_sha(mask[indices["train"]])
        or item["validation_values_sha256"] != _array_sha(values[indices["val"]])
        or item["validation_observed_mask_sha256"] != _array_sha(mask[indices["val"]])
    ):
        raise ValueError("normalization evidence train/validation array binding changed")
    expected = _normalization_evidence(values, mask, split, data_sha)
    if dict(item) != expected:
        raise ValueError("normalization evidence does not match train-only reconstruction")


def validate_uci_hydraulic_anchor_bundle(
    bundle: Mapping[str, Any], *, data_root: Path = PROJECT_DATA_ROOT, external_raw_root: Path | None = None,
) -> dict[str, Any]:
    """Recompute every UCI join; re-signing a changed report cannot pass."""

    record = _exact(bundle, frozenset({
        "schema", "source_manifest", "split_manifest", "graph_manifest", "normalization_manifest",
        "normalization_evidence", "prepared_metadata_sha256", "bundle_sha256",
    }), "UCI anchor bundle")
    if record["schema"] != _BUNDLE_SCHEMA:
        raise ValueError("unsupported UCI anchor bundle schema")
    unsigned = {key: value for key, value in record.items() if key != "bundle_sha256"}
    if record["bundle_sha256"] != canonical_sha256(unsigned):
        raise ValueError("UCI anchor bundle SHA-256 mismatch")
    project_root, raw_root = _canonical_project_root(data_root), _configured_raw_root(external_raw_root)
    source = build_source_manifest(_UCI)
    _verify_roster(raw_root / source["raw_root_name"], source["raw_files"])
    _verify_roster(project_root / source["prepared_relative_root"], source["prepared_files"])
    values, mask, metadata, data_sha, metadata_sha = _load_uci_prepared(project_root / source["prepared_relative_root"])
    expected_split = build_split_manifest(_UCI, _uci_spans(metadata, len(values)))
    expected_graph = build_static_graph_manifest(_UCI, node_ids=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6"))
    if record["source_manifest"] != source or record["split_manifest"] != expected_split or record["graph_manifest"] != expected_graph:
        raise ValueError("UCI source, split, or graph evidence does not match local reconstruction")
    if record["prepared_metadata_sha256"] != metadata_sha:
        raise ValueError("UCI prepared metadata binding changed")
    validate_anchor_manifest_bundle({
        "source_manifest": record["source_manifest"], "split_manifest": record["split_manifest"],
        "graph_manifest": record["graph_manifest"], "normalization_manifest": record["normalization_manifest"],
    })
    _validate_normalization_evidence(record["normalization_evidence"], values, mask, expected_split, data_sha)
    if record["normalization_manifest"] != record["normalization_evidence"]["normalization_manifest"]:
        raise ValueError("UCI normalization manifest/evidence join changed")
    return json.loads(json.dumps(record))


def _bundle_summary(bundle: Mapping[str, Any]) -> dict[str, Any]:
    evidence = bundle["normalization_evidence"]
    spans = bundle["split_manifest"]["spans"]
    return {
        "dataset_id": _UCI, "status": "READY", "missing_evidence": [],
        "evidence": {
            "source_manifest_sha256": bundle["source_manifest"]["manifest_sha256"],
            "split_manifest_sha256": bundle["split_manifest"]["manifest_sha256"],
            "static_graph_manifest_sha256": bundle["graph_manifest"]["manifest_sha256"],
            "normalization_manifest_sha256": bundle["normalization_manifest"]["manifest_sha256"],
            "normalization_evidence_sha256": evidence["evidence_sha256"],
            "prepared_metadata_sha256": bundle["prepared_metadata_sha256"],
            "cycle_count": len(spans), "window_length": 60,
            "saturation_diagnostics": evidence["saturation_diagnostics"],
        },
    }


def _not_ready(dataset_id: str, gaps: list[str]) -> dict[str, Any]:
    if dataset_id not in _ANCHORS or not gaps:
        raise ValueError("NOT_READY record is malformed")
    return {"dataset_id": dataset_id, "status": "NOT_READY", "missing_evidence": gaps, "evidence": None}


N1_ANCHOR_READINESS_FACTS = (
    ("uci_hydraulic_ps1", "READY", ()),
    ("indoor_fire", "NOT_READY", (
        "groups_by_time_not_bound_to_prepared_tensor", "full_window_to_source_binding_missing",
    )),
    ("intel_lab", "NOT_READY", (
        "chronological_block_policy_not_frozen", "reset_boundaries_not_bound_to_prepared_tensor",
    )),
)


def data_free_n1_anchor_readiness_facts() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Return code-owned readiness facts without resolving or opening any dataset."""

    return N1_ANCHOR_READINESS_FACTS


def build_n1_anchor_provenance_report(
    data_root: Path = PROJECT_DATA_ROOT, external_raw_root: Path | None = None,
) -> dict[str, Any]:
    """Return a compact, stdout-safe readiness report without creating any artifact."""

    bundle = build_uci_hydraulic_anchor_bundle(data_root, external_raw_root)
    report: dict[str, Any] = {
        "schema": _SCHEMA, "mode": "read_only_no_training_no_writes",
        "anchors": [
            _bundle_summary(bundle),
            _not_ready("indoor_fire", [
                "groups_by_time_not_bound_to_prepared_tensor", "full_window_to_source_binding_missing",
            ]),
            _not_ready("intel_lab", [
                "chronological_block_policy_not_frozen", "reset_boundaries_not_bound_to_prepared_tensor",
            ]),
        ],
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def validate_n1_anchor_provenance_report(
    report: Mapping[str, Any], *, data_root: Path = PROJECT_DATA_ROOT, external_raw_root: Path | None = None,
) -> dict[str, Any]:
    """Validate format *and* compare against a fresh canonical local reconstruction."""

    record = _exact(report, frozenset({"schema", "mode", "anchors", "report_sha256"}), "N1 provenance report")
    if record["schema"] != _SCHEMA or record["mode"] != "read_only_no_training_no_writes":
        raise ValueError("N1 provenance report identity changed")
    if not isinstance(record["anchors"], list) or [item.get("dataset_id") if isinstance(item, Mapping) else None for item in record["anchors"]] != list(_ANCHORS):
        raise ValueError("N1 provenance report anchor roster changed")
    unsigned = {key: value for key, value in record.items() if key != "report_sha256"}
    if record["report_sha256"] != canonical_sha256(unsigned):
        raise ValueError("N1 provenance report SHA-256 mismatch")
    expected = build_n1_anchor_provenance_report(data_root, external_raw_root)
    if dict(record) != expected:
        raise ValueError("N1 provenance report does not match local reconstruction")
    return json.loads(json.dumps(record))


__all__ = [
    "PROJECT_DATA_ROOT", "build_n1_anchor_provenance_report", "build_uci_hydraulic_anchor_bundle",
    "canonical_sha256", "validate_n1_anchor_provenance_report", "validate_uci_hydraulic_anchor_bundle",
]
