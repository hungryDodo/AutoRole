"""Observable payload materialization for metadata-sealed N1 prepared-v2 plans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from autorole.data.n1_prepared_v2 import (
    AccessRecord,
    ObservablePreparedV2,
    PayloadReader,
    PreparationPlan,
    PreparedGroup,
    _array_manifest,
    _frozen_contract,
    _freeze_array,
    canonical_sha256,
    validate_preparation_plan,
)


def _numeric_vector(value: object, channels: int, row_id: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != channels:
        raise ValueError(f"payload values for {row_id!r} must have exactly {channels} channels")
    output: list[float] = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValueError("payload channels must be non-boolean numeric scalars")
        number = float(item)
        if not math.isfinite(number) or abs(number) > float(np.finfo(np.float32).max):
            raise ValueError("payload channels must be finite float32 values")
        output.append(number)
    return tuple(output)


def _label(value: object) -> object:
    if value is None or isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Indoor label must be a non-boolean JSON scalar")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Indoor label must be finite")
    return value


def _normalization(groups: Sequence[PreparedGroup], channels: int) -> dict[str, Any]:
    train = [group for group in groups if group.split == "train"]
    if not train:
        raise ValueError("train-only normalization requires at least one train group")
    center: list[float] = []
    denominator: list[float] = []
    observed_count: list[int] = []
    for channel in range(channels):
        selected = np.concatenate([
            group.values[:, :, channel][group.mask[:, :, channel].astype(bool)] for group in train
        ]).astype(np.float64)
        if not selected.size:
            raise ValueError("every channel requires an observed train value")
        median = float(np.median(selected))
        scale = max(float(np.quantile(np.abs(selected - median), 0.999)) / 0.95, 1e-6)
        center.append(median)
        denominator.append(scale)
        observed_count.append(int(selected.size))
    manifest: dict[str, Any] = {
        "schema": "autorole.n1.train-only-q7-normalization.v1",
        "fit_scope": "train_groups_only_observed_values_only",
        "center": center,
        "denominator": denominator,
        "quantile": 99.9,
        "q7_target_abs": 0.95,
        "minimum_denominator": 1e-6,
        "observed_count_by_channel": observed_count,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def _diagnostics(groups: Sequence[PreparedGroup], normalization: Mapping[str, Any]) -> dict[str, Any]:
    center = np.asarray(normalization["center"], dtype=np.float64)
    denominator = np.asarray(normalization["denominator"], dtype=np.float64)
    splits: dict[str, Any] = {}
    for split in ("train", "val"):
        rows = [group for group in groups if group.split == split]
        observed = 0
        saturated = 0
        for group in rows:
            normalized = (group.values.astype(np.float64) - center) / denominator
            selected = np.abs(normalized[group.mask.astype(bool)])
            observed += int(selected.size)
            saturated += int((selected > 1.0).sum())
        splits[split] = {
            "observed_count": observed,
            "saturated_count": saturated,
            "saturation_fraction": float(saturated / observed) if observed else 0.0,
        }
    manifest: dict[str, Any] = {
        "schema": "autorole.n1.observable-diagnostics.v1",
        "selection_scope": "train_and_nonselective_validation_only",
        "splits": splits,
        "test_values_accessed": False,
        "test_labels_accessed": False,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def materialize_observable(plan: PreparationPlan, reader: PayloadReader) -> ObservablePreparedV2:
    """Materialize train/validation groups and never request test values or labels."""

    _frozen_contract.load_contract()
    validate_preparation_plan(plan)
    if not callable(getattr(reader, "read_values", None)):
        raise ValueError("payload reader must expose read_values")
    if plan.dataset_id == "indoor_fire" and not callable(getattr(reader, "read_label", None)):
        raise ValueError("Indoor payload reader must expose read_label")
    access: list[AccessRecord] = []
    prepared: list[PreparedGroup] = []
    group_manifests: list[dict[str, Any]] = []
    for group in plan.groups:
        if group.split == "test":
            continue
        values = np.zeros((len(group.timestamps_us), len(plan.node_ids), plan.channel_count), dtype=np.float32)
        mask = np.zeros(values.shape, dtype=np.uint8)
        labels: list[list[object | None]] | None = (
            [[None for _ in plan.node_ids] for _ in group.timestamps_us]
            if plan.dataset_id == "indoor_fire" else None
        )
        for row in group.rows:
            vector = _numeric_vector(
                reader.read_values(row.row_id, split=group.split, purpose="prepared_v2_observable_payload"),
                plan.channel_count,
                row.row_id,
            )
            access.append(AccessRecord(row.row_id, group.split, "values", "prepared_v2_observable_payload"))
            values[row.time_index, row.node_index] = vector
            mask[row.time_index, row.node_index] = 1
            if labels is not None:
                labels[row.time_index][row.node_index] = _label(
                    reader.read_label(row.row_id, split=group.split, purpose="post_split_label_attachment")
                )
                access.append(AccessRecord(row.row_id, group.split, "label", "post_split_label_attachment"))
        frozen_values, frozen_mask = _freeze_array(values), _freeze_array(mask)
        frozen_labels = tuple(tuple(row) for row in labels) if labels is not None else None
        result = PreparedGroup(
            group.group_id, group.reset_id, group.split, group.timestamps_us,
            frozen_values, frozen_mask, frozen_labels, group.window_starts,
        )
        prepared.append(result)
        group_manifest: dict[str, Any] = {
            "group_id": group.group_id, "reset_id": group.reset_id, "split": group.split,
            "timestamps_sha256": canonical_sha256(list(group.timestamps_us)),
            "values": _array_manifest(frozen_values), "mask": _array_manifest(frozen_mask),
            "labels_sha256": canonical_sha256(frozen_labels) if frozen_labels is not None else None,
            "window_starts": list(group.window_starts),
        }
        group_manifest["manifest_sha256"] = canonical_sha256(group_manifest)
        group_manifests.append(group_manifest)
    normalization = _normalization(prepared, plan.channel_count)
    diagnostics = _diagnostics(prepared, normalization)
    emitted_splits = [split for split in ("train", "val") if any(group.split == split for group in prepared)]
    artifact: dict[str, Any] = {
        "schema": "autorole.n1.observable-prepared-v2.v1", "dataset_id": plan.dataset_id,
        "plan_sha256": plan.plan_manifest["plan_sha256"],
        "graph_manifest_sha256": plan.graph_manifest["manifest_sha256"],
        "normalization_manifest_sha256": normalization["manifest_sha256"],
        "diagnostics_manifest_sha256": diagnostics["manifest_sha256"], "groups": group_manifests,
        "emitted_payload_splits": emitted_splits,
        "test_membership_group_ids": [group.group_id for group in plan.groups if group.split == "test"],
        "test_payload_emitted": False,
        "access_log_sha256": canonical_sha256([record.__dict__ for record in access]),
    }
    artifact["manifest_sha256"] = canonical_sha256(artifact)
    return ObservablePreparedV2(
        plan, tuple(prepared), normalization, diagnostics, artifact, tuple(access)
    )


__all__ = ["materialize_observable"]
