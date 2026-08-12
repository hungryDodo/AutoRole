"""Independent recomputation of N1 observable prepared-v2 evidence."""

from __future__ import annotations

from typing import Any

import numpy as np

from autorole.data.n1_prepared_v2 import (
    AccessRecord,
    ObservablePreparedV2,
    _array_manifest,
    canonical_sha256,
    validate_preparation_plan,
)
from autorole.data.n1_prepared_v2_materialization import _diagnostics, _label, _normalization


def validate_observable_prepared_v2(bundle: ObservablePreparedV2) -> ObservablePreparedV2:
    """Recompute array, access, normalization, diagnostic, and artifact bindings."""

    if not isinstance(bundle, ObservablePreparedV2):
        raise ValueError("observable prepared-v2 bundle has wrong type")
    plan = validate_preparation_plan(bundle.plan)
    expected_plans = tuple(group for group in plan.groups if group.split != "test")
    if len(bundle.groups) != len(expected_plans):
        raise ValueError("observable group roster changed")
    group_manifests: list[dict[str, Any]] = []
    expected_access: list[AccessRecord] = []
    for prepared, group in zip(bundle.groups, expected_plans, strict=True):
        if (
            prepared.group_id != group.group_id or prepared.reset_id != group.reset_id
            or prepared.split != group.split or prepared.timestamps_us != group.timestamps_us
            or prepared.window_starts != group.window_starts
        ):
            raise ValueError("observable group metadata changed")
        shape = (len(group.timestamps_us), len(plan.node_ids), plan.channel_count)
        if prepared.values.dtype != np.float32 or prepared.mask.dtype != np.uint8:
            raise ValueError("observable arrays require exact float32/uint8 types")
        if prepared.values.shape != shape or prepared.mask.shape != shape:
            raise ValueError("observable array shape changed")
        if prepared.values.flags.writeable or prepared.mask.flags.writeable:
            raise ValueError("observable arrays must be immutable bytes-backed views")
        if not np.isin(prepared.mask, (0, 1)).all():
            raise ValueError("observable mask must be binary")
        if np.any(prepared.values[prepared.mask == 0] != 0) or not np.isfinite(prepared.values[prepared.mask == 1]).all():
            raise ValueError("missing cells must be zero and observed cells finite")
        occupied = {(row.time_index, row.node_index) for row in group.rows}
        actual = set(zip(*np.nonzero(prepared.mask[:, :, 0]), strict=True))
        if actual != occupied or any(not np.array_equal(prepared.mask[:, :, 0], prepared.mask[:, :, channel]) for channel in range(plan.channel_count)):
            raise ValueError("observable mask does not match planned cells")
        if plan.dataset_id == "indoor_fire":
            if prepared.labels is None or len(prepared.labels) != shape[0] or any(len(row) != shape[1] for row in prepared.labels):
                raise ValueError("Indoor labels do not match planned tensor")
            for time_index, label_row in enumerate(prepared.labels):
                for node_index, label in enumerate(label_row):
                    if ((time_index, node_index) in occupied) != (label is not None):
                        raise ValueError("Indoor labels must attach exactly to observed post-split rows")
                    if label is not None:
                        _label(label)
        elif prepared.labels is not None:
            raise ValueError("Intel prepared groups cannot contain labels")
        for row in group.rows:
            expected_access.append(AccessRecord(row.row_id, group.split, "values", "prepared_v2_observable_payload"))
            if plan.dataset_id == "indoor_fire":
                expected_access.append(AccessRecord(row.row_id, group.split, "label", "post_split_label_attachment"))
        record: dict[str, Any] = {
            "group_id": group.group_id, "reset_id": group.reset_id, "split": group.split,
            "timestamps_sha256": canonical_sha256(list(group.timestamps_us)),
            "values": _array_manifest(prepared.values), "mask": _array_manifest(prepared.mask),
            "labels_sha256": canonical_sha256(prepared.labels) if prepared.labels is not None else None,
            "window_starts": list(group.window_starts),
        }
        record["manifest_sha256"] = canonical_sha256(record)
        group_manifests.append(record)
    if bundle.access_log != tuple(expected_access) or any(row.split == "test" for row in bundle.access_log):
        raise ValueError("payload access log changed or contains sealed test access")
    normalization = _normalization(bundle.groups, plan.channel_count)
    diagnostics = _diagnostics(bundle.groups, normalization)
    expected_artifact: dict[str, Any] = {
        "schema": "autorole.n1.observable-prepared-v2.v1", "dataset_id": plan.dataset_id,
        "plan_sha256": plan.plan_manifest["plan_sha256"],
        "graph_manifest_sha256": plan.graph_manifest["manifest_sha256"],
        "normalization_manifest_sha256": normalization["manifest_sha256"],
        "diagnostics_manifest_sha256": diagnostics["manifest_sha256"], "groups": group_manifests,
        "emitted_payload_splits": [
            split for split in ("train", "val") if any(group.split == split for group in bundle.groups)
        ],
        "test_membership_group_ids": [group.group_id for group in plan.groups if group.split == "test"],
        "test_payload_emitted": False,
        "access_log_sha256": canonical_sha256([row.__dict__ for row in expected_access]),
    }
    expected_artifact["manifest_sha256"] = canonical_sha256(expected_artifact)
    if dict(bundle.normalization_manifest) != normalization or dict(bundle.diagnostics_manifest) != diagnostics or dict(bundle.artifact_manifest) != expected_artifact:
        raise ValueError("observable prepared-v2 evidence does not recompute")
    return bundle


__all__ = ["validate_observable_prepared_v2"]
