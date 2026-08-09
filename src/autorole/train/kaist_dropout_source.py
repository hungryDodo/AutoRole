"""Fail-closed source checks for the KAIST dropout evidence path."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from autorole.data.kaist_vibration import FEATURE_NAMES, NODE_IDS
from autorole.data.types import SensorGraphData, validated_split_info

if TYPE_CHECKING:
    from autorole.train.kaist_dropout_gate import KaistDropoutConfig


def validate_kaist_dropout_source(
    data: SensorGraphData, config: KaistDropoutConfig
) -> None:
    """Reject a lookalike source before the gate can inspect its values."""

    if np.asarray(data.x).ndim != 3:
        raise ValueError("KAIST dropout source tensor shape changed")
    config.validate(nodes=data.x.shape[1], channels=data.x.shape[2], steps_per_group=600)
    if data.x.shape != (27_000, 4, 8) or data.mask.shape != data.x.shape:
        raise ValueError("KAIST dropout source tensor shape changed")
    if data.node_ids != list(NODE_IDS) or data.channel_names != list(FEATURE_NAMES):
        raise ValueError("KAIST dropout source tensor identity changed")
    expected_metadata = {
        "dataset": "kaist_rotating_machine_vibration_v6",
        "group_id_schema": "complete_source_mat_member",
        "node_construction": "four_native_accelerometer_measurement_points",
        "split_strategy": "complete_file_torque_holdout_0_train_2_val_4_test",
    }
    for key, expected in expected_metadata.items():
        if data.metadata.get(key) != expected:
            raise ValueError(f"KAIST dropout source metadata changed at {key}")
    if data.split is None:
        raise ValueError("KAIST dropout source is missing its split")
    split = validated_split_info(data.split, len(data.x))
    expected_split = {
        "train": np.arange(0, 9_000, dtype=np.int64),
        "val": np.arange(9_000, 18_000, dtype=np.int64),
        "test": np.arange(18_000, 27_000, dtype=np.int64),
    }
    if any(
        not np.array_equal(getattr(split, name), indices)
        for name, indices in expected_split.items()
    ):
        raise ValueError("KAIST dropout split indices changed")
    normalization = data.normalization
    if (
        normalization is None
        or normalization.contract.get("fit_split") != "train_only"
        or normalization.contract.get("method") != "standard_zscore_legacy_metadata"
        or normalization.channel_names != list(FEATURE_NAMES)
        or np.asarray(normalization.mean).shape != (8,)
        or np.asarray(normalization.std).shape != (8,)
        or not np.all(np.isfinite(normalization.mean))
        or not np.all(np.isfinite(normalization.std))
        or np.any(np.asarray(normalization.std) <= 0)
    ):
        raise ValueError("KAIST dropout requires train-only normalization")
    allowed = np.concatenate((split.train, split.val))
    mask = np.asarray(data.mask[allowed])
    if not np.all(np.isfinite(mask)) or np.any(mask != 1.0):
        raise ValueError("KAIST dropout train/validation mask must be finite and fully observed")
    if not np.all(np.isfinite(np.asarray(data.x[allowed]))):
        raise ValueError("KAIST dropout train/validation values must be finite")


__all__ = ["validate_kaist_dropout_source"]
