from __future__ import annotations

from pathlib import Path

import numpy as np

from autorole.data.types import NormalizationStats, SensorGraphData, SplitInfo, save_sensor_graph
from autorole.train.real_multidataset_smoke import (
    materialize_real_batches,
    run_matched_update_analysis,
    sample_pretraining_tasks,
)


def _data(channels: int, *, nodes: int = 2) -> SensorGraphData:
    values = np.arange(30 * nodes * channels, dtype=np.float32).reshape(30, nodes, channels)
    mask = np.ones_like(values, dtype=np.float32)
    return SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.arange(30),
        node_ids=[f"n{index}" for index in range(nodes)],
        channel_names=[f"c{index}" for index in range(channels)],
        metadata={"sequence_reset_indices": [0, 8, 20]},
        split=SplitInfo(
            train=np.arange(20, dtype=np.int64),
            val=np.arange(20, 26, dtype=np.int64),
            test=np.arange(26, 30, dtype=np.int64),
        ),
        normalization=NormalizationStats(
            mean=np.zeros(channels, dtype=np.float32),
            std=np.ones(channels, dtype=np.float32),
            channel_names=[f"c{index}" for index in range(channels)],
            contract={"method": "standard_zscore_legacy_metadata", "fit_split": "train_only"},
        ),
    )


def test_sampler_is_split_and_reset_safe_with_one_step_forecast() -> None:
    data = _data(3)
    batch = sample_pretraining_tasks(
        data,
        "opportunity",
        split_name="train",
        sequence_length=4,
        batch_size=3,
        mask_ratio=0.25,
        rng=np.random.default_rng(7),
        source="fixture",
    )
    reconstruction, forecast = batch.microbatches
    starts = reconstruction.metadata["raw_starts"]

    assert reconstruction.inputs.shape == (3, 4, 2, 3)
    assert reconstruction.valid_target_count > 0
    assert all(not (start < 8 < start + 5) for start in starts)
    for batch_index, start in enumerate(starts):
        np.testing.assert_array_equal(forecast.targets[batch_index], data.x[start + 1 : start + 5])


def test_sampler_skips_fully_unobserved_windows() -> None:
    data = _data(2)
    data.mask[:8] = 0.0
    batch = sample_pretraining_tasks(
        data,
        "intel_lab",
        split_name="train",
        sequence_length=4,
        batch_size=2,
        mask_ratio=0.25,
        rng=np.random.default_rng(3),
        source="fixture",
    )

    assert batch.microbatches[0].valid_target_count > 0


def test_real_smoke_uses_identical_matched_update_counts(tmp_path: Path) -> None:
    channels = {"opportunity": 2, "intel_lab": 3, "metropt3": 1}
    sources = {}
    for dataset_id, count in channels.items():
        path = tmp_path / dataset_id
        save_sensor_graph(_data(count), path)
        sources[dataset_id] = path

    batches = materialize_real_batches(
        sources,
        updates=2,
        validation_batches=1,
        sequence_length=4,
        batch_size=1,
        mask_ratio=0.25,
        seed=11,
    )
    report = run_matched_update_analysis(
        batches,
        hidden_dim=4,
        learning_rate=0.001,
        seed=11,
        device="cpu",
    )

    contract = report["matched_update_contract"]
    assert contract["optimizer_updates_per_model"] == 2
    assert contract["dataset_microbatches_per_dataset"] == 2
    assert contract["joint_datasets_per_update"] == 3
    assert set(report["comparison"]) == set(channels)
