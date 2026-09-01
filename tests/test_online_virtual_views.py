from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.data.virtual_views import CausalVirtualViewConfig
from autorole.graph.topology import is_connected
from autorole.sim.online_virtual_views import (
    CausalVirtualWindowGenerator,
    OnlineCausalVirtualReplayFactory,
    sensor_graph_from_online_window,
    temporal_multitask_from_online_window,
)


ROOT = Path(__file__).resolve().parents[1]


def _source() -> SensorGraphData:
    values = np.arange(28, dtype=np.float32).reshape(14, 1, 2) / 10.0
    mask = np.ones_like(values)
    mask[3, 0, 1] = 0.0
    return SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.arange(14, dtype=np.float64),
        node_ids=["physical_apu"],
        channel_names=["pressure", "temperature"],
        labels={"event": (np.arange(14) >= 8).astype(np.float32)},
        metadata={
            "dataset": "long_single_node_fixture",
            "sequence_reset_indices": [0, 7],
            "run_ids": ["run-a"] * 7 + ["run-b"] * 7,
            "label_provenance": "fixture_current_event",
        },
        split=SplitInfo(
            train=np.arange(12, dtype=np.int64),
            val=np.asarray([12], dtype=np.int64),
            test=np.asarray([13], dtype=np.int64),
        ),
    )


def _virtual(*, noise_std: float = 0.0) -> CausalVirtualViewConfig:
    return CausalVirtualViewConfig(
        num_nodes=5,
        max_lag=3,
        noise_std=noise_std,
        gain_min=1.0,
        gain_max=1.0,
        topology_kind="random_connected",
        max_neighbors=4,
        seed=31,
    )


def _config(steps: int = 5) -> dict:
    return {
        "data": {"num_nodes": 5, "num_steps": steps},
        "model": {"sensor_dim": 2},
        "graph": {"max_neighbors": 4},
    }


def test_window_generation_is_causal_reset_safe_and_not_full_length() -> None:
    data = _source()
    generator = CausalVirtualWindowGenerator(data, 0, _virtual())
    first_indices = np.arange(5, dtype=np.int64)
    values, mask = generator.generate(first_indices, segment_start=0)

    assert values.shape == (5, 5, 2)
    assert not hasattr(generator, "x")
    expected_base = np.where(data.mask[first_indices, 0] > 0, data.x[first_indices, 0], 0.0)
    np.testing.assert_array_equal(values[:, 0], expected_base)
    for node, lag in enumerate(generator.lags):
        assert not mask[:lag, node].any()
        valid = np.arange(int(lag), len(first_indices))
        expected = np.where(
            data.mask[valid - lag, 0] > 0,
            data.x[valid - lag, 0],
            0.0,
        )
        np.testing.assert_array_equal(values[valid, node], expected)

    reset_indices = np.arange(7, 11, dtype=np.int64)
    _, reset_mask = generator.generate(reset_indices, segment_start=7)
    for node, lag in enumerate(generator.lags):
        assert not reset_mask[:lag, node].any()
    assert is_connected(generator.topology)


def test_keyed_noise_is_repeatable_across_overlapping_window_order() -> None:
    generator = CausalVirtualWindowGenerator(_source(), 0, _virtual(noise_std=0.2))
    left_indices = np.arange(2, 7, dtype=np.int64)
    right_indices = np.arange(4, 7, dtype=np.int64)
    left, left_mask = generator.generate(left_indices, segment_start=0)
    right, right_mask = generator.generate(right_indices, segment_start=0)

    np.testing.assert_array_equal(left[2:], right)
    np.testing.assert_array_equal(left_mask[2:], right_mask)
    repeated = CausalVirtualWindowGenerator(_source(), 0, _virtual(noise_std=0.2))
    repeated_values, _ = repeated.generate(right_indices, segment_start=0)
    np.testing.assert_array_equal(right, repeated_values)


def test_online_graph_distance_provenance_matches_generated_values() -> None:
    config = CausalVirtualViewConfig(
        num_nodes=5,
        topology_kind="line",
        max_neighbors=2,
        lag_strategy="graph_distance",
        lag_per_hop=1,
        attenuation_per_hop=0.5,
        gain_min=1.0,
        gain_max=1.0,
        noise_std=0.0,
        seed=31,
    )
    factory = OnlineCausalVirtualReplayFactory(
        _source(), config, split="train", episode_steps=5
    )

    batch = factory(_config(), seed=23)
    local = sensor_graph_from_online_window(factory, batch)

    assert batch.replay_info["virtual_graph_hops"] == [0, 1, 2, 3, 4]
    assert batch.replay_info["virtual_lags"] == [0, 1, 2, 3, 4]
    assert "joint_synthetic" in batch.replay_info["topology_claim"]
    assert local.metadata["topology_claim"] == batch.replay_info["topology_claim"]
    assert local.metadata["propagation_root_node"] == 0


def test_online_factory_uses_compact_segments_and_bounded_multitask_window() -> None:
    data = _source()
    factory = OnlineCausalVirtualReplayFactory(
        data,
        _virtual(noise_std=0.05),
        split="train",
        episode_steps=5,
        selection_seed=19,
        source_fingerprint="fixture-sha",
    )
    first = factory(_config(), seed=23)
    repeated = factory(_config(), seed=23)

    assert [(segment.start, segment.stop) for segment in factory.segments] == [(0, 7), (7, 12)]
    assert all(not hasattr(segment, "indices") for segment in factory.segments)
    assert np.all(np.diff(first.source_indices) == 1)
    assert first.source_indices[-1] < first.replay_info["source_segment_stop"]
    np.testing.assert_array_equal(first.x, repeated.x)
    np.testing.assert_array_equal(first.event_region[:, 0], first.event_region[:, -1])
    assert first.replay_info["node_construction"].endswith("not_physical_sensors")
    assert first.replay_info["source_fingerprint"] == "fixture-sha"
    assert "metadata.run_ids" in first.replay_info["boundary_provenance"]
    assert first.replay_info["label_contract"].startswith("global_current")
    local = sensor_graph_from_online_window(factory, first)
    assert local.edge_index.shape[0] == 2
    assert local.metadata["graph_provenance"] == factory.topology_provenance
    description = factory.describe()
    assert description["materialization"] == "requested_window_only"
    assert description["full_dense_virtual_x_mask_bytes"] > (
        first.x.nbytes + first.mask.nbytes
    )

    task = temporal_multitask_from_online_window(
        factory,
        first,
        mask_ratio=0.2,
        forecast_horizon=1,
        seed=41,
    )
    assert task.input.shape == first.x.shape
    np.testing.assert_array_equal(task.source_indices, first.source_indices)
    assert not task.forecast_mask[-1].any()
    assert task.aggregation_mask.any()
    assert task.provenance["source_indices"] == "original_source_time_indices"
    assert task.provenance["generation"].startswith("online_window")


def test_online_cli_dry_run_and_multitask_smoke_are_repeatable(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    save_sensor_graph(_source(), processed)
    base = [
        sys.executable,
        str(ROOT / "scripts/sim/run_online_virtual_views.py"),
        "--processed",
        str(processed),
        "--nodes",
        "5",
        "--steps",
        "4",
        "--max-lag",
        "3",
        "--seed",
        "17",
    ]
    first = subprocess.run([*base, "--dry-run"], check=True, capture_output=True, text=True)
    repeated = subprocess.run([*base, "--dry-run"], check=True, capture_output=True, text=True)

    assert first.stdout == repeated.stdout
    dry_payload = json.loads(first.stdout)
    assert dry_payload["dry_run"] is True
    assert "multitask" not in dry_payload
    assert dry_payload["factory"]["full_dense_virtual_x_mask_bytes"] > (
        dry_payload["window"]["online_batch_tensor_bytes"]
    )

    smoke = subprocess.run(base, check=True, capture_output=True, text=True)
    smoke_payload = json.loads(smoke.stdout)
    assert smoke_payload["dry_run"] is False
    assert smoke_payload["multitask"]["source_indices"] == smoke_payload["window"][
        "source_indices"
    ]
    assert smoke_payload["multitask"]["array_bytes"] > 0

    train_out = tmp_path / "online-train"
    trained = subprocess.run(
        [*base, "--train-out", str(train_out), "--device", "cpu"],
        check=True,
        capture_output=True,
        text=True,
    )
    trained_payload = json.loads(trained.stdout)
    assert trained_payload["training"]["dry_run"] is False
    assert (train_out / "multitask_pretrain.pt").is_file()
