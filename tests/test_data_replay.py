from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.graph.topology import named_topology
from autorole.sim.data_replay import (
    BINARY_BALANCED_SAMPLING_POLICY,
    SensorGraphReplayFactory,
    build_replay_segments,
)
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def _data(*, coords: np.ndarray | None = None) -> SensorGraphData:
    values = np.arange(48, dtype=np.float32).reshape(12, 2, 2) / 10.0
    mask = np.ones_like(values)
    mask[1, 0, 1] = 0.0
    labels = (values[..., 0] > 2.0).astype(np.float32)
    timestamps = np.asarray(
        [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:01Z",
            "2026-01-01T00:00:02Z",
            "2026-01-01T00:00:03Z",
            "2026-01-01T00:00:04Z",
            "2026-01-01T00:00:20Z",
            "2026-01-01T00:00:21Z",
            "2026-01-01T00:00:22Z",
            "2026-01-01T00:00:23Z",
            "2026-01-01T00:00:24Z",
            "2026-01-01T00:00:25Z",
            "2026-01-01T00:00:26Z",
        ],
        dtype=object,
    )
    return SensorGraphData(
        x=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=["left", "right"],
        channel_names=["temperature", "smoke"],
        coords=coords,
        labels={"event": labels},
        metadata={
            "dataset": "real_fixture",
            "label_provenance": "fixture:event_sensor_label",
            "expected_period_seconds": 1.0,
            "sequence_reset_indices": [0, 6],
            "run_ids": [
                "run-a",
                "run-a",
                "run-a",
                "run-b",
                "run-b",
                "run-b",
                "run-b",
                "run-b",
                "run-c",
                "run-c",
                "run-c",
                "run-c",
            ],
            "coordinate_provenance": "fixture:measured" if coords is not None else "absent",
        },
        split=SplitInfo(
            train=np.asarray([0, 1, 2, 3, 4, 5, 6, 8, 9], dtype=np.int64),
            val=np.asarray([7], dtype=np.int64),
            test=np.asarray([10, 11], dtype=np.int64),
        ),
    )


def _config(steps: int = 8) -> dict:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 2
    cfg["data"]["num_steps"] = steps
    cfg["model"]["sensor_dim"] = 2
    cfg["graph"]["max_neighbors"] = 1
    cfg["hardware"]["max_mailbox_neighbors"] = 1
    return cfg


def test_segments_reset_at_split_run_declared_and_timestamp_boundaries() -> None:
    segments = build_replay_segments(_data(), split="train")

    assert [segment.indices for segment in segments] == [
        (0, 1, 2),
        (3, 4),
        (5,),
        (6,),
        (8, 9),
    ]
    assert "run_change" in segments[1].reset_reasons
    assert "timestamp_gap" in segments[2].reset_reasons
    assert "declared_reset" in segments[3].reset_reasons
    assert "split_discontinuity" in segments[4].reset_reasons
    assert "run_change" in segments[4].reset_reasons


def test_replay_rejects_overlap_between_any_declared_splits() -> None:
    data = _data()
    data.split.val = np.asarray([5, 7], dtype=np.int64)

    with pytest.raises(ValueError, match="train/val/test indices overlap at 5"):
        SensorGraphReplayFactory(data, split="train")


def test_factory_preserves_local_values_masks_and_real_labels() -> None:
    data = _data()
    data.split.train = np.asarray([0, 1, 2], dtype=np.int64)
    factory = SensorGraphReplayFactory(
        data,
        split="train",
        episode_steps=3,
        coordinate_seed=41,
    )

    first = factory(_config(3), seed=7)
    repeated = factory(_config(3), seed=99)

    np.testing.assert_array_equal(first.source_indices, [0, 1, 2])
    np.testing.assert_array_equal(first.x, data.x[:3])
    np.testing.assert_array_equal(first.mask, data.mask[:3])
    np.testing.assert_array_equal(first.event_region, data.labels["event"][:3])
    np.testing.assert_array_equal(first.positions, repeated.positions)
    assert first.coordinate_provenance.startswith("seeded_virtual:random_uniform:seed=41")
    assert first.replay_info["label_provenance"] == "fixture:event_sensor_label"
    assert first.replay_info["sampling_policy"] == "uniform_segment_then_uniform_offset"
    assert factory.describe()["sampling_policy"] == "uniform_segment_then_uniform_offset"
    assert np.isnan(first.event_center).all()


def test_factory_keeps_measured_coordinate_provenance() -> None:
    coords = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    data = _data(coords=coords)
    data.split.test = np.asarray([10, 11], dtype=np.int64)
    batch = SensorGraphReplayFactory(data, split="test")(_config(2), seed=4)

    np.testing.assert_array_equal(batch.positions, coords)
    assert batch.coordinate_provenance == "fixture:measured"


def test_binary_balanced_factory_alternates_reset_safe_target_classes() -> None:
    data = _data()
    factory = SensorGraphReplayFactory(
        data,
        split="train",
        episode_steps=2,
        selection_seed=11,
        sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
    )

    negative = factory(_config(2), seed=20)
    positive = factory(_config(2), seed=21)

    assert np.all(negative.event_region == 0)
    assert np.all(positive.event_region == 1)
    assert negative.replay_info["sampling_policy"] == BINARY_BALANCED_SAMPLING_POLICY
    assert factory.describe()["sampling_policy"] == BINARY_BALANCED_SAMPLING_POLICY


def test_parallel_env_exposes_only_local_inputs_before_real_label_reward() -> None:
    data = _data()
    data.split.train = np.asarray([0, 1, 2], dtype=np.int64)
    factory = SensorGraphReplayFactory(data, split="train", episode_steps=3, coordinate_seed=5)
    topology = named_topology(2, "line", max_neighbors=1)
    env = AutoRoleParallelEnv(
        _config(3),
        batch_factory=factory,
        physical_topology=topology,
        communication_topology=topology,
    )

    observations, reset_infos = env.reset(seed=13)
    assert set(observations["node_0"]) == {
        "sensor",
        "sensor_mask",
        "mailbox_message",
        "mailbox_valid",
        "mailbox_age",
    }
    assert "target" not in reset_infos["node_0"]
    np.testing.assert_array_equal(observations["node_0"]["sensor"], data.x[0, 0])
    np.testing.assert_array_equal(observations["node_0"]["sensor_mask"], data.mask[0, 0])
    assert reset_infos["node_0"]["replay_kind"] == "real_sensor_graph_causal"
    assert reset_infos["node_0"]["coordinate_provenance"].startswith("seeded_virtual")

    actions = {
        agent: {
            "message": np.zeros(_config()["model"]["message_dim"], dtype=np.float32),
            "task": [0.0],
            "role_action": np.ones(5, dtype=np.float32),
        }
        for agent in env.possible_agents
    }
    _, _, _, _, step_infos = env.step(actions)
    assert step_infos["node_0"]["target"] == data.labels["event"][0, 0]
    assert step_infos["node_1"]["target"] == data.labels["event"][0, 1]


def test_replay_cli_dry_run_is_repeatable(tmp_path: Path) -> None:
    data = _data()
    data.split.train = np.asarray([0, 1, 2], dtype=np.int64)
    processed = tmp_path / "processed"
    save_sensor_graph(data, processed)
    command = [
        sys.executable,
        str(ROOT / "scripts/sim/run_data_replay.py"),
        "--processed",
        str(processed),
        "--split",
        "train",
        "--steps",
        "3",
        "--episodes",
        "2",
        "--seed",
        "17",
        "--coordinate-seed",
        "31",
        "--dry-run",
    ]

    first = subprocess.run(command, check=True, capture_output=True, text=True)
    second = subprocess.run(command, check=True, capture_output=True, text=True)

    assert first.stdout == second.stdout
    payload = json.loads(first.stdout)
    assert payload["dry_run"] is True
    assert payload["claim_scope"] == "environment_plumbing_smoke_not_marl_or_model_quality"
    assert payload["episodes"][0]["source_indices"] == [0, 1, 2]

    smoke = subprocess.run(command[:-1], check=True, capture_output=True, text=True)
    smoke_payload = json.loads(smoke.stdout)
    assert smoke_payload["dry_run"] is False
    assert smoke_payload["episodes"][0]["executed_steps"] == 3
    assert smoke_payload["episodes"][0]["reset_coordinate_provenance"].startswith(
        "seeded_virtual:random_uniform:seed=31"
    )
