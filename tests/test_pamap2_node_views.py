"""Tests for PAMAP2 node views."""
import numpy as np
from swarm_sense.experiments.common.node_views import split_into_pamap2_node_views


def test_pamap2_node_view_split():
    """Synthetic data with 27 channels (9 per sensor), verify correct channel split."""
    N, W = 100, 128
    X = np.random.randn(N, W, 27).astype(np.float32)
    y = np.random.randint(0, 6, size=N).astype(np.int64)
    subject_id = np.zeros(N, dtype=np.int64)
    node_id = np.zeros(N, dtype=np.int64)
    sensor_name = np.array(["pamap2"] * N)
    timestamp = np.zeros(N, dtype=np.int64)
    window_id = np.zeros(N, dtype=np.int64)
    split = np.array(["train"] * N)

    nodes = split_into_pamap2_node_views(X, y, subject_id, node_id, sensor_name, timestamp, window_id, split)

    assert len(nodes) == 3

    # Node 0 (hand): channels :9 → 9 channels
    assert nodes[0].X.shape == (N, W, 9)
    np.testing.assert_array_equal(nodes[0].X, X[..., :9])

    # Node 1 (chest): channels 9:18 → 9 channels
    assert nodes[1].X.shape == (N, W, 9)
    np.testing.assert_array_equal(nodes[1].X, X[..., 9:18])

    # Node 2 (ankle): channels 18:27 → 9 channels
    assert nodes[2].X.shape == (N, W, 9)
    np.testing.assert_array_equal(nodes[2].X, X[..., 18:27])

    # All share same labels
    for i in range(3):
        assert np.array_equal(nodes[i].y, y)


def test_pamap2_node_view_channel_names():
    """Verify channel names for each node."""
    N, W = 50, 64
    X = np.random.randn(N, W, 27).astype(np.float32)
    y = np.random.randint(0, 6, size=N).astype(np.int64)
    subject_id = np.zeros(N, dtype=np.int64)
    node_id = np.zeros(N, dtype=np.int64)
    sensor_name = np.array(["pamap2"] * N)
    timestamp = np.zeros(N, dtype=np.int64)
    window_id = np.zeros(N, dtype=np.int64)
    split = np.array(["train"] * N)

    nodes = split_into_pamap2_node_views(X, y, subject_id, node_id, sensor_name, timestamp, window_id, split)

    # Node 0 (hand)
    assert nodes[0].channel_names == [f"hand_imu_{i}" for i in range(9)]
    # Node 1 (chest)
    assert nodes[1].channel_names == [f"chest_imu_{i}" for i in range(9)]
    # Node 2 (ankle)
    assert nodes[2].channel_names == [f"ankle_imu_{i}" for i in range(9)]


def test_pamap2_node_view_node_id():
    """Verify node_id values 0/1/2."""
    N, W = 30, 32
    X = np.random.randn(N, W, 54).astype(np.float32)
    y = np.random.randint(0, 6, size=N).astype(np.int64)
    subject_id = np.zeros(N, dtype=np.int64)
    node_id = np.zeros(N, dtype=np.int64)
    sensor_name = np.array(["pamap2"] * N)
    timestamp = np.zeros(N, dtype=np.int64)
    window_id = np.zeros(N, dtype=np.int64)
    split = np.array(["train"] * N)

    nodes = split_into_pamap2_node_views(X, y, subject_id, node_id, sensor_name, timestamp, window_id, split)

    assert nodes[0].node_id == 0
    assert nodes[1].node_id == 1
    assert nodes[2].node_id == 2