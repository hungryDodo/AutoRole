"""Tests for node_views.py."""
import numpy as np
from swarm_sense.experiments.common.node_views import split_into_node_views, NodeViewData, save_node_view, load_node_view
import tempfile
from pathlib import Path


def test_split_9ch_into_3_nodes():
    X = np.random.randn(100, 128, 9).astype(np.float32)
    y = np.random.randint(0, 6, size=100).astype(np.int64)
    subject_id = np.zeros(100, dtype=np.int64)
    node_id = np.zeros(100, dtype=np.int64)
    sensor_name = np.array(["test"] * 100)
    timestamp = np.zeros(100, dtype=np.int64)
    window_id = np.zeros(100, dtype=np.int64)
    split = np.array(["train"] * 100)

    nodes = split_into_node_views(X, y, subject_id, node_id, sensor_name, timestamp, window_id, split)

    assert len(nodes) == 3
    assert nodes[0].X.shape == (100, 128, 3)
    assert nodes[0].node_id == 0
    assert nodes[1].X.shape == (100, 128, 3)
    assert nodes[2].X.shape == (100, 128, 3)
    # All share same labels
    assert all(np.array_equal(nodes[i].y, y) for i in range(3))


def test_node_view_channel_names():
    X = np.random.randn(50, 64, 9).astype(np.float32)
    y = np.random.randint(0, 6, size=50).astype(np.int64)
    subject_id = np.zeros(50, dtype=np.int64)
    node_id = np.zeros(50, dtype=np.int64)
    sensor_name = np.array(["test"] * 50)
    timestamp = np.zeros(50, dtype=np.int64)
    window_id = np.zeros(50, dtype=np.int64)
    split = np.array(["train"] * 50)

    nodes = split_into_node_views(X, y, subject_id, node_id, sensor_name, timestamp, window_id, split)

    assert nodes[0].channel_names == ["total_acc_x", "total_acc_y", "total_acc_z"]
    assert nodes[1].channel_names == ["body_acc_x", "body_acc_y", "body_acc_z"]
    assert nodes[2].channel_names == ["body_gyro_x", "body_gyro_y", "body_gyro_z"]


def test_save_load_node_view():
    X = np.random.randn(20, 64, 3).astype(np.float32)
    y = np.random.randint(0, 6, size=20).astype(np.int64)
    data = NodeViewData(X=X, y=y, node_id=1, channel_names=["a", "b", "c"])

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "node_view.npz"
        save_node_view(data, path)
        loaded = load_node_view(path)

    assert loaded.node_id == 1
    assert np.array_equal(loaded.X, X)
    assert np.array_equal(loaded.y, y)
    assert loaded.channel_names == ["a", "b", "c"]
