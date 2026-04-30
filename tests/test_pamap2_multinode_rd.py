"""Integration test for PAMAP2 tiny fixture through the full multi-node RD pipeline."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from swarm_sense.datasets.preprocess import preprocess_dataset
from swarm_sense.experiments.common.data_loader import load_npz, train_val_test_split
from swarm_sense.experiments.common.node_views import split_into_node_views
from swarm_sense.experiments.representation_rate_distortion.multinode import run_multinode_rd


def test_pamap2_multinode_rd():
    """End-to-end test: PAMAP2 tiny fixture → NPZ → node views → MLP training → results CSV."""
    fixture_path = Path(__file__).resolve().parents[1] / "swarm_sense/datasets/fixtures/pamap2_tiny"
    assert fixture_path.exists(), f"PAMAP2 tiny fixture not found at {fixture_path}"

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)

        # Step 1: Preprocess PAMAP2 tiny fixture → NPZ
        npz_path = preprocess_dataset(
            dataset_id="pamap2",
            out_dir=out_dir,
            seed=42,
            input_path=fixture_path,
        )
        assert npz_path.exists(), f"NPZ not created at {npz_path}"

        # Step 2: Load NPZ
        data = load_npz(npz_path)
        assert data.X.ndim == 3, f"Expected 3D X, got {data.X.ndim}"

        # Step 3: Verify PAMAP2 outputs 27 channels (9 per sensor × 3 sensors: hand/chest/ankle)
        n_channels = data.X.shape[2]
        assert n_channels == 27, f"Expected 27 channels, got {n_channels}"

        # Step 4: Detect num_classes from unique labels in data (not hardcoded 6)
        # num_classes must be >= max(label) + 1 for CrossEntropyLoss
        unique_labels = np.unique(data.y)
        num_classes = int(np.max(unique_labels) + 1)
        assert num_classes >= 2, f"Expected at least 2 classes, got {num_classes}"

        # Step 5: Verify node view split produces 3 nodes with 9 channels each
        # Use the same split logic that run_multinode_rd uses internally
        train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1)

        # For PAMAP2 tiny with 2 subjects (101, 102), both go to train split
        # (subject_disjoint: subjects % 10 < 8 → train, >= 8 → test)
        # So val_data may be created from a split of train_data, and test_data may be empty.
        # Use train_data for node view verification since that's what has data.
        train_nodes = split_into_node_views(
            train_data.X, train_data.y,
            train_data.subject_id, train_data.node_id,
            train_data.sensor_name, train_data.timestamp,
            train_data.window_id, train_data.split,
            layout="pamap2_3node",
        )

        # Verify 3 nodes with 9 channels each (from the 27-channel PAMAP2 output)
        assert len(train_nodes) == 3, f"Expected 3 nodes, got {len(train_nodes)}"
        for i, node in enumerate(train_nodes):
            assert node.X.shape[2] == 9, (
                f"Node {i} expected 9 channels, got {node.X.shape[2]}"
            )

        # Step 6: Ensure test split is non-empty.
        # PAMAP2 tiny has 2 subjects (101, 102), both in train split by subject-disjoint policy.
        # run_multinode_rd needs test data for evaluation, so reassign 2 samples to test.
        if len(data.split[data.split == "test"]) == 0:
            train_mask = data.split == "train"
            n_train = int(train_mask.sum())
            if n_train >= 4:
                test_indices = np.where(train_mask)[0][-2:]
                data.split[test_indices] = "test"
                np.savez(npz_path,
                    X=data.X, y=data.y,
                    subject_id=data.subject_id,
                    node_id=data.node_id,
                    sensor_name=data.sensor_name,
                    timestamp=data.timestamp,
                    window_id=data.window_id,
                    split=data.split)

        # Step 7: Run multinode RD with MLP for 1 epoch
        rd_out_dir = Path(tmpdir) / "rd_out"
        rd_out_dir.mkdir()

        # Use actual num_classes from data (not metadata label_map which may have 12 entries
        # for full PAMAP2 even though tiny fixture only has a subset of classes)
        run_multinode_rd(
            data_path=npz_path,
            model_name="mlp",
            num_nodes=3,
            epochs=1,
            representations=["label_only", "full_logits"],
            bits=[3],
            top_k=1,
            out_dir=rd_out_dir,
            seed=42,
            num_classes=num_classes,
        )

        # Step 8: Verify multinode_results.csv
        csv_path = rd_out_dir / "multinode_results.csv"
        assert csv_path.exists(), "multinode_results.csv not written"

        content = csv_path.read_text()
        assert "representation" in content, "CSV missing 'representation' column"
        assert "fusion_f1" in content, "CSV missing 'fusion_f1' column"
        assert "num_nodes" in content, "CSV missing 'num_nodes' column"

        # Verify CSV has expected rows (one per representation)
        lines = [l for l in content.strip().split("\n") if l]
        assert len(lines) >= 2, f"Expected header + data rows, got {len(lines)} lines"
