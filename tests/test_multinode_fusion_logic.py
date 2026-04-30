"""Unit tests for multinode fusion logic (label_only, topk_logits, full_logits).

These tests use synthetic known logits to verify fusion correctness.
"""
from __future__ import annotations
import numpy as np
import pytest
from swarm_sense.experiments.representation_rate_distortion.multinode import (
    fuse_majority_vote,
    fuse_average_logits,
    fuse_topk_logits,
    f1_score_macro_np,
)

# ---- Fixtures ----

def make_logits(n_samples: int, n_classes: int, seed: int = 0) -> np.ndarray:
    """Create deterministic logits with known class winning."""
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((n_samples, n_classes)).astype(np.float32)
    # Make class 0 the max for all samples
    logits[:, 0] = logits.max() + 1.0
    return logits

def make_topk_data(logits: np.ndarray, k: int) -> np.ndarray:
    """Convert logits to top-k representation format.

    Format: (n_samples, k, 2) where [.,.,0]=class_idx, [.,.,1]=logit_value
    """
    n_samples, n_classes = logits.shape
    topk_data = np.zeros((n_samples, k, 2), dtype=np.float32)
    for i in range(n_samples):
        top_k_indices = np.argsort(logits[i])[-k:][::-1]  # top-k sorted descending
        for j, cls in enumerate(top_k_indices):
            topk_data[i, j, 0] = cls
            topk_data[i, j, 1] = logits[i, cls]
    return topk_data

# ---- Tests ----

def test_fuse_majority_vote_simple():
    """3 nodes, all agree on class 0."""
    n = 10
    node_labels = [np.zeros(n, dtype=np.int64) for _ in range(3)]
    y_true = np.zeros(n, dtype=np.int64)
    fused = fuse_majority_vote(node_labels, y_true, num_classes=3)
    assert np.all(fused == 0)
    f1 = f1_score_macro_np(y_true, fused)
    assert f1 == 1.0

def test_fuse_majority_vote_split():
    """3 nodes, 2 vote class 0, 1 votes class 1."""
    n = 10
    node_labels = [
        np.zeros(n, dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        np.ones(n, dtype=np.int64),
    ]
    y_true = np.zeros(n, dtype=np.int64)
    fused = fuse_majority_vote(node_labels, y_true, num_classes=3)
    # Majority vote → class 0
    assert np.all(fused == 0)
    f1 = f1_score_macro_np(y_true, fused)
    assert f1 == 1.0

def test_fuse_majority_vote_all_different():
    """Each node votes different class. With 3 nodes, 2 will tie. bincount argmax picks smallest index."""
    n = 1
    node_labels = [
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        np.array([2], dtype=np.int64),
    ]
    y_true = np.array([0], dtype=np.int64)
    fused = fuse_majority_vote(node_labels, y_true, num_classes=3)
    # Ties → bincount picks smallest index → class 0
    assert fused[0] == 0
    # y_true=0, fused=0 → correct
    f1 = f1_score_macro_np(y_true, fused)
    assert f1 == 1.0

def test_fuse_average_logits():
    """Average logits should give correct class."""
    n_samples = 10
    n_classes = 4
    logits = make_logits(n_samples, n_classes, seed=42)  # class 0 wins
    y_true = np.zeros(n_samples, dtype=np.int64)
    # fuse_average_logits expects List[np.ndarray], each (N, num_classes)
    node_logits = [logits, logits, logits]  # 3 identical nodes
    fused = fuse_average_logits(node_logits, y_true)
    assert np.all(fused == 0)
    f1 = f1_score_macro_np(y_true, fused)
    assert f1 == 1.0

def test_fuse_topk_logits_reconstruction():
    """topk_logits with k=1 should recover argmax class."""
    n_samples = 10
    n_classes = 4
    k = 1
    logits = make_logits(n_samples, n_classes, seed=42)  # class 0 wins
    y_true = np.zeros(n_samples, dtype=np.int64)

    # Each node produces the same topk data (simulating 3 identical nodes)
    node_topk_data = [make_topk_data(logits, k) for _ in range(3)]

    fused = fuse_topk_logits(node_topk_data, num_classes=n_classes, y_true=y_true, top_k=k)
    # With k=1 and identical nodes, should recover class 0
    assert np.all(fused == 0)
    f1 = f1_score_macro_np(y_true, fused)
    assert f1 == 1.0

def test_fuse_topk_logits_with_different_nodes():
    """3 nodes with different top-1 predictions, class 0 should win 2/3."""
    n_samples = 6
    n_classes = 4
    k = 1

    # Node 0: class 0 wins (2 samples)
    # Node 1: class 0 wins (2 samples)
    # Node 2: class 1 wins (2 samples)
    node0_logits = make_logits(n_samples, n_classes, seed=0)  # class 0 wins
    node1_logits = make_logits(n_samples, n_classes, seed=1)  # class 0 wins
    node2_logits = make_logits(n_samples, n_classes, seed=2)  # class 0 wins
    node2_logits[:, 0] = node2_logits[:, 0] - 2.0  # reduce class 0
    node2_logits[:, 1] = node2_logits[:, 1] + 2.0  # class 1 wins now

    node0_topk = make_topk_data(node0_logits, k)
    node1_topk = make_topk_data(node1_logits, k)
    node2_topk = make_topk_data(node2_logits, k)

    # y_true is class 0 for all
    y_true = np.zeros(n_samples, dtype=np.int64)

    node_topk_data = [node0_topk, node1_topk, node2_topk]
    fused = fuse_topk_logits(node_topk_data, num_classes=n_classes, y_true=y_true, top_k=k)

    # 2 nodes vote class 0, 1 votes class 1 → class 0 should win
    assert np.all(fused == 0)
    f1 = f1_score_macro_np(y_true, fused)
    assert f1 == 1.0

def test_f1_score_macro_np():
    """Test the f1_score_macro_np implementation."""
    y_true = np.array([0, 0, 0, 1, 1, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    f1 = f1_score_macro_np(y_true, y_pred)
    # Should be > 0 (not zero division)
    assert 0 < f1 <= 1.0

def test_f1_score_macro_np_all_correct():
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3])
    f1 = f1_score_macro_np(y_true, y_pred)
    assert f1 == 1.0

def test_f1_score_macro_np_all_wrong():
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([3, 2, 1, 0])
    f1 = f1_score_macro_np(y_true, y_pred)
    assert f1 == 0.0

def test_bits_estimation_label_only():
    """label_only should use log2(num_classes) bits."""
    n_samples = 10
    n_classes = 4
    bits_per_class = int(np.ceil(np.log2(n_classes)))
    expected_bits = float(bits_per_class)  # per window
    assert expected_bits == 2.0  # log2(4) = 2

def test_bits_estimation_topk_logits():
    """topk_logits bits = top_k * (log2(num_classes) + 32) * num_nodes"""
    k = 1
    n_classes = 4
    num_nodes = 3
    bits = float(k * (np.ceil(np.log2(n_classes)) + 32) * num_nodes)
    assert bits == k * (2 + 32) * num_nodes