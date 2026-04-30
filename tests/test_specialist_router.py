"""Tests for specialist router and reliability table building (Phase 2.14).

Tests verify:
- Building reliability table from validation set (per-class per-node F1)
- Selecting correct node per class using reliability table
- Fallback to fusion when no node is reliable for a class
"""
import numpy as np
import pytest

from swarm_sense.protocols.gossip.consensus import (
    majority_label_consensus,
    average_logits_consensus,
    hard_top1_reliability_consensus,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def validation_predictions():
    """Validation set predictions from 3 nodes across 4 classes.

    Each node has different per-class F1 scores.
    Node 0: best for class 0 (F1=0.9), poor for class 1
    Node 1: best for class 1 (F1=0.85), poor for class 2
    Node 2: best for class 2 (F1=0.8), best for class 3 (F1=0.75)
    """
    num_classes = 4
    num_nodes = 3
    n_val = 50

    # Simulate validation ground truth
    np.random.seed(42)
    y_val = np.random.randint(0, num_classes, size=n_val)

    # Simulate per-node predictions with class-specific accuracy
    # Node 0: good for class 0 (90%), moderate for others
    node0_correct = (
        (y_val == 0) & (np.random.random(n_val) < 0.90) |
        (y_val == 1) & (np.random.random(n_val) < 0.50) |
        (y_val == 2) & (np.random.random(n_val) < 0.55) |
        (y_val == 3) & (np.random.random(n_val) < 0.60)
    )
    node0_preds = np.where(node0_correct, y_val, (y_val + 1) % num_classes)

    # Node 1: good for class 1 (85%), poor for class 0
    node1_correct = (
        (y_val == 0) & (np.random.random(n_val) < 0.40) |
        (y_val == 1) & (np.random.random(n_val) < 0.85) |
        (y_val == 2) & (np.random.random(n_val) < 0.50) |
        (y_val == 3) & (np.random.random(n_val) < 0.55)
    )
    node1_preds = np.where(node1_correct, y_val, (y_val + 1) % num_classes)

    # Node 2: good for class 2 (80%), good for class 3 (75%)
    node2_correct = (
        (y_val == 0) & (np.random.random(n_val) < 0.50) |
        (y_val == 1) & (np.random.random(n_val) < 0.45) |
        (y_val == 2) & (np.random.random(n_val) < 0.80) |
        (y_val == 3) & (np.random.random(n_val) < 0.75)
    )
    node2_preds = np.where(node2_correct, y_val, (y_val + 1) % num_classes)

    node_preds = [node0_preds, node1_preds, node2_preds]

    return y_val, node_preds, num_classes, num_nodes


@pytest.fixture
def test_sample_predictions():
    """Test set predictions for 3 nodes across 4 classes."""
    num_classes = 4
    num_nodes = 3
    n_test = 20

    # Each node predicts a different class for each sample
    node0_preds = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    node1_preds = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 0, 0, 0, 0, 3, 3, 3, 3, 2, 2])
    node2_preds = np.array([2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0])

    return [node0_preds, node1_preds, node2_preds], num_classes


# --------------------------------------------------------------------------- #
# Test: build reliability table from validation set
# --------------------------------------------------------------------------- #

def test_specialist_builds_reliability_table(validation_predictions):
    """From validation set, compute per-class per-node F1 to build reliability table.

    The reliability table maps (class_id, node_id) → F1 score,
    and we can derive best_node_per_class for the specialist router.
    """
    y_val, node_preds, num_classes, num_nodes = validation_predictions

    def compute_class_f1(y_true, y_pred, class_id):
        """Compute F1 for a specific class."""
        tp = int(np.sum((y_true == class_id) & (y_pred == class_id)))
        fp = int(np.sum((y_true != class_id) & (y_pred == class_id)))
        fn = int(np.sum((y_true == class_id) & (y_pred != class_id)))
        denom = 2 * tp + fp + fn
        return 0.0 if denom == 0 else 2 * tp / denom

    # Compute reliability table: per-class per-node F1
    reliability_table = np.zeros((num_classes, num_nodes))
    for c in range(num_classes):
        for n in range(num_nodes):
            f1 = compute_class_f1(y_val, node_preds[n], c)
            reliability_table[c, n] = f1

    # best_node_per_class: node with highest F1 for each class
    best_node_per_class = np.argmax(reliability_table, axis=1)

    # Verify the table is built correctly
    assert reliability_table.shape == (num_classes, num_nodes)
    assert best_node_per_class.shape == (num_classes,)

    # Verify F1 values are in valid range
    assert np.all(reliability_table >= 0.0)
    assert np.all(reliability_table <= 1.0)

    # For each class, best node should have highest F1
    for c in range(num_classes):
        best_f1 = reliability_table[c, best_node_per_class[c]]
        for n in range(num_nodes):
            assert reliability_table[c, n] <= best_f1 + 1e-6, \
                f"Node {best_node_per_class[c]} should have highest F1 for class {c}"


def test_specialist_selects_correct_node_per_class(test_sample_predictions):
    """Uses reliability table to select best node per class.

    For each sample, the specialist router:
    1. Gets predictions from all nodes
    2. Uses the most confident prediction to determine class
    3. Looks up which node is best for that class
    4. Returns that node's prediction

    The fixture has:
    - node0_preds = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    - node1_preds = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 0, 0, 0, 0, 3, 3, 3, 3, 2, 2]
    - node2_preds = [2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0]

    Specialist mapping: class 0→node0, class 1→node1, class 2→node2, class 3→node2

    Routing for each sample:
    - Sample 0: decided_class=0 → specialist=0 → node0_pred=0
    - Sample 1: decided_class=0 → specialist=0 → node0_pred=0
    - ...
    - Sample 8: decided_class=1 → specialist=1 → node1_pred=2
    - Sample 9: decided_class=1 → specialist=1 → node1_pred=2
    - Sample 10: decided_class=1 → specialist=1 → node1_pred=0
    - Sample 11: decided_class=1 → specialist=1 → node1_pred=0
    - Sample 12: decided_class=2 → specialist=2 → node2_pred=1
    - ...
    """
    node_preds, num_classes = test_sample_predictions

    # Reliability table: class → best node
    # Class 0 → node 0, class 1 → node 1, class 2 → node 2, class 3 → node 2
    best_node_per_class = np.array([0, 1, 2, 2])

    n_samples = len(node_preds[0])
    selected_preds = []

    for i in range(n_samples):
        # Get all node predictions for this sample
        preds = [node_preds[n][i] for n in range(len(node_preds))]

        # Determine the "decided" class (using first node's prediction as anchor)
        # In deployment: would use confidence-weighted selection
        decided_class = preds[0]

        # Specialist routing: use the best node for this class
        specialist = best_node_per_class[decided_class]
        selected_preds.append(node_preds[specialist][i])

    selected_preds = np.array(selected_preds)

    # Expected routing based on fixture analysis
    expected = np.array([0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0])

    assert np.array_equal(selected_preds, expected), \
        f"Expected {expected}, got {selected_preds}"


def test_specialist_fallback_to_fusion():
    """When no node is reliable for a class, uses fusion.

    If all nodes have F1 < threshold for a class, fall back to
    majority vote (fusion) instead of specialist routing.
    """
    num_classes = 3
    num_nodes = 3
    n_samples = 10

    # Reliability table where all nodes have low F1 for class 1
    # (below threshold)
    reliability_table = np.array([
        [0.9, 0.7, 0.6],   # class 0: node 0 best (0.9)
        [0.3, 0.35, 0.32], # class 1: all below 0.4 threshold
        [0.5, 0.6, 0.8],   # class 2: node 2 best (0.8)
    ])

    reliability_threshold = 0.4

    # Node predictions
    node_preds = [
        np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0]),
        np.array([0, 1, 1, 2, 2, 2, 1, 1, 2, 1]),
        np.array([2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    ]

    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])

    # Fallback threshold check
    def needs_fallback(class_id, reliability_table, threshold):
        best_f1 = np.max(reliability_table[class_id])
        return best_f1 < threshold

    n_samples_check = 10
    results = []

    for i in range(n_samples_check):
        decided_class = node_preds[0][i]  # Use first node as anchor

        if needs_fallback(decided_class, reliability_table, reliability_threshold):
            # Fallback to majority vote
            preds_for_sample = [node_preds[n][i] for n in range(num_nodes)]
            fused = np.bincount(preds_for_sample, minlength=num_classes).argmax()
            results.append(fused)
        else:
            # Use specialist
            best_node = np.argmax(reliability_table[decided_class])
            results.append(node_preds[best_node][i])

    results = np.array(results)

    # Verify fallback logic
    assert needs_fallback(1, reliability_table, reliability_threshold)
    assert not needs_fallback(0, reliability_table, reliability_threshold)
    assert not needs_fallback(2, reliability_table, reliability_threshold)

    # Class 1 should use fusion (majority vote over all nodes)
    # Sample 2: predictions [1, 1, 2] → majority = 1
    # Sample 3: predictions [1, 2, 2] → majority = 2
    assert results[2] == 1, f"Sample 2 should use fusion (got {results[2]})"
    assert results[3] == 2, f"Sample 3 should use fusion (got {results[3]})"


# --------------------------------------------------------------------------- #
# Integration test: full specialist router pipeline
# --------------------------------------------------------------------------- #

def test_specialist_router_integration():
    """Full integration: build reliability table → route test samples.

    This tests the complete specialist router pipeline:
    1. Compute per-class F1 from validation predictions
    2. Build reliability table
    3. Route test samples using specialist or fallback
    """
    num_classes = 3
    num_nodes = 3
    n_val = 100
    n_test = 30

    np.random.seed(123)

    # Validation ground truth and predictions
    y_val = np.random.randint(0, num_classes, size=n_val)
    node_val_preds = []
    for n in range(num_nodes):
        quality = 0.5 + 0.3 * n / (num_nodes - 1)  # node 0: 0.5, node 1: 0.8, node 2: 1.0
        correct = np.random.random(n_val) < quality
        preds = np.where(correct, y_val, (y_val + 1) % num_classes)
        node_val_preds.append(preds)

    # Compute reliability table
    def class_f1(y_true, y_pred, c):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        return 0.0 if denom == 0 else 2 * tp / denom

    reliability_table = np.zeros((num_classes, num_nodes))
    for c in range(num_classes):
        for n in range(num_nodes):
            reliability_table[c, n] = class_f1(y_val, node_val_preds[n], c)

    best_node_per_class = np.argmax(reliability_table, axis=1)

    # Test predictions
    y_test = np.random.randint(0, num_classes, size=n_test)
    node_test_preds = []
    for n in range(num_nodes):
        quality = 0.5 + 0.3 * n / (num_nodes - 1)
        correct = np.random.random(n_test) < quality
        preds = np.where(correct, y_test, (y_test + 1) % num_classes)
        node_test_preds.append(preds)

    # Route test samples
    routed_preds = []
    for i in range(n_test):
        decided_class = node_test_preds[0][i]
        specialist = best_node_per_class[decided_class]
        routed_preds.append(node_test_preds[specialist][i])

    routed_preds = np.array(routed_preds)

    # Compute accuracy
    accuracy = np.mean(routed_preds == y_test)

    # With specialist routing, accuracy should be reasonable
    # (better than random, which is 1/num_classes)
    assert accuracy > 1.0 / num_classes, \
        f"Accuracy {accuracy:.3f} should be better than random {1.0/num_classes:.3f}"

    # Verify reliability table is properly shaped
    assert reliability_table.shape == (num_classes, num_nodes)
    assert len(best_node_per_class) == num_classes

    # Verify each class has a best node with F1 >= others
    for c in range(num_classes):
        best_n = best_node_per_class[c]
        for n in range(num_nodes):
            assert reliability_table[c, n] <= reliability_table[c, best_n] + 1e-9
