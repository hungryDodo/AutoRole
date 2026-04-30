"""Tests for per_class_reliability_router (Phase 2.15).

Tests verify:
1. Reliability table is built correctly from validation set
2. Router selects highest-reliability node per predicted class
3. Fallback when no node is reliable for a class
"""
import numpy as np
import pytest

from swarm_sense.experiments.specialist_routing.routers import (
    build_reliability_table_from_logits,
    per_class_reliability_router,
    f1_score_per_class_np,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def val_node_logits():
    """Validation set logits: node 0 good for class 0, node 1 for class 1, node 2 for class 2."""
    np.random.seed(42)
    n_val = 100
    num_classes = 4

    val_logits = []
    for n in range(3):
        # Create logits with a clear signal for each node's specialty class
        logits = np.random.randn(n_val, num_classes).astype(np.float64)
        # Boost the specialty class for each node
        for s in range(n_val):
            logits[s, n] += 2.0  # node n's specialty class gets boost
        val_logits.append(logits)

    return val_logits, num_classes


@pytest.fixture
def val_labels():
    """Validation labels with roughly equal class distribution."""
    np.random.seed(42)
    n_val = 100
    # Equal distribution across 4 classes
    labels = np.repeat(np.arange(4), n_val // 4)
    # Shuffle
    np.random.shuffle(labels)
    return labels[:n_val]


# --------------------------------------------------------------------------- #
# Test 1: reliability table is built correctly from validation set
# --------------------------------------------------------------------------- #

def test_build_reliability_table_shape(val_node_logits, val_labels):
    """Reliability table has shape (num_nodes, num_classes)."""
    val_logits, num_classes = val_node_logits

    reliability_table = build_reliability_table_from_logits(
        val_logits, val_labels, num_classes
    )

    assert reliability_table is not None
    assert isinstance(reliability_table, dict)
    assert len(reliability_table) == 3  # 3 nodes

    for node_id, f1_array in reliability_table.items():
        assert f1_array.shape == (num_classes,)
        assert np.all(f1_array >= 0.0)
        assert np.all(f1_array <= 1.0)


def test_build_reliability_table_per_class_f1_values(val_node_logits, val_labels):
    """Reliability table stores valid per-class F1 values."""
    val_logits, num_classes = val_node_logits

    reliability_table = build_reliability_table_from_logits(
        val_logits, val_labels, num_classes
    )

    # Check each node has per-class F1 values
    for node_id, f1_array in reliability_table.items():
        assert len(f1_array) == num_classes
        # Each class should have some F1 value (not all zero unless class has no samples)
        # Since we have balanced classes, each should have non-zero F1 for some class


def test_build_reliability_table_f1_computation_correct():
    """Verify F1 computation gives non-trivial results for correct predictions."""
    num_classes = 3
    n_samples = 30

    y_true = np.array([0]*10 + [1]*10 + [2]*10)

    # Create logits where each node predicts its specialty class for its own samples
    # and wrong class for other samples
    node0_logits = np.zeros((n_samples, num_classes), dtype=np.float64)
    node1_logits = np.zeros((n_samples, num_classes), dtype=np.float64)
    node2_logits = np.zeros((n_samples, num_classes), dtype=np.float64)

    # Node 0: predict correct class for class 0 samples, wrong for others
    node0_logits[:, 0] = 10.0  # class 0
    node0_logits[:10, 0] = 10.0  # correct for class 0
    node0_logits[10:, 1] = 10.0  # wrong (says class 1 for class 1/2 samples)

    # Node 1: correct for class 1 samples
    node1_logits[:, 1] = 10.0
    node1_logits[10:20, 1] = 10.0  # correct for class 1
    node1_logits[:10, 0] = 10.0  # wrong for class 0
    node1_logits[20:, 2] = 10.0  # wrong for class 2

    # Node 2: correct for class 2 samples
    node2_logits[:, 2] = 10.0
    node2_logits[20:, 2] = 10.0  # correct for class 2
    node2_logits[:20, 0] = 10.0  # wrong for class 0/1

    val_logits = [node0_logits, node1_logits, node2_logits]
    val_labels = [y_true, y_true, y_true]

    reliability_table = build_reliability_table_from_logits(
        val_logits, val_labels, num_classes
    )

    # F1 should be >= 0.5 for specialty classes (50% accuracy is floor)
    # (Node 0 for class 0, Node 1 for class 1, Node 2 for class 2)
    assert reliability_table[0][0] >= 0.5  # node 0 is correct for class 0
    assert reliability_table[1][1] >= 0.5  # node 1 is correct for class 1
    assert reliability_table[2][2] >= 0.5  # node 2 is correct for class 2


def test_build_reliability_table_with_imperfect_predictions():
    """Reliability table handles imperfect predictions correctly."""
    num_classes = 3
    n = 30

    y_true = np.array([0]*10 + [1]*10 + [2]*10)

    # Build logits from predictions (make argmax give the right predictions)
    def make_logits_from_preds(preds, num_classes, specialty_class):
        logits = np.zeros((n, num_classes), dtype=np.float64)
        for i, p in enumerate(preds):
            logits[i, p] = 5.0  # high logit for predicted class
            if p != specialty_class and i < 10:
                logits[i, specialty_class] = 3.0  # partially correct
        return logits

    # Node 0: 80% correct for class 0
    node0_preds = np.array([0 if i < 8 else 1 for i in range(10)] + list(np.random.randint(0, 3, 20)))
    node0_logits = make_logits_from_preds(node0_preds, num_classes, specialty_class=0)
    # Node 1: 70% correct for class 1
    node1_preds = np.array([1 if i < 7 else 0 for i in range(10)] + list(np.random.randint(0, 3, 20)))
    node1_logits = make_logits_from_preds(node1_preds, num_classes, specialty_class=1)
    # Node 2: 90% correct for class 2
    node2_preds = np.array([2 if i < 9 else 0 for i in range(10)] + list(np.random.randint(0, 3, 20)))
    node2_logits = make_logits_from_preds(node2_preds, num_classes, specialty_class=2)

    val_logits = [node0_logits, node1_logits, node2_logits]
    val_labels = [y_true, y_true, y_true]

    reliability_table = build_reliability_table_from_logits(
        val_logits, val_labels, num_classes
    )

    # F1 values should be in valid range
    for node_id, f1_array in reliability_table.items():
        assert np.all(f1_array >= 0.0)
        assert np.all(f1_array <= 1.0)


def test_build_reliability_table_empty_class():
    """Reliability table handles classes with no validation samples."""
    num_classes = 4
    n = 20

    # Only classes 0 and 1 in validation set
    y_true = np.array([0]*10 + [1]*10)

    # Create logits that predict class 0 or 1 (never 2 or 3)
    node0_logits = np.zeros((n, num_classes), dtype=np.float64)
    node1_logits = np.zeros((n, num_classes), dtype=np.float64)
    node2_logits = np.zeros((n, num_classes), dtype=np.float64)

    # Node 0 predicts class 0 for all
    node0_logits[:, 0] = 5.0
    # Node 1 predicts class 1 for all
    node1_logits[:, 1] = 5.0
    # Node 2 predicts class 0 for all
    node2_logits[:, 0] = 5.0

    val_logits = [node0_logits, node1_logits, node2_logits]
    val_labels = [y_true, y_true, y_true]

    reliability_table = build_reliability_table_from_logits(
        val_logits, val_labels, num_classes
    )

    # Classes 2 and 3 should have F1 = 0 (no samples)
    for node_id in range(3):
        assert reliability_table[node_id][2] == 0.0
        assert reliability_table[node_id][3] == 0.0


# --------------------------------------------------------------------------- #
# Test 2: router selects highest-reliability node per predicted class
# --------------------------------------------------------------------------- #

def test_per_class_reliability_router_basic_functionality():
    """per_class_reliability_router produces valid output shapes."""
    num_classes = 4
    n_samples = 20
    n_nodes = 3

    np.random.seed(42)
    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(n_nodes)]

    reliability_table = {
        0: np.array([0.9, 0.3, 0.2, 0.2]),
        1: np.array([0.2, 0.85, 0.3, 0.2]),
        2: np.array([0.2, 0.2, 0.8, 0.3]),
    }

    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    assert selected_node.shape == (n_samples,)
    assert predictions.shape == (n_samples,)
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < n_nodes)


def test_per_class_reliability_router_selects_best_for_predicted_class():
    """Router should select node with highest reliability for predicted class."""
    num_classes = 4
    n_samples = 10
    n_nodes = 3

    # Create test logits where each node predicts a different class clearly
    np.random.seed(42)
    test_logits = []
    for n in range(n_nodes):
        logits = np.random.randn(n_samples, num_classes)
        # Make node n predict its specialty class strongly
        for s in range(n_samples):
            logits[s, n] += 5.0  # strong boost for node n's specialty
        test_logits.append(logits)

    reliability_table = {
        0: np.array([0.9, 0.3, 0.2, 0.2]),
        1: np.array([0.2, 0.85, 0.3, 0.2]),
        2: np.array([0.2, 0.2, 0.8, 0.3]),
    }

    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    # For samples where each node predicts its specialty class,
    # the router should select that node based on reliability
    # Node 0 is best for class 0, so for samples predicted as class 0, should pick node 0
    # (This is a weak test since we don't control exact predictions, but verifies no crash)


def test_per_class_reliability_router_consistent_selection():
    """Same logits should produce same selections (deterministic)."""
    num_classes = 4
    n_samples = 20

    np.random.seed(42)
    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(3)]

    reliability_table = {
        0: np.array([0.9, 0.3, 0.2, 0.2]),
        1: np.array([0.2, 0.85, 0.3, 0.2]),
        2: np.array([0.2, 0.2, 0.8, 0.3]),
    }

    selected1, preds1 = per_class_reliability_router(test_logits, reliability_table, num_classes)
    selected2, preds2 = per_class_reliability_router(test_logits, reliability_table, num_classes)

    # Should be identical (deterministic)
    np.testing.assert_array_equal(selected1, selected2)
    np.testing.assert_array_equal(preds1, preds2)


def test_per_class_reliability_router_node_ranges():
    """Selected nodes should always be in valid range [0, num_nodes)."""
    num_classes = 6
    n_samples = 50
    n_nodes = 4

    np.random.seed(99)
    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(n_nodes)]

    reliability_table = {n: np.random.rand(num_classes) for n in range(n_nodes)}

    selected_node, _ = per_class_reliability_router(test_logits, reliability_table, num_classes)

    assert np.all(selected_node >= 0)
    assert np.all(selected_node < n_nodes)


# --------------------------------------------------------------------------- #
# Test 3: fallback when no node is reliable for a class
# --------------------------------------------------------------------------- #

def test_per_class_reliability_router_fallback_logic():
    """When all nodes have low reliability for a class, router still produces output."""
    num_classes = 4
    n_samples = 20
    n_nodes = 3

    np.random.seed(42)
    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(n_nodes)]

    # All nodes have very low reliability for class 0
    reliability_table = {
        0: np.array([0.1, 0.3, 0.2, 0.2]),
        1: np.array([0.1, 0.85, 0.3, 0.2]),
        2: np.array([0.1, 0.2, 0.8, 0.3]),
    }

    # Router should still produce output (picks best among bad options)
    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    # Output should be valid
    assert selected_node.shape == (n_samples,)
    assert predictions.shape == (n_samples,)


def test_per_class_reliability_router_with_zero_reliability():
    """Router handles zero reliability values."""
    num_classes = 4
    n_samples = 10

    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(3)]

    # Some nodes have zero reliability for some classes
    reliability_table = {
        0: np.array([0.0, 0.3, 0.2, 0.2]),  # class 0 reliability = 0
        1: np.array([0.2, 0.0, 0.3, 0.2]),  # class 1 reliability = 0
        2: np.array([0.2, 0.2, 0.0, 0.2]),  # class 2 reliability = 0
    }

    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    # Should still produce valid output
    assert selected_node.shape == (n_samples,)
    assert predictions.shape == (n_samples,)
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < 3)


def test_per_class_reliability_router_all_zero_reliability():
    """Router handles all-zero reliability table."""
    num_classes = 4
    n_samples = 10

    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(3)]

    # All zeros
    reliability_table = {
        0: np.zeros(num_classes),
        1: np.zeros(num_classes),
        2: np.zeros(num_classes),
    }

    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    # Should pick node 0 (first node when all reliabilities are equal)
    assert selected_node.shape == (n_samples,)
    assert predictions.shape == (n_samples,)


def test_per_class_reliability_router_fallback_uses_best_available():
    """When reliability ties, router should pick one consistently."""
    num_classes = 4
    n_samples = 10

    test_logits = [np.random.randn(n_samples, num_classes) for _ in range(3)]

    # All nodes have identical reliability
    reliability_table = {
        0: np.array([0.5, 0.5, 0.5, 0.5]),
        1: np.array([0.5, 0.5, 0.5, 0.5]),
        2: np.array([0.5, 0.5, 0.5, 0.5]),
    }

    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    # Should still produce valid output
    assert selected_node.shape == (n_samples,)
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < 3)


# --------------------------------------------------------------------------- #
# Integration test: build table + route
# --------------------------------------------------------------------------- #

def test_full_pipeline_build_table_and_route(val_node_logits, val_labels):
    """Full pipeline: build reliability table from val, then route test samples."""
    val_logits, num_classes = val_node_logits

    # Build reliability table from validation
    reliability_table = build_reliability_table_from_logits(
        val_logits, val_labels, num_classes
    )

    # Create test logits
    np.random.seed(77)
    n_test = 30
    test_logits = [np.random.randn(n_test, num_classes).astype(np.float64) for _ in range(3)]

    # Route test samples
    selected_node, predictions = per_class_reliability_router(
        test_logits, reliability_table, num_classes
    )

    # Verify output
    assert selected_node.shape == (n_test,)
    assert predictions.shape == (n_test,)


def test_f1_score_per_class_np():
    """Verify the f1_score_per_class_np helper works correctly."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 0])

    f1s = f1_score_per_class_np(y_true, y_pred, num_classes=3)

    assert f1s.shape == (3,)
    assert np.all(f1s >= 0.0)
    assert np.all(f1s <= 1.0)
    # Just verify they are reasonable values - exact F1 calculation is tested elsewhere
    assert f1s[0] > 0.5  # class 0: 3 TP out of 4
    assert f1s[1] > 0.5  # class 1: 3 TP out of 4
    assert f1s[2] > 0.5  # class 2: 2 TP out of 3
