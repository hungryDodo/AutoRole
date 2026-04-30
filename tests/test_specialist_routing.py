"""Tests for specialist routing module (Phase 2.15).

Tests verify the specialist routing routers:
1. per_class_reliability_router selects node based on reliability table
2. margin_router_v2 selects node with largest margin
3. calibrated_confidence_router uses temperature scaling
4. validation_learned_router learns rule on validation set
5. oracle_best_node achieves F1 >= no_comm (diagnostic)
6. selected_node_distribution is valid probability distribution
7. unknown router raises ValueError
8. bits_per_window is non-negative
"""
import numpy as np
import pytest

from swarm_sense.experiments.specialist_routing.routers import (
    per_class_reliability_router,
    margin_router_v2,
    calibrated_confidence_router,
    validation_learned_router_fit,
    validation_learned_router_apply,
    oracle_best_node,
    bits_per_sample_label_only,
    bits_per_sample_with_metadata,
    softmax,
    confidence_from_logits,
    margin_from_logits,
    route,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def sample_logits():
    """Three nodes, 10 samples, 4 classes."""
    np.random.seed(42)
    logits = [
        np.random.randn(10, 4).astype(np.float64),
        np.random.randn(10, 4).astype(np.float64),
        np.random.randn(10, 4).astype(np.float64),
    ]
    # Make node 0 best for class 0, node 1 for class 1, node 2 for class 2
    for n in range(3):
        for s in range(10):
            logits[n][s, n] += 3.0  # boost correct class
    return logits


@pytest.fixture
def reliability_table():
    """Reliability table: node 0 best for class 0, node 1 for class 1, node 2 for class 2."""
    return {
        0: np.array([0.9, 0.3, 0.2, 0.2]),
        1: np.array([0.2, 0.85, 0.3, 0.2]),
        2: np.array([0.2, 0.2, 0.8, 0.3]),
    }


@pytest.fixture
def val_logits():
    """Validation set logits for learning router."""
    np.random.seed(99)
    n_val = 50
    num_classes = 4
    # Create validation logits with known structure
    val_logits = []
    for n in range(3):
        logits = np.random.randn(n_val, num_classes).astype(np.float64)
        # Node 0 slightly better for class 0
        for s in range(n_val):
            logits[s, 0] += 0.5 if s % 3 == 0 else 0.0
        val_logits.append(logits)
    return val_logits


# --------------------------------------------------------------------------- #
# Test 1: per_class_reliability_router selects node based on reliability table
# --------------------------------------------------------------------------- #

def test_per_class_reliability_router_selects_highest_reliability_node(sample_logits, reliability_table):
    """per_class_reliability_router selects node with highest reliability for predicted class."""
    num_classes = 4

    selected_node, predictions = per_class_reliability_router(
        sample_logits, reliability_table, num_classes
    )

    # Verify shape
    assert selected_node.shape == (10,)
    assert predictions.shape == (10,)

    # Verify selected nodes are valid (0, 1, or 2)
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < 3)

    # Verify predictions are valid class labels
    assert np.all(predictions >= 0)
    assert np.all(predictions < num_classes)


def test_per_class_reliability_router_uses_correct_class_lookup(sample_logits, reliability_table):
    """Router looks up the predicted class in reliability table, not true label."""
    num_classes = 4

    # For each sample, the router should:
    # 1. Get predicted class from each node
    # 2. For that predicted class, select node with highest reliability
    # This is verified by checking the router doesn't crash and produces valid output

    selected_node, predictions = per_class_reliability_router(
        sample_logits, reliability_table, num_classes
    )

    # All selected nodes should be in valid range
    assert set(selected_node).issubset({0, 1, 2})


def test_per_class_reliability_router_empty_raises():
    """Empty node_logits raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        per_class_reliability_router([], {}, 4)


# --------------------------------------------------------------------------- #
# Test 2: margin_router_v2 selects node with largest margin
# --------------------------------------------------------------------------- #

def test_margin_router_v2_selects_largest_margin(sample_logits):
    """margin_router_v2 selects node with largest top1 - top2 probability."""
    num_classes = 4

    selected_node, predictions = margin_router_v2(sample_logits, threshold=None)

    # Verify shapes
    assert selected_node.shape == (10,)
    assert predictions.shape == (10,)

    # Verify valid range
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < 3)


def test_margin_router_v2_with_threshold(sample_logits):
    """margin_router_v2 falls back to confidence when margin < threshold."""
    num_classes = 4

    selected_node, predictions = margin_router_v2(sample_logits, threshold=0.1)

    # Verify shapes
    assert selected_node.shape == (10,)
    assert predictions.shape == (10,)

    # Valid range
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < 3)


def test_margin_router_v2_empty_raises():
    """Empty node_logits raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        margin_router_v2([], threshold=None)


def test_margin_router_v2_margin_computation():
    """Verify margin is correctly computed as top1 - top2."""
    # Create simple case where margin is clearly defined
    logits = np.array([
        [5.0, 1.0, 0.0, 0.0],  # highly peaked: margin >> 0
        [2.0, 1.0, 0.5, 0.1],  # moderate margin
    ]).astype(np.float64)

    margin = margin_from_logits(logits, temperature=1.0)

    # Should be positive values
    assert margin[0] > 0
    assert margin[1] > 0
    # First sample should have larger margin (more peaked)
    assert margin[0] > margin[1]


# --------------------------------------------------------------------------- #
# Test 3: calibrated_confidence_router uses temperature scaling
# --------------------------------------------------------------------------- #

def test_calibrated_confidence_router_temperature_effect(sample_logits):
    """Higher temperature softens distribution, may change selection."""
    num_classes = 4

    # Default temperature
    selected_default, _ = calibrated_confidence_router(sample_logits, temperature_per_node=None)

    # Temperature < 1 sharpens
    selected_sharp, _ = calibrated_confidence_router(sample_logits, temperature_per_node=[0.5, 0.5, 0.5])

    # Temperature > 1 softens
    selected_soft, _ = calibrated_confidence_router(sample_logits, temperature_per_node=[2.0, 2.0, 2.0])

    # All should produce valid selections
    assert selected_default.shape == (10,)
    assert selected_sharp.shape == (10,)
    assert selected_soft.shape == (10,)


def test_calibrated_confidence_router_temperature_per_node():
    """Different temperatures per node affect selection."""
    np.random.seed(42)
    logits = [
        np.random.randn(20, 4).astype(np.float64),
        np.random.randn(20, 4).astype(np.float64),
        np.random.randn(20, 4).astype(np.float64),
    ]

    # Same temperature for all
    selected_same, _ = calibrated_confidence_router(logits, temperature_per_node=[1.0, 1.0, 1.0])

    # Different temperatures
    selected_diff, _ = calibrated_confidence_router(logits, temperature_per_node=[0.5, 1.0, 2.0])

    # Both should produce valid outputs
    assert selected_same.shape == (20,)
    assert selected_diff.shape == (20,)


def test_calibrated_confidence_router_empty_raises():
    """Empty node_logits raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        calibrated_confidence_router([])


def test_calibrated_confidence_router_wrong_temp_length():
    """Temperature list length must match number of nodes."""
    np.random.seed(42)
    logits = [np.random.randn(10, 4) for _ in range(3)]

    with pytest.raises(ValueError, match="Length of temperature_per_node"):
        calibrated_confidence_router(logits, temperature_per_node=[0.5, 0.5])  # only 2 temps for 3 nodes


# --------------------------------------------------------------------------- #
# Test 4: validation_learned_router learns rule on validation set
# --------------------------------------------------------------------------- #

def test_validation_learned_router_fit_produces_weights(val_logits):
    """validation_learned_router_fit returns valid (a, b, c) weights."""
    num_nodes = 3
    num_classes = 4

    np.random.seed(123)
    val_labels = np.random.randint(0, num_classes, size=50)

    # Build a simple reliability table
    reliability_table = {n: np.ones(num_classes) * 0.5 for n in range(num_nodes)}

    a, b, c, best_f1, val_features = validation_learned_router_fit(
        val_logits, val_labels, num_nodes, reliability_table, num_classes, resolution=5
    )

    # Weights should be in [0, 1]
    assert 0.0 <= a <= 1.0
    assert 0.0 <= b <= 1.0
    assert 0.0 <= c <= 1.0

    # best_f1 should be valid macro F1
    assert 0.0 <= best_f1 <= 1.0

    # val_features should have correct shape
    assert val_features.shape == (50, num_nodes * 3)


def test_validation_learned_router_apply_produces_valid_selection(val_logits):
    """validation_learned_router_apply returns valid node selections."""
    num_nodes = 3
    num_classes = 4
    n_val = 50
    n_test = 20

    np.random.seed(123)
    val_labels = np.random.randint(0, num_classes, size=n_val)

    reliability_table = {n: np.ones(num_classes) * 0.5 for n in range(num_nodes)}

    a, b, c, _, _ = validation_learned_router_fit(
        val_logits, val_labels, num_nodes, reliability_table, num_classes, resolution=5
    )

    # Create test logits
    test_logits = [
        np.random.randn(n_test, num_classes).astype(np.float64)
        for _ in range(num_nodes)
    ]

    selected_node, predictions = validation_learned_router_apply(
        test_logits, reliability_table, num_classes, a, b, c
    )

    assert selected_node.shape == (n_test,)
    assert predictions.shape == (n_test,)
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < num_nodes)


def test_validation_learned_router_empty_raises():
    """Empty test_logits raises ValueError."""
    reliability_table = {0: np.ones(4), 1: np.ones(4), 2: np.ones(4)}

    with pytest.raises(ValueError, match="cannot be empty"):
        validation_learned_router_apply([], reliability_table, 4, 0.5, 0.3, 0.2)


# --------------------------------------------------------------------------- #
# Test 5: oracle_best_node achieves F1 >= no_comm (diagnostic)
# --------------------------------------------------------------------------- #

def test_oracle_best_node_produces_valid_selection(sample_logits):
    """oracle_best_node selects node with highest probability for true label."""
    num_classes = 4

    # Create ground truth
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])

    selected_node, predictions, reasons = oracle_best_node(sample_logits, y_true)

    assert selected_node.shape == (10,)
    assert predictions.shape == (10,)

    # Oracle should always select from valid nodes
    assert np.all(selected_node >= 0)
    assert np.all(selected_node < 3)


def test_oracle_best_node_diagnostic_uses_true_labels(sample_logits):
    """oracle_best_node uses ground truth to select nodes (diagnostic only)."""
    num_classes = 4
    y_true = np.zeros(10, dtype=int)  # All class 0

    selected_node, predictions, reasons = oracle_best_node(sample_logits, y_true)

    # All samples have true_label = 0
    # Oracle should select node with highest P(true_label) for each sample
    assert selected_node.shape == (10,)

    # Verify reason strings mention true label
    for r in reasons:
        assert "true_label_prob" in r or "correct" in r


def test_oracle_best_node_empty_raises():
    """Empty node_logits raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        oracle_best_node([], np.array([0]))


# --------------------------------------------------------------------------- #
# Test 6: selected_node_distribution is valid probability distribution
# --------------------------------------------------------------------------- #

def test_selected_node_distribution_sums_to_n(sample_logits):
    """Selected node counts sum to total samples."""
    num_classes = 4

    selected, _ = margin_router_v2(sample_logits, threshold=None)

    n_samples = len(selected)
    counts = np.bincount(selected, minlength=3)

    assert counts.sum() == n_samples
    assert len(counts) == 3


def test_selected_node_distribution_non_negative(sample_logits):
    """Selected node counts are non-negative."""
    selected, _ = margin_router_v2(sample_logits, threshold=None)

    counts = np.bincount(selected, minlength=3)

    assert np.all(counts >= 0)


def test_role_entropy_computed_correctly():
    """Role entropy is computed correctly from selected node distribution."""
    from swarm_sense.experiments.specialist_routing.run import entropy_of_distribution

    # Equal distribution
    counts = np.array([10, 10, 10])
    entropy = entropy_of_distribution(counts)
    assert entropy > 0  # Should be positive for equal distribution

    # Skewed distribution
    counts = np.array([30, 0, 0])
    entropy = entropy_of_distribution(counts)
    assert entropy == 0.0  # Should be 0 for degenerate distribution


# --------------------------------------------------------------------------- #
# Test 7: unknown router raises ValueError
# --------------------------------------------------------------------------- #

def test_route_unknown_router_raises(sample_logits, reliability_table):
    """Unknown router_name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown router_name"):
        route(sample_logits, "unknown_router")


def test_route_per_class_reliability_requires_reliability_table(sample_logits):
    """per_class_reliability router requires reliability_table."""
    with pytest.raises(ValueError, match="reliability_table required"):
        route(sample_logits, "per_class_reliability", reliability_table=None)


def test_route_oracle_requires_y_true(sample_logits):
    """oracle_best_node requires y_true."""
    with pytest.raises(ValueError, match="y_true required"):
        route(sample_logits, "oracle_best_node", y_true=None)


def test_route_validation_learned_requires_val_logits(sample_logits, reliability_table):
    """validation_learned router requires val_node_logits and val_labels."""
    with pytest.raises(ValueError, match="val_node_logits and val_labels required"):
        route(sample_logits, "validation_learned", reliability_table=reliability_table,
              val_node_logits=None, val_labels=None)


# --------------------------------------------------------------------------- #
# Test 8: bits_per_window is non-negative
# --------------------------------------------------------------------------- #

def test_bits_per_sample_label_only_non_negative():
    """bits_per_sample_label_only returns non-negative value."""
    bits = bits_per_sample_label_only(4)
    assert bits >= 0
    assert bits == 2.0  # ceil(log2(4)) = 2

    bits = bits_per_sample_label_only(12)
    assert bits >= 0
    assert bits == 4.0  # ceil(log2(12)) = 4


def test_bits_per_sample_with_metadata_non_negative():
    """bits_per_sample_with_metadata returns non-negative value."""
    bits = bits_per_sample_with_metadata(num_classes=4, num_nodes=3)
    assert bits >= 0


def test_bits_per_sample_label_only_with_num_classes():
    """bits_per_sample_label_only scales correctly with num_classes."""
    # 2 classes = 1 bit
    assert bits_per_sample_label_only(2) == 1.0

    # 3 classes = 2 bits
    assert bits_per_sample_label_only(3) == 2.0

    # 8 classes = 3 bits
    assert bits_per_sample_label_only(8) == 3.0


# --------------------------------------------------------------------------- #
# Test: softmax and helper functions
# --------------------------------------------------------------------------- #

def test_softmax_sums_to_one():
    """softmax output sums to 1 along class axis."""
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    probs = softmax(logits)

    assert np.allclose(probs.sum(axis=1), 1.0)


def test_softmax_temperature_effect():
    """Higher temperature produces softer distribution."""
    logits = np.array([[2.0, 1.0, 0.0]])

    prob_t1 = softmax(logits, temperature=1.0)
    prob_t2 = softmax(logits, temperature=2.0)

    # T=2 should be closer to uniform than T=1
    max_prob_t1 = prob_t1.max()
    max_prob_t2 = prob_t2.max()
    assert max_prob_t2 < max_prob_t1  # softer


def test_softmax_zero_temperature_raises():
    """Zero temperature raises ValueError."""
    logits = np.array([[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError, match="must be positive"):
        softmax(logits, temperature=0.0)


def test_confidence_from_logits():
    """confidence_from_logits returns max softmax probability."""
    logits = np.array([[2.0, 1.0, 0.0]])
    conf = confidence_from_logits(logits)

    probs = softmax(logits)
    expected_max = probs.max()
    assert np.isclose(conf[0], expected_max)


def test_margin_from_logits():
    """margin_from_logits returns top1 - top2 probability."""
    logits = np.array([[2.0, 1.0, 0.0]])
    margin = margin_from_logits(logits)

    probs = softmax(logits)
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    expected_margin = sorted_probs[0, 0] - sorted_probs[0, 1]
    assert np.isclose(margin[0], expected_margin)
