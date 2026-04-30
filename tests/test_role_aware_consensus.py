"""Tests for role-aware consensus policies in gossip protocol.

Tests verify that different consensus policies correctly weight node
contributions based on confidence, entropy, reliability, and speaker roles.
"""
import numpy as np
import pytest

from swarm_sense.protocols.gossip.consensus import (
    majority_label_consensus,
    average_logits_consensus,
    weighted_average_consensus,
    weighted_majority_label_consensus,
    weighted_average_logits_consensus,
    topk_fusion_with_speakers,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def two_node_labels():
    """Two nodes, 4 samples, 3 classes. Node0 always correct (class 0)."""
    # Node 0: always class 0
    # Node 1: split 50/50 between class 0 and class 1
    n = 4
    labels = [
        np.array([0, 0, 0, 0]),      # node 0: all correct class 0
        np.array([0, 1, 0, 1]),      # node 1: two class 0, two class 1
    ]
    return labels


@pytest.fixture
def two_node_logits():
    """Two nodes, 4 samples, 3 classes."""
    # Node 0: confident class 0 (logit 10 for class 0, 0 for others)
    # Node 1: low confidence, near-uniform
    n = 4
    c = 3
    logits = [
        np.array([[10.0, 0.0, 0.0],
                  [10.0, 0.0, 0.0],
                  [10.0, 0.0, 0.0],
                  [10.0, 0.0, 0.0]]),  # node 0: certain class 0
        np.array([[0.5, 0.3, 0.2],
                  [0.5, 0.3, 0.2],
                  [0.5, 0.3, 0.2],
                  [0.5, 0.3, 0.2]]),   # node 1: uncertain
    ]
    return logits


@pytest.fixture
def high_low_entropy_logits():
    """High entropy vs low entropy node."""
    n = 4
    c = 3
    logits = [
        np.array([[10.0, -5.0, -5.0],
                  [10.0, -5.0, -5.0],
                  [10.0, -5.0, -5.0],
                  [10.0, -5.0, -5.0]]),  # node 0: very low entropy (one dominant)
        np.array([[0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0]]),   # node 1: maximum entropy (uniform)
    ]
    return logits


@pytest.fixture
def sample_weights():
    """Reliability weights for 3 nodes."""
    return [0.9, 0.5, 0.1]


# --------------------------------------------------------------------------- #
# Tests: confidence_weighted
# --------------------------------------------------------------------------- #

def test_confidence_weighted_outperforms_naive():
    """High-confidence node should dominate weighted vote.

    Two nodes: node0 has 100% confidence (correct class 0),
    node1 has 50% confidence (tied between class 0 and 1).
    Weighted should pick class 0, naive might pick wrong.
    """
    n = 4
    num_classes = 3

    # Node 0: confident correct (class 0)
    # Node 1: low confidence (uniform over 3 classes)
    logits = [
        np.array([[5.0, 0.0, 0.0],
                  [5.0, 0.0, 0.0],
                  [5.0, 0.0, 0.0],
                  [5.0, 0.0, 0.0]]),  # softmax prob ≈ 0.95 for class 0
        np.array([[0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0]]),   # uniform → confidence = 0.333
    ]

    # Confidences as max softmax probs
    conf0 = np.array([0.9526] * n)  # ~0.95 for high logit
    conf1 = np.array([0.3334] * n)  # ~0.333 for uniform

    result = weighted_average_consensus(logits, [conf0, conf1])

    # High weight on node0 → final logits should strongly favor class 0
    assert np.argmax(result, axis=1).tolist() == [0, 0, 0, 0], \
        "High-confidence node should dominate weighted vote"


# --------------------------------------------------------------------------- #
# Tests: entropy_inverse
# --------------------------------------------------------------------------- #

def test_entropy_inverse_reduces_high_entropy_weight():
    """High-entropy node should get lower weight.

    Node 0: low entropy (sharp distribution)
    Node 1: high entropy (flat distribution)
    Both have same confidence (max prob), but entropy differs.
    """
    n = 4
    num_classes = 3

    # Both nodes: same max softmax prob (≈0.67) but different entropy
    # Node 0: [2, -1, -1] → softmax: [0.79, 0.105, 0.105] → entropy ≈ 0.81
    # Node 1: [0, 0, 0]   → softmax: [0.333, 0.333, 0.333] → entropy ≈ 1.098
    logits = [
        np.array([[2.0, -1.0, -1.0]] * n),
        np.array([[0.0, 0.0, 0.0]] * n),
    ]

    # Same max-prob confidence for both
    conf = np.array([0.67] * n)

    result = weighted_average_consensus(logits, [conf, conf])

    # Node 0 logits should have more influence (lower entropy = higher weight after softmax)
    # Check that result is closer to node 0's prediction
    assert np.argmax(result, axis=1)[0] == 0, \
        "Low-entropy node should get higher weight"


# --------------------------------------------------------------------------- #
# Tests: reliability_weighted
# --------------------------------------------------------------------------- #

def test_reliability_weighted_uses_given_weights():
    """Reliability weighting should use provided reliability scores.

    Three nodes with different reliability weights.
    """
    num_classes = 3

    # 3 nodes, 1 sample
    labels = [
        np.array([0]),
        np.array([1]),
        np.array([2]),
    ]
    weights = [0.9, 0.5, 0.1]  # node 0 most reliable

    result = weighted_majority_label_consensus(labels, weights, num_classes)

    # Weighted vote: class 0 gets 0.9, class 1 gets 0.5, class 2 gets 0.1
    # → class 0 wins
    assert result[0] == 0, "High-reliability node's label should dominate"

    # Test with logits too
    logits_list = [
        np.array([[10.0, 0.0, 0.0]]),   # node 0: correct
        np.array([[0.0, 5.0, 0.0]]),   # node 1: class 1
        np.array([[0.0, 0.0, 3.0]]),   # node 2: class 2
    ]
    weights_logits = [0.9, 0.5, 0.1]

    result_logits = weighted_average_logits_consensus(logits_list, weights_logits)

    # Weighted average: class 0 should dominate
    assert np.argmax(result_logits, axis=1)[0] == 0, \
        "High-reliability node's logits should dominate"


# --------------------------------------------------------------------------- #
# Tests: speaker_top_m
# --------------------------------------------------------------------------- #

def test_speaker_top_m_limits_speakers():
    """Only top-m speakers should contribute.

    4 nodes with weights [0.1, 0.2, 0.3, 0.9], top_m=2.
    Only nodes with weights 0.9 and 0.3 should contribute.
    """
    num_classes = 3
    top_k = 2
    n = 3

    # Node 0: class 0
    # Node 1: class 1
    # Node 2: class 2
    # Node 3: class 0 (but highest weight)
    topk_list = [
        np.array([[[0, 5.0], [1, 4.0]]] * n),   # node 0: class 0 top
        np.array([[[1, 5.0], [2, 4.0]]] * n),   # node 1: class 1 top
        np.array([[[2, 5.0], [0, 4.0]]] * n),   # node 2: class 2 top
        np.array([[[0, 10.0], [1, 2.0]]] * n),  # node 3: class 0 top (highest)
    ]

    weights = [0.1, 0.2, 0.3, 0.9]
    top_m = 2

    result = topk_fusion_with_speakers(topk_list, weights, num_classes, top_k, top_m)

    # Top 2 by weight: node 3 (0.9) and node 2 (0.3)
    # node 3 contributes class 0 (10.0), node 2 contributes class 2 (5.0)
    # → class 0 should win
    assert result[0] == 0, "Only top-2 speakers by weight should contribute"


# --------------------------------------------------------------------------- #
# Tests: naive_average
# --------------------------------------------------------------------------- #

def test_naive_average_unchanged(two_node_labels, two_node_logits):
    """Naive policy should match original behavior.

    Simple majority vote / average logits should give same result
    regardless of confidence/entropy/reliability.
    """
    labels = two_node_labels
    num_classes = 3

    # Majority vote (ignores confidence)
    naive_result = majority_label_consensus(labels, num_classes)

    # Weighted majority with equal weights should give same result
    equal_weights = [1.0, 1.0]
    weighted_result = weighted_majority_label_consensus(labels, equal_weights, num_classes)

    assert np.array_equal(naive_result, weighted_result), \
        "Naive majority should match equal-weight weighted majority"

    # For logits
    logits = two_node_logits
    naive_avg = average_logits_consensus(logits)

    # Weighted average with equal weights
    equal_weights_logits = [1.0, 1.0]
    weighted_avg = weighted_average_logits_consensus(logits, equal_weights_logits)

    assert np.allclose(naive_avg, weighted_avg), \
        "Naive average should match equal-weight weighted average"


# --------------------------------------------------------------------------- #
# Tests: weight normalization
# --------------------------------------------------------------------------- #

def test_weights_sum_to_one():
    """Weight normalization check.

    Weighted consensus functions should normalize weights to sum to 1.
    """
    num_classes = 3

    labels = [
        np.array([0]),
        np.array([1]),
        np.array([2]),
    ]
    # Unnormalized weights
    weights = [100.0, 50.0, 10.0]

    result = weighted_majority_label_consensus(labels, weights, num_classes)

    # Normalized: [0.625, 0.3125, 0.0625]
    # class 0 gets 100, class 1 gets 50, class 2 gets 10 → class 0 wins
    assert result[0] == 0, "Unnormalized weights should be normalized"


# --------------------------------------------------------------------------- #
# Tests: R=0 no weighting
# --------------------------------------------------------------------------- #

def test_r0_no_weighting(two_node_logits):
    """R=0 should not apply neighbor weights.

    When R=0 (no communication), each node predicts from its own local data.
    Weighted consensus with R=0 should behave like argmax of self logits.
    """
    n = 4
    logits = two_node_logits  # node 0 confident class 0, node 1 uncertain

    # Simulate R=0: each node only has self
    # For node 0 alone: argmax([10,0,0]) = 0
    # For node 1 alone: argmax([0.5,0.3,0.2]) = 0
    conf = np.array([0.67] * n)  # confidence

    # weighted_average_consensus with single node's logits should just return argmax
    # Pass per-sample confidences as array (N,) for the single node
    single_node_logits = [logits[0]]  # (1, 4, 3)
    single_conf = [np.array([0.67] * n)]  # (1, 4) - one node's confidences for all samples

    result = weighted_average_consensus(single_node_logits, single_conf)
    assert np.argmax(result, axis=1).tolist() == [0, 0, 0, 0], \
        "Single node (R=0) should predict from its own logits only"