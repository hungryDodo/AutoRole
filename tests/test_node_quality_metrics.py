"""Tests for node quality metrics: confidence, entropy, reliability.

These metrics drive role-aware consensus by quantifying per-node
prediction quality for weighted aggregation.
"""
import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# Stubs for the metrics (reference implementations for testing)
# --------------------------------------------------------------------------- #
# The actual metrics are defined in the gossip protocol modules.
# These tests verify the reference formula behavior.


# --------------------------------------------------------------------------- #
# Tests: confidence from logits
# --------------------------------------------------------------------------- #

def test_confidence_from_logits():
    """Max softmax should give confidence.

    Given logits, confidence = max(softmax(logits)).
    """
    # Single sample, 3 classes
    logits = np.array([5.0, 1.0, 0.0])
    probs = np.exp(logits) / np.sum(np.exp(logits))
    confidence = np.max(probs)

    # With high logit gap: confidence should be very high (>0.9)
    assert 0.9 < confidence < 1.0, f"Expected confidence >0.9, got {confidence:.4f}"

    # Uniform logits → confidence = 1/3
    uniform_logits = np.array([0.0, 0.0, 0.0])
    uniform_probs = np.exp(uniform_logits) / np.sum(np.exp(uniform_logits))
    uniform_conf = np.max(uniform_probs)

    assert abs(uniform_conf - 1.0/3.0) < 1e-6, \
        f"Uniform logits confidence should be 1/3, got {uniform_conf:.4f}"


def test_confidence_batch():
    """Batch of logits → vector of confidences."""
    # 4 samples, 3 classes
    logits = np.array([
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
        [5.0, 3.0, 1.0],
    ])

    probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    confidences = np.max(probs, axis=1)

    # First three should be very high (dominant logit)
    assert confidences[0] > 0.99
    assert confidences[1] > 0.99
    assert confidences[2] > 0.99
    # Last one: logit difference smaller → confidence moderate
    assert 0.6 < confidences[3] < 0.9, \
        f"Expected moderate confidence for sample 4, got {confidences[3]:.4f}"


# --------------------------------------------------------------------------- #
# Tests: entropy computation
# --------------------------------------------------------------------------- #

def test_entropy_computation():
    """Entropy should be correctly computed.

    H = -sum(p * log(p)), with p = softmax(logits).
    """
    # Two samples
    probs = np.array([
        [0.5, 0.5, 0.0],   # entropy = -0.5*log(0.5) - 0.5*log(0.5) = ln(2) ≈ 0.693
        [1.0, 0.0, 0.0],   # entropy = 0 (deterministic)
    ])

    # Entropy formula
    eps = 1e-12
    entropies = -np.sum(probs * np.log(probs + eps), axis=1)

    assert abs(entropies[0] - 0.693) < 0.01, \
        f"Expected entropy ≈0.693 for 50/50, got {entropies[0]:.4f}"
    assert abs(entropies[1]) < 0.001, \
        f"Expected entropy ≈0 for deterministic, got {entropies[1]:.4f}"


def test_entropy_uniform_maximum():
    """Uniform distribution has maximum entropy for given support."""
    # Uniform over 3 classes
    p = np.array([1/3, 1/3, 1/3])
    H_max = -np.sum(p * np.log(p))

    # Maximum entropy for 3 classes is ln(3) ≈ 1.0986
    assert abs(H_max - 1.0986) < 0.001, \
        f"Expected max entropy ≈1.0986, got {H_max:.4f}"


def test_entropy_low_for_sharp():
    """Sharp distribution has low entropy."""
    probs = np.array([0.99, 0.01, 0.0])
    eps = 1e-12
    H = -np.sum(probs * np.log(probs + eps))
    assert H < 0.1, f"Expected low entropy for sharp distribution, got {H:.4f}"


# --------------------------------------------------------------------------- #
# Tests: reliability from F1
# --------------------------------------------------------------------------- #

def test_reliability_from_f1():
    """Node reliability from validation F1.

    Reliability score = validation macro F1 (0 to 1).
    Higher F1 → more reliable → higher weight.
    """
    # F1 values for 3 nodes
    f1_scores = np.array([0.95, 0.72, 0.45])

    # Reliability is just the F1 score itself
    reliability = f1_scores

    # Node 0 most reliable, node 2 least
    assert reliability[0] > reliability[1] > reliability[2], \
        "Reliability should follow F1 ordering"

    # In weighted consensus, node 0 should dominate
    labels = [
        np.array([0]),
        np.array([1]),
        np.array([0]),  # node 2 votes same as node 0
    ]
    from swarm_sense.protocols.gossip.consensus import weighted_majority_label_consensus
    result = weighted_majority_label_consensus(labels, reliability.tolist(), num_classes=2)

    # Weighted vote: class 0 gets 0.95+0.45=1.40, class 1 gets 0.72
    # → class 0 wins
    assert result[0] == 0, \
        "High-reliability node's vote should dominate"


def test_reliability_zero():
    """Zero F1 (all wrong) should give zero reliability.

    With zero reliability weight, that node contributes nothing to voting.
    """
    reliability = [0.0]  # zero reliability

    labels = [np.array([0])]  # node always says 0, true class is 0
    from swarm_sense.protocols.gossip.consensus import weighted_majority_label_consensus

    # With zero reliability, node contributes 0 to vote
    result = weighted_majority_label_consensus(labels, reliability, num_classes=2)

    # Only one node with weight 0 — with nan handling the vote for class 0 is 0
    # argmax of [0, 0] = 0 (first class). Result: class 0
    assert result[0] == 0, "Zero weight node should contribute nothing, result defaults to 0"


def test_reliability_normalized_in_weighted_consensus():
    """Reliability weights should be normalized in weighted consensus."""
    from swarm_sense.protocols.gossip.consensus import weighted_majority_label_consensus

    # Very unequal reliability: [0.99, 0.01]
    labels = [
        np.array([0]),
        np.array([1]),
    ]
    weights = [0.99, 0.01]
    result = weighted_majority_label_consensus(labels, weights, num_classes=2)

    # Normalized: 0.99/(0.99+0.01)=0.99 → class 0
    # class 0 should win since its weight dominates
    assert result[0] == 0, \
        "High-reliability node should dominate after normalization"