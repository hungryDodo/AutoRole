"""Tests for oracle and hard role ablation policies (Phase 2.12b).

Tests verify:
- hard_top1_reliability: only best node's logits used
- hard_top2_reliability: top-2 nodes' logits averaged
- self_residual_average: update = (1-alpha)*self + alpha*neighbor
- oracle_best_node: diagnostic only (not deployable)
"""
import numpy as np
import pytest

from swarm_sense.protocols.gossip.consensus import (
    hard_top1_reliability_consensus,
    hard_top2_reliability_consensus,
    self_residual_average_consensus,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def three_node_logits():
    """Three nodes, 4 samples, 3 classes with distinct quality."""
    n = 4
    c = 3
    # Node 0: confident class 0 (highest reliability)
    # Node 1: moderate confidence class 1 (medium reliability)
    # Node 2: low confidence class 2 (low reliability)
    logits = [
        np.array([[10.0, 0.0, 0.0],
                  [10.0, 0.0, 0.0],
                  [10.0, 0.0, 0.0],
                  [10.0, 0.0, 0.0]]),  # node 0: class 0
        np.array([[0.0, 10.0, 0.0],
                  [0.0, 10.0, 0.0],
                  [0.0, 10.0, 0.0],
                  [0.0, 10.0, 0.0]]),  # node 1: class 1
        np.array([[0.0, 0.0, 10.0],
                  [0.0, 0.0, 10.0],
                  [0.0, 0.0, 10.0],
                  [0.0, 0.0, 10.0]]),  # node 2: class 2
    ]
    return logits


@pytest.fixture
def three_node_reliabilities():
    """Reliability scores: node 0 best, node 1 middle, node 2 worst."""
    return [0.9, 0.6, 0.3]


@pytest.fixture
def self_and_neighbor_logits():
    """Self logits and neighbor logits for self_residual_average."""
    n = 4
    c = 3
    self_logits = np.array([[10.0, 0.0, 0.0],
                              [10.0, 0.0, 0.0],
                              [10.0, 0.0, 0.0],
                              [10.0, 0.0, 0.0]])  # self: class 0
    neighbor_logits = [
        np.array([[0.0, 10.0, 0.0],
                  [0.0, 10.0, 0.0],
                  [0.0, 10.0, 0.0],
                  [0.0, 10.0, 0.0]]),  # neighbor 1: class 1
        np.array([[0.0, 0.0, 10.0],
                  [0.0, 0.0, 10.0],
                  [0.0, 0.0, 10.0],
                  [0.0, 0.0, 10.0]]),  # neighbor 2: class 2
    ]
    return self_logits, neighbor_logits


# --------------------------------------------------------------------------- #
# Tests: hard_top1_reliability
# --------------------------------------------------------------------------- #

def test_hard_top1_uses_only_best_node(three_node_logits, three_node_reliabilities):
    """hard_top1 should use only the most reliable node's logits.

    Given reliabilities [0.9, 0.6, 0.3], node 0 is best.
    Result should be identical to node 0's logits.
    """
    logits = three_node_logits
    weights = three_node_reliabilities
    num_classes = 3

    result = hard_top1_reliability_consensus(logits, weights, num_classes)

    # Should match node 0's logits exactly (highest reliability)
    expected = logits[0]  # node 0 has reliability 0.9 (highest)
    assert np.allclose(result, expected), \
        "hard_top1 should return only the best node's logits"


def test_hard_top1_reliability_order_matters():
    """Best node should be selected by highest weight, not first."""
    num_classes = 3
    n = 4

    # Node order: middle quality is actually best
    logits = [
        np.array([[1.0, 0.0, 0.0]] * n),   # node 0: class 0
        np.array([[0.0, 10.0, 0.0]] * n),  # node 1: class 1 (BEST)
        np.array([[0.0, 0.0, 5.0]] * n),   # node 2: class 2
    ]
    weights = [0.3, 0.95, 0.5]  # node 1 has highest reliability

    result = hard_top1_reliability_consensus(logits, weights, num_classes)

    # Should match node 1's logits (the most reliable)
    expected = logits[1]
    assert np.allclose(result, expected), \
        "hard_top1 should pick the node with highest weight, not first"


def test_hard_top1_single_node():
    """hard_top1 with single node should return that node's logits."""
    num_classes = 3
    logits = [np.array([[1.0, 2.0, 0.0]])]
    weights = [1.0]

    result = hard_top1_reliability_consensus(logits, weights, num_classes)
    assert np.allclose(result, logits[0])


# --------------------------------------------------------------------------- #
# Tests: hard_top2_reliability
# --------------------------------------------------------------------------- #

def test_hard_top2_uses_top2_nodes(three_node_logits, three_node_reliabilities):
    """hard_top2 should average only the top-2 most reliable nodes.

    With reliabilities [0.9, 0.6, 0.3], top-2 are nodes 0 and 1.
    Result should be average of node 0 and node 1 logits.
    """
    logits = three_node_logits
    weights = three_node_reliabilities
    num_classes = 3

    result = hard_top2_reliability_consensus(logits, weights, num_classes)

    # Expected: average of node 0 (class 0) and node 1 (class 1)
    # class 0 logits: [10, 0, 0], class 1 logits: [0, 10, 0]
    # Average: [5, 5, 0] → argmax = 0 or 1 (tie, depends on numpy)
    expected = (logits[0] + logits[1]) / 2.0  # (N, num_classes)
    assert np.allclose(result, expected), \
        "hard_top2 should average top-2 nodes' logits"


def test_hard_top2_order_matters():
    """Top-2 should be selected by highest weights, not first two."""
    num_classes = 3
    n = 4

    logits = [
        np.array([[1.0, 0.0, 0.0]] * n),   # node 0: class 0 (weight 0.2)
        np.array([[0.0, 2.0, 0.0]] * n),   # node 1: class 1 (weight 0.8, BEST)
        np.array([[0.0, 0.0, 10.0]] * n),  # node 2: class 2 (weight 0.9, 2nd best)
    ]
    weights = [0.2, 0.8, 0.9]  # top-2: node 2 (0.9) and node 1 (0.8)

    result = hard_top2_reliability_consensus(logits, weights, num_classes)

    # Expected: average of node 1 and node 2 (NOT node 0)
    expected = (logits[1] + logits[2]) / 2.0
    assert np.allclose(result, expected), \
        "hard_top2 should pick top-2 by weight, not by position"


def test_hard_top2_two_nodes():
    """hard_top2 with exactly 2 nodes should just average them."""
    num_classes = 3
    n = 4
    logits = [
        np.array([[10.0, 0.0, 0.0]] * n),
        np.array([[0.0, 0.0, 10.0]] * n),
    ]
    weights = [0.8, 0.6]

    result = hard_top2_reliability_consensus(logits, weights, num_classes)
    expected = (logits[0] + logits[1]) / 2.0
    assert np.allclose(result, expected)


# --------------------------------------------------------------------------- #
# Tests: self_residual_average
# --------------------------------------------------------------------------- #

def test_self_residual_alpha_0_is_r0(self_and_neighbor_logits):
    """alpha=0 should return self unchanged (R=0 behavior, no mixing)."""
    self_logits, neighbor_logits = self_and_neighbor_logits

    result = self_residual_average_consensus(self_logits, neighbor_logits, alpha=0.0)

    # alpha=0 → update = (1-0)*self + 0*neighbor = self
    assert np.allclose(result, self_logits), \
        "alpha=0 should return self unchanged (no neighbor mixing)"


def test_self_residual_alpha_1_is_naive(self_and_neighbor_logits):
    """alpha=1.0 should return neighbor aggregate only (equivalent to naive average).

    At alpha=1.0: update = (1-1)*self + 1*neighbor = neighbor aggregate.
    This is equivalent to naive averaging where self contributes 0%.
    """
    self_logits, neighbor_logits = self_and_neighbor_logits

    result = self_residual_average_consensus(self_logits, neighbor_logits, alpha=1.0)

    # Neighbor aggregate: average of neighbor logits
    neighbor_agg = np.mean(np.stack(neighbor_logits, axis=0), axis=0)
    assert np.allclose(result, neighbor_agg), \
        "alpha=1.0 should return neighbor aggregate only"


def test_self_residual_alpha_0_5_blended(self_and_neighbor_logits):
    """alpha=0.5 should give equal weight to self and neighbor."""
    self_logits, neighbor_logits = self_and_neighbor_logits

    result = self_residual_average_consensus(self_logits, neighbor_logits, alpha=0.5)

    neighbor_agg = np.mean(np.stack(neighbor_logits, axis=0), axis=0)
    expected = 0.5 * self_logits + 0.5 * neighbor_agg

    assert np.allclose(result, expected), \
        "alpha=0.5 should blend 50% self + 50% neighbor"


def test_self_residual_alpha_0_25():
    """alpha=0.25 should weight self at 0.75 and neighbor at 0.25."""
    n = 4
    c = 3
    self_logits = np.array([[10.0, 0.0, 0.0]] * n)
    neighbor_logits = [np.array([[0.0, 10.0, 0.0]] * n)]

    result = self_residual_average_consensus(self_logits, neighbor_logits, alpha=0.25)

    neighbor_agg = neighbor_logits[0]
    expected = 0.75 * self_logits + 0.25 * neighbor_agg

    assert np.allclose(result, expected), \
        "alpha=0.25 should weight self at 75%, neighbor at 25%"


def test_self_residual_alpha_0_75():
    """alpha=0.75 should weight self at 0.25 and neighbor at 0.75."""
    n = 4
    c = 3
    self_logits = np.array([[10.0, 0.0, 0.0]] * n)
    neighbor_logits = [np.array([[0.0, 10.0, 0.0]] * n)]

    result = self_residual_average_consensus(self_logits, neighbor_logits, alpha=0.75)

    neighbor_agg = neighbor_logits[0]
    expected = 0.25 * self_logits + 0.75 * neighbor_agg

    assert np.allclose(result, expected), \
        "alpha=0.75 should weight self at 25%, neighbor at 75%"


def test_self_residual_no_neighbors():
    """With no neighbors, self_residual should return self unchanged for any alpha."""
    n = 4
    c = 3
    self_logits = np.array([[10.0, 0.0, 0.0]] * n)
    neighbor_logits = []

    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        result = self_residual_average_consensus(self_logits, neighbor_logits, alpha)
        assert np.allclose(result, self_logits), \
            f"No neighbors + alpha={alpha} should return self unchanged"


def test_self_residual_alpha_invalid():
    """Alpha outside [0,1] should raise ValueError."""
    n = 4
    c = 3
    self_logits = np.array([[10.0, 0.0, 0.0]] * n)
    neighbor_logits = [np.array([[0.0, 10.0, 0.0]] * n)]

    for alpha in [-0.1, 1.5, 2.0]:
        with pytest.raises(ValueError, match="alpha must be in"):
            self_residual_average_consensus(self_logits, neighbor_logits, alpha)


# --------------------------------------------------------------------------- #
# Tests: oracle_best_node diagnostic
# --------------------------------------------------------------------------- #

def test_oracle_best_node_not_below_single_best(three_node_logits, three_node_reliabilities):
    """oracle_best_node should never perform below the single best node.

    Using only the best node's prediction should be at least as good
    as the individual best node's performance.
    """
    # This is a consistency check: oracle_best_node picks the single best node
    # by reliability, so its F1 should equal the best node's F1 (not below).
    logits = three_node_logits
    weights = three_node_reliabilities
    num_classes = 3

    result = hard_top1_reliability_consensus(logits, weights, num_classes)

    # The best node by reliability is node 0 (weight 0.9)
    # Its standalone prediction would be argmax of its own logits
    best_node_pred = np.argmax(logits[0], axis=1)  # node 0 predicts class 0
    oracle_pred = np.argmax(result, axis=1)           # oracle also predicts class 0

    # Oracle should give same prediction as best node
    assert np.array_equal(oracle_pred, best_node_pred), \
        "oracle_best_node should match best node's prediction"


def test_oracle_diagnostic_not_deployable():
    """Document that oracle_best_node is DIAGNOSTIC ONLY.

    This test serves as documentation. In practice, oracle_best_node
    requires knowing node_reliability from validation F1, which means
    it cannot be used in a true deployable scenario (it needs the
    ground truth labels to compute reliability).
    """
    # This test always passes - it's documentation
    diagnostic_note = "oracle_best_node is DIAGNOSTIC ONLY - not deployable, requires validation F1"
    assert True, diagnostic_note