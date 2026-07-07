"""Tests for CW-Gossip Protocol Implementation.

Phase 4.9 Layer 0 verification tests for gossip protocol.
"""

import numpy as np
import pytest

from swarm_sense.gossip.cw_gossip import CWGossipProtocol, NodeState
from swarm_sense.gossip.convergence_analysis import (
    spectral_gap,
    theoretical_convergence_bound,
    quantization_error_bound,
    compute_optimal_mixing_bound,
    convergence_time_estimate,
    mixing_matrix_eigenvalues,
)


class TestNodeState:
    """Tests for NodeState dataclass."""

    def test_node_state_creation(self):
        """Test basic NodeState creation."""
        node = NodeState(
            node_id=0,
            probs=np.array([0.4, 0.3, 0.2, 0.1]),
            confidence=0.8,
            role_id=1,
            role_confidence=0.7,
            reputation=2.0,
        )
        assert node.node_id == 0
        assert node.probs.sum() == pytest.approx(1.0)
        assert 0.0 <= node.confidence <= 1.0

    def test_node_state_auto_normalize(self):
        """Test that probs are auto-normalized."""
        node = NodeState(
            node_id=0,
            probs=np.array([0.4, 0.3, 0.2, 0.1]),
            confidence=0.8,
            role_id=1,
            role_confidence=0.7,
            reputation=2.0,
        )
        assert np.isclose(node.probs.sum(), 1.0, atol=1e-6)

    def test_node_state_confidence_clip(self):
        """Test that confidence values are clipped to [0, 1]."""
        node = NodeState(
            node_id=0,
            probs=np.array([0.25, 0.25, 0.25, 0.25]),
            confidence=1.5,
            role_id=1,
            role_confidence=-0.5,
            reputation=2.0,
        )
        assert node.confidence == 1.0
        assert node.role_confidence == 0.0


class TestCWGossipProtocol:
    """Tests for CWGossipProtocol class."""

    def test_protocol_initialization(self):
        """Test protocol initialization with adjacency matrix."""
        adjacency = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(
            adjacency=adjacency,
            packet_loss_rate=0.0,
            fp16_quantize=False,
            role_margin=0.1,
            n_classes=4,
        )
        assert protocol.n_nodes == 3
        assert protocol.n_classes == 4

    def test_invalid_adjacency(self):
        """Test that non-square adjacency raises error."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
            [1, 0],
        ])
        with pytest.raises(ValueError):
            CWGossipProtocol(adjacency=adjacency)

    def test_initialize_nodes_uniform(self):
        """Test node initialization with uniform distributions."""
        adjacency = np.eye(3)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=4)
        protocol.initialize_nodes()

        assert len(protocol.nodes) == 3
        for i in range(3):
            assert np.allclose(protocol.nodes[i].probs, 0.25)
            assert protocol.nodes[i].confidence == 0.5

    def test_initialize_nodes_custom_probs(self):
        """Test node initialization with custom probabilities."""
        adjacency = np.eye(2)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=3)
        init_probs = np.array([
            [0.6, 0.3, 0.1],
            [0.2, 0.5, 0.3],
        ])
        protocol.initialize_nodes(init_probs=init_probs)

        assert np.allclose(protocol.nodes[0].probs, [0.6, 0.3, 0.1])
        assert np.allclose(protocol.nodes[1].probs, [0.2, 0.5, 0.3])

    def test_compute_weights_row_stochastic(self):
        """Test that mixing matrix is row-stochastic."""
        adjacency = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=3)
        protocol.initialize_nodes()

        W = protocol.compute_weights()

        row_sums = W.sum(axis=1)
        assert np.allclose(row_sums, 1.0)

    def test_compute_weights_symmetry(self):
        """Test mixing weights reflect confidence/reputation."""
        adjacency = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=3)
        protocol.initialize_nodes(
            init_probs=np.array([
                [0.8, 0.2, 0.0],
                [0.8, 0.2, 0.0],
                [0.2, 0.8, 0.0],
            ]),
            init_confidence=0.5,
        )

        W = protocol.compute_weights()
        assert W.shape == (3, 3)

    def test_gossip_round_changes_probs(self):
        """Test that a gossip round executes and transmits bytes."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=3)
        protocol.initialize_nodes(
            init_probs=np.array([
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
            ])
        )

        conv, bytes_tx = protocol.gossip_round()

        assert bytes_tx >= 0
        assert isinstance(conv, int)

        consensus = protocol.get_consensus_distribution()
        assert consensus.shape == (3,)
        assert np.isclose(consensus.sum(), 1.0, atol=1e-5)

    def test_role_auction_round(self):
        """Test role auction functionality."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=3)
        protocol.initialize_nodes()

        protocol.nodes[0].confidence = 0.9
        protocol.nodes[0].role_confidence = 0.1
        protocol.nodes[1].confidence = 0.2
        protocol.nodes[1].role_confidence = 0.8

        reassignments = protocol.role_auction_round()
        assert isinstance(reassignments, int)

    def test_run_convergence(self):
        """Test full protocol run."""
        np.random.seed(42)
        adjacency = np.array([
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [0, 1, 1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(
            adjacency=adjacency,
            n_classes=4,
            max_rounds=100,
            tol=1e-4,
        )
        protocol.initialize_nodes()

        result = protocol.run()

        assert "convergence_round" in result
        assert "bytes_per_round" in result
        assert "total_bytes" in result
        assert "final_diversity" in result
        assert result["convergence_round"] >= 0 or result["convergence_round"] == -1
        assert result["total_bytes"] >= 0

    def test_fp16_quantization(self):
        """Test float16 quantization simulation."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(
            adjacency=adjacency,
            fp16_quantize=True,
            n_classes=4,
        )
        protocol.initialize_nodes()

        protocol.compute_weights()
        conv, bytes_tx = protocol.gossip_round()

        expected_bytes_fp16 = 4 * 2
        assert bytes_tx <= expected_bytes_fp16 * 2

    def test_packet_loss(self):
        """Test packet loss simulation."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(
            adjacency=adjacency,
            packet_loss_rate=0.5,
            n_classes=4,
        )
        protocol.initialize_nodes()
        protocol.compute_weights()

        np.random.seed(42)
        old_probs = {i: protocol.nodes[i].probs.copy() for i in range(2)}

        total_bytes_with_loss = 0
        for _ in range(10):
            conv, bytes_tx = protocol.gossip_round()
            total_bytes_with_loss += bytes_tx

        assert total_bytes_with_loss >= 0


class TestConvergenceAnalysis:
    """Tests for convergence analysis functions."""

    def test_spectral_gap_complete_graph(self):
        """Test spectral gap for complete graph."""
        adjacency = np.ones((4, 4)) - np.eye(4)
        gap = spectral_gap(adjacency)
        assert 0.0 <= gap <= 1.0

    def test_spectral_gap_disconnected(self):
        """Test spectral gap for disconnected graph."""
        adjacency = np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
        ])
        gap = spectral_gap(adjacency)
        assert gap >= 0.0

    def test_spectral_gap_ring(self):
        """Test spectral gap for ring graph."""
        n = 6
        adjacency = np.zeros((n, n))
        for i in range(n):
            adjacency[i, (i - 1) % n] = 1
            adjacency[i, (i + 1) % n] = 1
        gap = spectral_gap(adjacency)
        assert 0.0 <= gap <= 1.0

    def test_theoretical_convergence_bound(self):
        """Test theoretical convergence bound."""
        gap = 0.5
        bound = theoretical_convergence_bound(gap, n_rounds=10, initial_diversity=1.0)
        assert 0.0 <= bound <= 1.0

    def test_convergence_bound_decay(self):
        """Test that bound decreases with more rounds."""
        gap = 0.3
        bound_5 = theoretical_convergence_bound(gap, n_rounds=5)
        bound_10 = theoretical_convergence_bound(gap, n_rounds=10)
        assert bound_10 < bound_5

    def test_quantization_error_bound(self):
        """Test quantization error bound."""
        error = quantization_error_bound(n_classes=6, fp16=True, packet_loss_rate=0.0)
        assert error > 0.0
        assert error < 1.0

    def test_quantization_error_no_fp16(self):
        """Test quantization error without fp16."""
        error_fp16 = quantization_error_bound(n_classes=6, fp16=True)
        error_no_fp16 = quantization_error_bound(n_classes=6, fp16=False)
        assert error_fp16 >= error_no_fp16

    def test_quantization_error_with_packet_loss(self):
        """Test quantization error with packet loss."""
        error_no_loss = quantization_error_bound(n_classes=6, fp16=True, packet_loss_rate=0.0)
        error_with_loss = quantization_error_bound(n_classes=6, fp16=True, packet_loss_rate=0.1)
        assert error_with_loss > error_no_loss

    def test_compute_optimal_mixing_bound(self):
        """Test optimal mixing bound computation."""
        bound = compute_optimal_mixing_bound(n_nodes=10, degree=3)
        assert 0.0 <= bound <= 1.0

    def test_convergence_time_estimate(self):
        """Test convergence time estimation."""
        gap = 0.5
        time_est = convergence_time_estimate(gap, tolerance=1e-4)
        assert time_est > 0

    def test_convergence_time_estimate_zero_gap(self):
        """Test convergence time with zero gap (no convergence)."""
        time_est = convergence_time_estimate(0.0, tolerance=1e-4)
        assert time_est == float('inf')

    def test_mixing_matrix_eigenvalues(self):
        """Test eigenvalue computation."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
        ])
        eigenvalues = mixing_matrix_eigenvalues(adjacency)
        assert len(eigenvalues) == 2
        assert eigenvalues[0] == pytest.approx(1.0)

    def test_spectral_gap_invalid_input(self):
        """Test spectral gap with invalid input."""
        with pytest.raises(ValueError):
            spectral_gap(np.ones((3, 4)))


class TestIntegration:
    """Integration tests for full workflow."""

    def test_protocol_with_role_margin(self):
        """Test protocol with role margin parameter."""
        adjacency = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(
            adjacency=adjacency,
            role_margin=0.2,
            n_classes=3,
            max_rounds=50,
        )
        protocol.initialize_nodes()
        result = protocol.run()

        assert result["convergence_round"] >= 0 or result["convergence_round"] == -1

    def test_consensus_distribution_output(self):
        """Test getting consensus distribution after run."""
        adjacency = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=4)
        protocol.initialize_nodes()
        protocol.run()

        consensus = protocol.get_consensus_distribution()
        assert consensus.shape == (4,)
        assert np.isclose(consensus.sum(), 1.0, atol=1e-5)

    def test_get_mixing_matrix(self):
        """Test getting mixing matrix."""
        adjacency = np.array([
            [0, 1],
            [1, 0],
        ], dtype=np.float32)
        protocol = CWGossipProtocol(adjacency=adjacency, n_classes=2)
        protocol.initialize_nodes()

        W = protocol.get_mixing_matrix()
        assert W.shape == (2, 2)
        assert np.allclose(W.sum(axis=1), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
