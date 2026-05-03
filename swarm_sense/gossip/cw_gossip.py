"""CW-Gossip Protocol: Confidence-Weighted Gossip with Role-Aware Mixing.

Implements a distributed consensus protocol where nodes exchange probability
distributions weighted by confidence scores and role-based reputation.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class NodeState:
    """State for a single node in the gossip network.

    Attributes:
        node_id: Unique identifier for this node.
        probs: Probability distribution over classes (normalized).
        confidence: Own confidence in the probability estimate [0, 1].
        role_id: Currently assigned role identifier.
        role_confidence: Confidence in the role assignment [0, 1].
        reputation: Accumulated reputation score from past rounds.
    """
    node_id: int
    probs: np.ndarray
    confidence: float
    role_id: int
    role_confidence: float
    reputation: float

    def __post_init__(self):
        """Validate and normalize probability distribution."""
        if not np.isclose(self.probs.sum(), 1.0, atol=1e-6):
            self.probs = self.probs / (self.probs.sum() + 1e-10)
        self.confidence = np.clip(self.confidence, 0.0, 1.0)
        self.role_confidence = np.clip(self.role_confidence, 0.0, 1.0)
        self.reputation = max(0.0, self.reputation)


@dataclass
class CWGossipProtocol:
    """Confidence-Weighted Gossip Protocol with Role-Aware Mixing.

    Implements distributed consensus using gossip exchanges where message
    weights depend on sender confidence, role reputation, and role margin.

    Attributes:
        adjacency: Adjacency matrix where adjacency[i,j]=1 means i->j edge exists.
        packet_loss_rate: Probability of packet loss per transmission [0, 1).
        fp16_quantize: If True, simulate float16 quantization in exchanges.
        role_margin: Minimum confidence gap required to trigger role reassignment.
        n_classes: Number of classes in the probability distribution.
        max_rounds: Maximum gossip rounds before termination.
        tol: Convergence tolerance for L1 distance between node distributions.
    """
    adjacency: np.ndarray
    packet_loss_rate: float = 0.0
    fp16_quantize: bool = False
    role_margin: float = 0.1
    n_classes: int = 6
    max_rounds: int = 1000
    tol: float = 1e-4

    # Internal state
    nodes: dict[int, NodeState] = field(default_factory=dict)
    _round: int = 0
    _converged_round: Optional[int] = None

    def __post_init__(self):
        """Initialize protocol state."""
        self.adjacency = np.asarray(self.adjacency, dtype=np.float32)
        if self.adjacency.ndim != 2 or self.adjacency.shape[0] != self.adjacency.shape[1]:
            raise ValueError("adjacency must be a square matrix")
        self.n_nodes = self.adjacency.shape[0]
        self._mixing_matrix: Optional[np.ndarray] = None

    def initialize_nodes(
        self,
        init_probs: Optional[np.ndarray] = None,
        init_confidence: float = 0.5,
        init_role_confidence: float = 0.5,
    ) -> None:
        """Initialize all nodes with starting distributions.

        Args:
            init_probs: Optional (n_nodes, n_classes) array of initial probs.
                        If None, each node gets uniform distribution.
            init_confidence: Initial confidence for all nodes.
            init_role_confidence: Initial role confidence for all nodes.
        """
        self.nodes = {}
        for i in range(self.n_nodes):
            if init_probs is not None:
                probs = init_probs[i].copy()
            else:
                probs = np.ones(self.n_classes, dtype=np.float32) / self.n_classes

            self.nodes[i] = NodeState(
                node_id=i,
                probs=probs,
                confidence=init_confidence,
                role_id=i % self.n_classes,
                role_confidence=init_role_confidence,
                reputation=1.0,
            )
        self._round = 0
        self._converged_round = None

    def compute_weights(self) -> np.ndarray:
        """Compute the row-stochastic mixing matrix based on confidence and reputation.

        For each directed edge i->j, the weight W[i,j] depends on:
        - Sender j's confidence (higher confidence -> more weight)
        - Sender j's reputation (higher reputation -> more weight)

        The matrix is made row-stochastic (rows sum to 1).

        Returns:
            mixing_matrix: (n_nodes, n_nodes) row-stochastic weight matrix.
        """
        n = self.n_nodes
        W = np.zeros((n, n), dtype=np.float32)

        for i in range(n):
            total_weight = 0.0
            for j in range(n):
                if self.adjacency[i, j] > 0 or self.adjacency[j, i] > 0:
                    sender_node = self.nodes[j]
                    weight = sender_node.confidence * sender_node.reputation
                    W[i, j] = weight
                    total_weight += weight

            if total_weight > 0:
                W[i, :] /= total_weight
            else:
                W[i, i] = 1.0

        self._mixing_matrix = W
        return W

    def _quantize_fp16(self, probs: np.ndarray) -> np.ndarray:
        """Simulate float16 quantization of probability distributions.

        Args:
            probs: Input probability array (any shape).

        Returns:
            Quantized array (same shape as input).
        """
        if not self.fp16_quantize:
            return probs
        probs_f16 = probs.astype(np.float16)
        return probs_f16.astype(np.float32)

    def _apply_packet_loss(self, value: float) -> float:
        """Apply packet loss simulation.

        Args:
            value: Original value.

        Returns:
            Original value with probability (1 - packet_loss_rate),
            else 0.0.
        """
        if np.random.random() < self.packet_loss_rate:
            return 0.0
        return value

    def gossip_round(self) -> Tuple[int, int]:
        """Execute one round of gossip exchanges.

        Each node i selects a random neighbor j (based on adjacency) and
        exchanges probability distributions weighted by computed mixing weights.

        Returns:
            Tuple of (convergence_achieved, bytes_transmitted).
        """
        if self._mixing_matrix is None:
            self.compute_weights()

        W = self._mixing_matrix
        n = self.n_nodes
        old_probs = {i: self.nodes[i].probs.copy() for i in range(n)}

        bytes_per_message = self.n_classes * 2 if self.fp16_quantize else self.n_classes * 4
        total_bytes = 0

        for i in range(n):
            new_probs = np.zeros(self.n_classes, dtype=np.float32)
            for j in range(n):
                if W[i, j] > 0:
                    sender = self.nodes[j]
                    if self.packet_loss_rate > 0:
                        weight = self._apply_packet_loss(W[i, j])
                    else:
                        weight = W[i, j]

                    if weight > 0:
                        quantized_probs = self._quantize_fp16(sender.probs)
                        new_probs += weight * quantized_probs

            self.nodes[i].probs = new_probs / (new_probs.sum() + 1e-10)
            total_bytes += int(W[i, :].sum() > 0) * bytes_per_message

        self._round += 1

        max_l1_dist = 0.0
        for i in range(n):
            l1_dist = np.abs(old_probs[i] - self.nodes[i].probs).sum()
            max_l1_dist = max(max_l1_dist, l1_dist)

        convergence_achieved = int(max_l1_dist < self.tol)
        if convergence_achieved and self._converged_round is None:
            self._converged_round = self._round

        return convergence_achieved, total_bytes

    def role_auction_round(self) -> int:
        """Execute one round of role reassignment via auction.

        Nodes with confidence exceeding their current role_confidence by
        role_margin trigger a role auction. Higher confidence nodes can
        overtake roles from lower confidence nodes.

        Returns:
            Number of role reassignments that occurred.
        """
        n = self.n_nodes
        reassignments = 0

        for i in range(n):
            node = self.nodes[i]
            current_role = node.role_id
            current_role_conf = node.role_confidence

            for j in range(n):
                if i == j:
                    continue
                competitor = self.nodes[j]

                if competitor.confidence > current_role_conf + self.role_margin:
                    if competitor.role_id == current_role:
                        node.role_id = j
                        node.role_confidence = competitor.confidence
                        node.reputation += 0.1
                        reassignments += 1
                        break

        for i in range(n):
            self.nodes[i].reputation = min(
                self.nodes[i].reputation,
                10.0
            )

        return reassignments

    def run(self) -> dict:
        """Run the full gossip protocol to convergence or max_rounds.

        Returns:
            Dictionary containing:
                - convergence_round: Round at which consensus was reached (or -1).
                - bytes_per_round: Average bytes transmitted per round.
                - total_bytes: Total bytes transmitted across all rounds.
                - final_diversity: L1 distance measure of final consensus.
        """
        if not self.nodes:
            self.initialize_nodes()

        self.compute_weights()
        total_bytes = 0
        bytes_per_round_list = []

        for round_idx in range(self.max_rounds):
            conv, bytes_r = self.gossip_round()
            total_bytes += bytes_r
            bytes_per_round_list.append(bytes_r)

            if round_idx % 10 == 0:
                self.role_auction_round()

            if conv:
                self._converged_round = round_idx
                break

        final_probs = np.stack([self.nodes[i].probs for i in range(self.n_nodes)])
        final_diversity = np.abs(final_probs - final_probs.mean(axis=0)).sum(axis=1).mean()

        return {
            "convergence_round": self._converged_round if self._converged_round is not None else -1,
            "bytes_per_round": int(np.mean(bytes_per_round_list)) if bytes_per_round_list else 0,
            "total_bytes": total_bytes,
            "final_diversity": float(final_diversity),
            "rounds_elapsed": self._round,
        }

    def get_consensus_distribution(self) -> np.ndarray:
        """Get the consensus probability distribution.

        Returns:
            Average probability distribution across all nodes.
        """
        if not self.nodes:
            raise ValueError("Nodes not initialized. Call run() first.")
        probs = np.stack([self.nodes[i].probs for i in range(self.n_nodes)])
        return probs.mean(axis=0)

    def get_mixing_matrix(self) -> np.ndarray:
        """Get the current row-stochastic mixing matrix.

        Returns:
            The mixing matrix from compute_weights().
        """
        if self._mixing_matrix is None:
            self.compute_weights()
        return self._mixing_matrix
