"""R-round gossip/consensus simulator.

Simulates multi-round message exchange under topology constraints.
Each round: every edge exchanges one message between its two endpoints.

Key concepts:
- R=0: local-only (no communication), same as single-node
- R=1: one round of gossip — each node exchanges with immediate neighbors
- R→large: approaches global fusion (especially with full topology)

The simulation tracks per-node state (accumulated labels/logits from self and
neighbors reached over rounds) and computes final consensus predictions.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np

from .topology import Topology, get_topology
from .message import GossipMessage, LabelOnlyMessage, TopKLogitsMessage, FullLogitsMessage, message_bits
from .consensus import (
    majority_label_consensus,
    average_logits_consensus,
    topk_fusion_consensus,
    weighted_majority_label_consensus,
    weighted_average_logits_consensus,
    topk_fusion_with_speakers,
    hard_top1_reliability_consensus,
    hard_top2_reliability_consensus,
    self_residual_average_consensus,
    logit_average_consensus,
    confidence_weighted_logits_consensus,
    reliability_weighted_logits_consensus,
    margin_weighted_logits_consensus,
)


ConsensusPolicy = str  # "naive_average" | "confidence_weighted" | "entropy_inverse_weighted" | "reliability_weighted" | "speaker_top_m" | "hard_top1_reliability" | "hard_top2_reliability" | "self_residual_average" | "logit_average" | "confidence_weighted_logits" | "reliability_weighted_logits" | "margin_weighted_logits"


@dataclass
class NodeState:
    """Per-node state during gossip simulation.

    Tracks both the current local representation (from self) and
    accumulated representations from self + neighbors reached over rounds.
    """
    node_id: int
    # Local representation at this node (original from local model inference)
    local_label: Optional[np.ndarray] = field(default=None)       # (N,) for label_only
    local_logits: Optional[np.ndarray] = field(default=None)    # (N, num_classes) for full_logits
    local_topk: Optional[np.ndarray] = field(default=None)      # (N, k, 2) for topk_logits

    # Accumulated consensus state from self + neighbors
    accumulated_labels: List[np.ndarray] = field(default_factory=list)  # List of (N,) labels
    accumulated_logits: List[np.ndarray] = field(default_factory=list)  # List of (N, num_classes)
    accumulated_topk: List[np.ndarray] = field(default_factory=list)    # List of (N, k, 2)

    # For role-aware consensus
    node_confidence: Optional[float] = field(default=None)  # max softmax prob
    node_entropy: Optional[float] = field(default=None)     # prediction entropy
    node_reliability: Optional[float] = field(default=None)  # validation-set F1

    def add_received_label(self, label: np.ndarray) -> None:
        """Add received label array to accumulated state."""
        self.accumulated_labels.append(label.copy() if isinstance(label, np.ndarray) else label)

    def add_received_logits(self, logits: np.ndarray) -> None:
        """Add received logits array to accumulated state."""
        self.accumulated_logits.append(logits.copy() if isinstance(logits, np.ndarray) else logits)

    def add_received_topk(self, topk: np.ndarray) -> None:
        """Add received topk array to accumulated state."""
        self.accumulated_topk.append(topk.copy() if isinstance(topk, np.ndarray) else topk)


@dataclass
class SimulationResult:
    """Result of R-round gossip simulation.

    Contains final predictions, metrics, and communication statistics.
    """
    final_predictions: np.ndarray           # (N,) final class predictions after R rounds
    fusion_f1: float
    fusion_accuracy: float
    local_mean_f1: float                    # mean of per-node F1 at R=0 (baseline)
    centralized_full_fusion_f1: float       # global late fusion upper bound (R→∞ full topology)
    gap_to_global_fusion: float
    estimated_bits_per_message: float
    estimated_bits_total: float
    messages_per_round: int
    total_messages: int
    rounds: int
    topology: str
    representation: str


class GossipSimulator:
    """R-round gossip simulator.

    Simulates decentralized consensus under topology constraints.
    Each round, every edge performs bidirectional exchange:
      - node u sends its current state to v
      - node v sends its current state to u
      - both nodes update their accumulated state

    State accumulation over rounds:
      - Round 0: just self
      - Round 1: self + 1-hop neighbors
      - Round 2: self + 1-hop + 2-hop neighbors (via neighbors forwarding)
      - etc.

    As R→large with full topology, accumulated state approaches full global
    fusion (centralized late fusion upper bound).
    """

    def __init__(
        self,
        num_nodes: int,
        num_classes: int,
        representation: str,  # "label_only" | "topk_logits" | "full_logits"
        topology: str,         # "full" | "ring" | "line" | "star"
        rounds: int,
        top_k: int = 1,
        seed: int = 42,
        consensus_policy: ConsensusPolicy = "naive_average",
        top_m: int = None,
        alpha: float = None,
    ):
        """Initialize gossip simulator.

        Args:
            num_nodes: Number of nodes in the network.
            num_classes: Number of activity classes.
            representation: Representation type for messages.
            topology: Topology name ("full", "ring", "line", "star").
            rounds: Number of gossip rounds (R).
            top_k: K value for topk_logits representation.
            seed: Random seed for reproducibility.
            consensus_policy: Consensus policy to use.
            top_m: Number of top speakers to consider for speaker_top_m policy.
        """
        self.num_nodes = num_nodes
        self.num_classes = num_classes
        self.representation = representation
        self.topology_name = topology
        self.rounds = rounds
        self.top_k = top_k
        self.seed = seed
        self.consensus_policy = consensus_policy
        self.top_m = top_m
        self.alpha = alpha if alpha is not None else 0.5  # default 0.5 for self_residual_average

        # Validate representation
        if representation not in ("label_only", "topk_logits", "full_logits"):
            raise ValueError(f"Unknown representation: {representation}")

        # Get topology
        self.topology = get_topology(topology, num_nodes)

        # Per-node states
        self.node_states: List[NodeState] = [
            NodeState(node_id=i) for i in range(num_nodes)
        ]

        # Bits per message
        self._bits_per_message = message_bits(representation, num_classes, top_k)

        # RNG for reproducibility
        self.rng = np.random.default_rng(seed)

    @property
    def bits_per_message(self) -> float:
        """Bits per message for the current representation."""
        return self._bits_per_message

    @property
    def edges_per_round(self) -> int:
        """Number of edges communicating per round."""
        return self.topology.edges_per_round

    @property
    def messages_per_round(self) -> int:
        """Total messages per round (bidirectional: 2 per edge)."""
        return self.topology.edges_per_round * 2

    @property
    def total_bits(self) -> float:
        """Total bits transmitted over all rounds.

        Formula: bits_per_message * messages_per_round * rounds
        """
        return self._bits_per_message * self.messages_per_round * self.rounds

    def set_node_data(
        self,
        node_id: int,
        label: np.ndarray,
        logits: np.ndarray = None,
        topk_data: np.ndarray = None,
        reliability: float = None,
    ) -> None:
        """Set per-node data (label and/or logits from local model inference).

        Args:
            node_id: Node index (0 to num_nodes-1).
            label: (N,) class label indices from local model.
            logits: (N, num_classes) full logits (optional, for full_logits rep).
            topk_data: (N, k, 2) top-k data (optional, for topk_logits rep).
            reliability: Optional validation-set F1 for reliability weighting.
        """
        if node_id < 0 or node_id >= self.num_nodes:
            raise ValueError(f"node_id {node_id} out of range [0, {self.num_nodes})")

        state = self.node_states[node_id]
        state.local_label = label.copy() if label is not None else None
        state.local_logits = logits.copy() if logits is not None else None
        state.local_topk = topk_data.copy() if topk_data is not None else None
        state.node_reliability = reliability

        # Compute confidence and entropy after local model inference
        if logits is not None:
            # softmax probabilities
            probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = probs / np.sum(probs, axis=1, keepdims=True)

            # confidence = max softmax prob
            state.node_confidence = float(np.mean(np.max(probs, axis=1)))

            # entropy = -sum(p * log(p))
            entropy_per_sample = -np.sum(probs * np.log(probs + 1e-10), axis=1)
            state.node_entropy = float(np.mean(entropy_per_sample))

        # Initialize accumulated state with self at round 0
        if label is not None:
            state.accumulated_labels = [label.copy()]
        if logits is not None:
            state.accumulated_logits = [logits.copy()]
        if topk_data is not None:
            state.accumulated_topk = [topk_data.copy()]

    def run(self) -> SimulationResult:
        """Run R-round gossip simulation.

        Returns SimulationResult with final predictions and metrics.
        """
        # Run gossip rounds
        for r in range(self.rounds):
            self._exchange_and_update(r)

        # Compute final predictions from accumulated state
        final_predictions = self._compute_final_predictions()

        # Compute metrics
        fusion_f1, fusion_accuracy = self._compute_metrics(final_predictions)

        # Compute local baseline F1 (mean of per-node F1 at R=0)
        local_mean_f1 = self._compute_local_mean_f1()

        # Compute centralized upper bound (full topology, R→∞, full_logits)
        centralized_full_fusion_f1 = self._compute_centralized_upper_bound()

        # Gap to global fusion
        gap = centralized_full_fusion_f1 - fusion_f1

        return SimulationResult(
            final_predictions=final_predictions,
            fusion_f1=fusion_f1,
            fusion_accuracy=fusion_accuracy,
            local_mean_f1=local_mean_f1,
            centralized_full_fusion_f1=centralized_full_fusion_f1,
            gap_to_global_fusion=gap,
            estimated_bits_per_message=self._bits_per_message,
            estimated_bits_total=self.total_bits,
            messages_per_round=self.messages_per_round,
            total_messages=self.messages_per_round * self.rounds,
            rounds=self.rounds,
            topology=self.topology_name,
            representation=self.representation,
        )

    def _exchange_and_update(self, round: int) -> None:
        """One round of message exchange and consensus update.

        For each edge (u,v) in the topology:
          - node u sends its current accumulated state to v
          - node v sends its current accumulated state to u
          - both nodes update their accumulated state with received data

        After all edges have exchanged, each node has received information
        from all nodes reachable within (round+1) hops.
        """
        adj = self.topology.adjacency

        # Collect all exchanges for this round
        # For each node, collect received data from each neighbor
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):  # Undirected: only upper triangle
                if adj[i, j] == 1:
                    # Edge (i, j): bidirectional exchange
                    self._exchange_pair(i, j, round)

    def _exchange_pair(self, node_u: int, node_v: int, round: int) -> None:
        """Bidirectional exchange between a pair of connected nodes.

        Both nodes send their latest accumulated state to each other
        and update their accumulated state with received data.
        """
        state_u = self.node_states[node_u]
        state_v = self.node_states[node_v]

        # Node u sends to v — send ACCUMULATED state (latest fused from self+neighbors),
        # not local_label (original, never updated after set_node_data)
        if self.representation == "label_only":
            # Send latest accumulated label (most recent fused view from self+neighbors)
            u_to_send = state_u.accumulated_labels[-1] if state_u.accumulated_labels else state_u.local_label
            if u_to_send is not None:
                state_v.add_received_label(u_to_send)
        elif self.representation == "topk_logits":
            u_to_send = state_u.accumulated_topk[-1] if state_u.accumulated_topk else state_u.local_topk
            if u_to_send is not None:
                state_v.add_received_topk(u_to_send)
        elif self.representation == "full_logits":
            u_to_send = state_u.accumulated_logits[-1] if state_u.accumulated_logits else state_u.local_logits
            if u_to_send is not None:
                state_v.add_received_logits(u_to_send)

        # Node v sends to u — send ACCUMULATED state, not local_label
        if self.representation == "label_only":
            v_to_send = state_v.accumulated_labels[-1] if state_v.accumulated_labels else state_v.local_label
            if v_to_send is not None:
                state_u.add_received_label(v_to_send)
        elif self.representation == "topk_logits":
            v_to_send = state_v.accumulated_topk[-1] if state_v.accumulated_topk else state_v.local_topk
            if v_to_send is not None:
                state_u.add_received_topk(v_to_send)
        elif self.representation == "full_logits":
            v_to_send = state_v.accumulated_logits[-1] if state_v.accumulated_logits else state_v.local_logits
            if v_to_send is not None:
                state_u.add_received_logits(v_to_send)

    def _compute_final_predictions(self) -> np.ndarray:
        """Compute final predictions from accumulated state.

        Uses consensus function appropriate for the representation type.
        """
        if self.representation == "label_only":
            return self._compute_label_predictions()
        elif self.representation == "topk_logits":
            return self._compute_topk_predictions()
        elif self.representation == "full_logits":
            return self._compute_logits_predictions()
        else:
            raise ValueError(f"Unknown representation: {self.representation}")

    def _compute_label_predictions(self) -> np.ndarray:
        """Compute majority vote predictions from accumulated labels."""
        all_labels = [state.accumulated_labels for state in self.node_states]

        # For each node, compute consensus from its accumulated labels
        # Then final prediction is majority vote across nodes' consensus
        node_preds = []
        for state in self.node_states:
            if len(state.accumulated_labels) == 0:
                raise ValueError(f"Node {state.node_id} has no accumulated labels")
            if len(state.accumulated_labels) == 1:
                # Only self: direct argmax
                node_preds.append(state.accumulated_labels[0])
            else:
                # Weighted or naive consensus based on policy
                if self.consensus_policy == "naive_average":
                    fused = majority_label_consensus(state.accumulated_labels, self.num_classes)
                elif self.consensus_policy == "reliability_weighted":
                    weights = [s.node_reliability if s.node_reliability is not None else 1.0 for s in self.node_states]
                    fused = weighted_majority_label_consensus(state.accumulated_labels, weights, self.num_classes)
                else:
                    # Default to naive
                    fused = majority_label_consensus(state.accumulated_labels, self.num_classes)
                node_preds.append(fused)

        # Final: majority vote across nodes
        return majority_label_consensus(node_preds, self.num_classes)

    def _compute_logits_predictions(self) -> np.ndarray:
        """Compute average logits predictions from accumulated logits.

        For weighted consensus, we use the latest accumulated logits from each node
        (accumulated[-1]), not the full history. Weights are per-node.

        Phase 2.13 logit-preserving policies use ALL accumulated logits
        (not just latest) to better exploit multi-round information.
        """
        # Handle self_residual_average separately — needs self/neighbor split
        if self.consensus_policy == "self_residual_average":
            return self._compute_self_residual_predictions()

        # Get latest logits from each node for consensus
        latest_logits = []
        for state in self.node_states:
            if len(state.accumulated_logits) == 0:
                raise ValueError(f"Node {state.node_id} has no accumulated logits")
            latest_logits.append(state.accumulated_logits[-1])

        # Get per-node weights for weighted consensus
        def get_node_weights():
            if self.consensus_policy == "confidence_weighted":
                return [s.node_confidence if s.node_confidence is not None else 1.0 for s in self.node_states]
            elif self.consensus_policy == "entropy_inverse_weighted":
                weights = []
                for s in self.node_states:
                    if s.node_entropy is not None and s.node_entropy > 0:
                        weights.append(1.0 / s.node_entropy)
                    else:
                        weights.append(1.0)
                return weights
            elif self.consensus_policy in ("reliability_weighted", "hard_top1_reliability", "hard_top2_reliability"):
                return [s.node_reliability if s.node_reliability is not None else 1.0 for s in self.node_states]
            return None

        weights = get_node_weights()

        # Phase 2.13: logit-preserving consensus policies
        if self.consensus_policy == "logit_average":
            # Use ALL accumulated logits (not just latest)
            all_logits = []
            for state in self.node_states:
                all_logits.extend(state.accumulated_logits)
            fused = logit_average_consensus(all_logits)
            return np.argmax(fused, axis=1)

        elif self.consensus_policy == "confidence_weighted_logits":
            # Per-sample confidence-weighted using accumulated logits
            confidences = []
            for state in self.node_states:
                # Use latest logits for confidence computation
                probs = np.exp(state.accumulated_logits[-1] - np.max(state.accumulated_logits[-1], axis=1, keepdims=True))
                probs = probs / np.sum(probs, axis=1, keepdims=True)
                conf = np.max(probs, axis=1)
                confidences.append(conf)
            all_logits = [state.accumulated_logits[-1] for state in self.node_states]
            fused = confidence_weighted_logits_consensus(all_logits, confidences)
            return np.argmax(fused, axis=1)

        elif self.consensus_policy == "reliability_weighted_logits":
            # Node-level reliability weighting using accumulated logits
            node_weights = [s.node_reliability if s.node_reliability is not None else 1.0 for s in self.node_states]
            all_logits = [state.accumulated_logits[-1] for state in self.node_states]
            fused = reliability_weighted_logits_consensus(all_logits, node_weights)
            return np.argmax(fused, axis=1)

        elif self.consensus_policy == "margin_weighted_logits":
            # Prediction margin-gated weighting
            margins = []
            for state in self.node_states:
                probs = np.exp(state.accumulated_logits[-1] - np.max(state.accumulated_logits[-1], axis=1, keepdims=True))
                probs = probs / np.sum(probs, axis=1, keepdims=True)
                sorted_probs = np.sort(probs, axis=1)
                margin = sorted_probs[:, -1] - sorted_probs[:, -2]
                margins.append(margin)
            all_logits = [state.accumulated_logits[-1] for state in self.node_states]
            fused = margin_weighted_logits_consensus(all_logits, margins, threshold=0.1)
            return np.argmax(fused, axis=1)

        # Original consensus dispatch
        if weights is not None:
            if self.consensus_policy == "hard_top1_reliability":
                fused = hard_top1_reliability_consensus(latest_logits, weights, self.num_classes)
            elif self.consensus_policy == "hard_top2_reliability":
                fused = hard_top2_reliability_consensus(latest_logits, weights, self.num_classes)
            else:
                # Weighted average across nodes' latest logits
                fused = weighted_average_logits_consensus(latest_logits, weights)
        else:
            # Naive average across nodes
            fused = average_logits_consensus(latest_logits)

        return np.argmax(fused, axis=1)

    def _compute_self_residual_predictions(self) -> np.ndarray:
        """Compute self-residual averaging predictions.

        update = (1 - alpha) * self + alpha * neighbor_aggregate

        Each node computes its own residual update using accumulated neighbor logits.
        We compute the global fused prediction by averaging per-node residual results.
        """
        all_residual_logits = []
        for state in self.node_states:
            # self_logits: local model output (first in accumulated)
            self_logits = state.accumulated_logits[0] if state.accumulated_logits else state.local_logits
            # neighbor_logits: all subsequent entries in accumulated
            if len(state.accumulated_logits) > 1:
                neighbor_logits = state.accumulated_logits[1:]
            else:
                neighbor_logits = []

            residual = self_residual_average_consensus(self_logits, neighbor_logits, self.alpha)
            all_residual_logits.append(residual)

        # Global prediction: average per-node residuals then argmax
        stacked = np.stack(all_residual_logits, axis=0)  # (num_nodes, N, num_classes)
        fused = np.mean(stacked, axis=0)                # (N, num_classes)
        return np.argmax(fused, axis=1)

    def _compute_topk_predictions(self) -> np.ndarray:
        """Compute top-k fusion predictions from accumulated topk data.

        We use the latest topk data from each node and fuse across nodes.
        """
        # Get latest topk from each node
        latest_topk = []
        for state in self.node_states:
            if len(state.accumulated_topk) == 0:
                raise ValueError(f"Node {state.node_id} has no accumulated topk")
            latest_topk.append(state.accumulated_topk[-1])

        # Compute speaker weights if needed
        weights = None
        if self.consensus_policy == "speaker_top_m" and self.top_m is not None:
            weights = [s.node_reliability if s.node_reliability is not None else 1.0 for s in self.node_states]

        # Fuse across nodes
        if weights is not None:
            fused = topk_fusion_with_speakers(latest_topk, weights, self.num_classes, self.top_k, self.top_m)
        else:
            fused = topk_fusion_consensus(latest_topk, self.num_classes, self.top_k)

        return fused

    def _compute_metrics(self, predictions: np.ndarray) -> Tuple[float, float]:
        """Compute F1 and accuracy from predictions.

        Note: Requires ground truth labels to be set via set_node_data.
        Uses the first node's local labels as ground truth (all nodes have same y).
        """
        # Get ground truth from first node
        if self.node_states[0].local_label is not None:
            y_true = self.node_states[0].local_label
        elif self.node_states[0].accumulated_labels:
            y_true = self.node_states[0].accumulated_labels[0]
        else:
            raise ValueError("No ground truth labels available")

        accuracy = float(np.mean(predictions == y_true))
        f1 = self._f1_score_macro(y_true, predictions)
        return f1, accuracy

    def _f1_score_macro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute macro F1 score."""
        classes = np.unique(np.concatenate([y_true, y_pred]))
        f1s = []
        for c in classes:
            tp = int(np.sum((y_true == c) & (y_pred == c)))
            fp = int(np.sum((y_true != c) & (y_pred == c)))
            fn = int(np.sum((y_true == c) & (y_pred != c)))
            denom = 2 * tp + fp + fn
            f1s.append(0.0 if denom == 0 else 2 * tp / denom)
        return float(np.mean(f1s))

    def _compute_local_mean_f1(self) -> float:
        """Compute mean of per-node F1 at R=0 (local-only baseline).

        Each node predicts using only its own local data without
        any gossip communication.
        """
        f1s = []
        for state in self.node_states:
            if state.local_label is not None and state.local_logits is not None:
                # Use local logits to predict
                local_pred = np.argmax(state.local_logits, axis=1)
                f1 = self._f1_score_macro(state.local_label, local_pred)
                f1s.append(f1)
            elif state.local_label is not None:
                # Label only: predict self label
                f1 = self._f1_score_macro(state.local_label, state.local_label)
                f1s.append(f1)

        return float(np.mean(f1s)) if f1s else 0.0

    def _compute_centralized_upper_bound(self) -> float:
        """Compute centralized full fusion upper bound.

        This represents the ideal case where:
        - Full topology (all nodes connected)
        - Infinite rounds (all information reaches all nodes)
        - Full logits representation (maximum information)

        Simulated by averaging all nodes' full logits.
        """
        all_logits = []
        labels = None
        for state in self.node_states:
            if state.local_logits is not None:
                all_logits.append(state.local_logits)
                labels = state.local_label

        if not all_logits or labels is None:
            return 0.0

        # Average all logits
        stacked = np.stack(all_logits, axis=0)
        avg = np.mean(stacked, axis=0)
        predictions = np.argmax(avg, axis=1)

        return self._f1_score_macro(labels, predictions)
