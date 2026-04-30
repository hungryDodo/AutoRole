"""Gossip/consensus update rules for R-round communication simulation.

These functions implement different consensus strategies for aggregating
information across nodes during gossip communication.
"""
from __future__ import annotations
from typing import List, Callable, Optional
import numpy as np


def majority_label_consensus(
    local_labels: List[np.ndarray],
    num_classes: int
) -> np.ndarray:
    """Majority vote over labels from all communicating nodes.

    Each node maintains a running vote count across all received labels.
    At each update step, votes are tallied and the majority class wins.

    Args:
        local_labels: List of (N,) label arrays from self + neighbors.
                      Each array corresponds to one node's labels.
        num_classes: Total number of classes for bincount.

    Returns:
        (N,) array of consensus labels after majority voting.
    """
    if not local_labels:
        raise ValueError("local_labels cannot be empty")

    # Stack labels: (N, num_nodes) where N is number of samples per round
    # Note: We assume all nodes have the same number of samples
    stacked = np.stack(local_labels, axis=1)  # (N, num_nodes)

    # For each sample, count votes across nodes and pick majority
    # np.bincount requires non-negative int inputs
    votes = np.apply_along_axis(
        lambda x: np.bincount(x.astype(int), minlength=num_classes).argmax(),
        1,
        stacked
    )
    return votes


def average_logits_consensus(
    local_logits: List[np.ndarray]
) -> np.ndarray:
    """Average logits from all communicating nodes.

    Simple mean fusion: each node's logits contribute equally.
    Final prediction is argmax of the averaged logits.

    Args:
        local_logits: List of (N, num_classes) logits arrays from self + neighbors.

    Returns:
        (N, num_classes) averaged logits.
    """
    if not local_logits:
        raise ValueError("local_logits cannot be empty")

    # Stack and average: (N, num_classes)
    stacked = np.stack(local_logits, axis=0)  # (num_nodes, N, num_classes)
    avg = np.mean(stacked, axis=0)  # (N, num_classes)
    return avg


def weighted_average_consensus(
    local_logits: List[np.ndarray],
    confidences: List[np.ndarray]
) -> np.ndarray:
    """Confidence-weighted average of logits.

    Placeholder for Phase 2.12: uses per-node confidence scores to weight
    each node's contribution to the consensus.

    Weight formula: w_i = softmax(confidence_i) across nodes for each sample.

    Args:
        local_logits: List of (N, num_classes) logits arrays.
        confidences: List of (N,) confidence scores (e.g., max softmax probs).

    Returns:
        (N, num_classes) confidence-weighted averaged logits.
    """
    if not local_logits:
        raise ValueError("local_logits cannot be empty")

    if len(local_logits) != len(confidences):
        raise ValueError("local_logits and confidences must have same length")

    # Stack: (num_nodes, N, num_classes) and (num_nodes, N)
    stacked_logits = np.stack(local_logits, axis=0)  # (num_nodes, N, num_classes)
    stacked_conf = np.stack(confidences, axis=0)      # (num_nodes, N)

    # Softmax over nodes for each sample: (num_nodes, N)
    # Subtract max for numerical stability
    exp_conf = np.exp(stacked_conf - np.max(stacked_conf, axis=0, keepdims=True))
    weights = exp_conf / np.sum(exp_conf, axis=0, keepdims=True)  # (num_nodes, N)

    # Broadcast weights: (num_nodes, N, 1) * (num_nodes, N, num_classes) -> (N, num_classes)
    weighted = weights[:, :, np.newaxis] * stacked_logits
    result = np.sum(weighted, axis=0)  # (N, num_classes)

    return result


def weighted_majority_label_consensus(
    labels: List[np.ndarray],
    weights: List[float],
    num_classes: int
) -> np.ndarray:
    """Weighted majority vote - higher weight = more influence.

    Each node's label vote is weighted by its reliability/confidence score.
    For each sample, we accumulate weighted votes at each class index,
    then pick the class with highest weighted vote total.

    Args:
        labels: List of (N,) label arrays from each node.
        weights: List of per-node weights (higher = more influence).
        num_classes: Total number of classes for bincount.

    Returns:
        (N,) array of consensus labels after weighted majority voting.
    """
    if not labels:
        raise ValueError("labels cannot be empty")
    if len(labels) != len(weights):
        raise ValueError("labels and weights must have same length")

    n_samples = labels[0].shape[0]
    stacked = np.stack(labels, axis=1)  # (N, num_nodes)
    weights_arr = np.array(weights, dtype=np.float32)  # (num_nodes,)

    # For each sample, compute weighted vote per class
    result = np.zeros(n_samples, dtype=int)
    for j in range(n_samples):
        vote_counts = np.zeros(num_classes, dtype=np.float32)
        for i, (label_val, w) in enumerate(zip(stacked[j], weights_arr)):
            vote_counts[int(label_val)] += w
        result[j] = int(np.argmax(vote_counts))
    return result


def weighted_average_logits_consensus(
    logits_list: List[np.ndarray],
    weights: List[float]
) -> np.ndarray:
    """Weighted average of logits - higher weight = more influence.

    Each node's logits are weighted by its reliability/confidence score.
    Final prediction is argmax of the weighted averaged logits.

    Args:
        logits_list: List of (N, num_classes) logits arrays from each node.
        weights: List of per-node weights (higher = more influence).

    Returns:
        (N, num_classes) weighted averaged logits.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")
    if len(logits_list) != len(weights):
        raise ValueError("logits_list and weights must have same length")

    stacked = np.stack(logits_list, axis=0)  # (num_nodes, N, num_classes)
    weights_arr = np.array(weights, dtype=np.float32)[:, np.newaxis, np.newaxis]  # (num_nodes, 1, 1)

    # Normalize weights
    total_weight = np.sum(weights_arr, axis=0, keepdims=True)
    normalized_weights = weights_arr / total_weight  # (num_nodes, 1, 1)

    weighted = normalized_weights * stacked
    result = np.sum(weighted, axis=0)  # (N, num_classes)
    return result


def topk_fusion_with_speakers(
    topk_list: List[np.ndarray],
    weights: List[float],
    num_classes: int,
    top_k: int,
    top_m: int
) -> np.ndarray:
    """Top-k fusion but only from top-m speakers by weight.

    Select the top-m nodes by weight, then perform top-k fusion
    using only those nodes' contributions.

    Args:
        topk_list: List of (N, k, 2) arrays where [.,.,0]=class_idx, [.,.,1]=logit_value.
        weights: List of per-node weights (higher = more influence).
        num_classes: Total number of classes.
        top_k: K value for top-k representation.
        top_m: Only consider top-m nodes by weight.

    Returns:
        (N,) final class predictions.
    """
    if not topk_list:
        raise ValueError("topk_list cannot be empty")
    if len(topk_list) != len(weights):
        raise ValueError("topk_list and weights must have same length")

    n_samples = topk_list[0].shape[0]
    weights_arr = np.array(weights, dtype=np.float32)

    # Select top-m nodes by weight
    if top_m < len(weights_arr):
        top_m_indices = np.argsort(weights_arr)[-top_m:]
    else:
        top_m_indices = np.arange(len(weights_arr))

    # Accumulate logit values at each class index from top-m nodes only
    fused = np.zeros((n_samples, num_classes), dtype=np.float32)

    for idx in top_m_indices:
        topk_data = topk_list[idx]
        for j in range(n_samples):
            for i in range(top_k):
                class_idx = int(topk_data[j, i, 0])
                val = topk_data[j, i, 1]
                fused[j, class_idx] += val

    return np.argmax(fused, axis=1)


def topk_fusion_consensus(
    local_topk: List[np.ndarray],
    num_classes: int,
    top_k: int
) -> np.ndarray:
    """Fuse top-k sparse representations via accumulation.

    Each node sends top-k (class_idx, logit_value) pairs.
    We accumulate logit values at each class index across all nodes,
    then argmax to get final prediction.

    Args:
        local_topk: List of (N, k, 2) arrays where [.,.,0]=class_idx, [.,.,1]=logit_value.
        num_classes: Total number of classes.
        top_k: K value for top-k representation.

    Returns:
        (N,) final class predictions.
    """
    if not local_topk:
        raise ValueError("local_topk cannot be empty")

    n_samples = local_topk[0].shape[0]
    fused = np.zeros((n_samples, num_classes), dtype=np.float32)

    for topk_data in local_topk:
        # topk_data shape: (N, k, 2)
        for j in range(n_samples):
            for i in range(top_k):
                class_idx = int(topk_data[j, i, 0])
                val = topk_data[j, i, 1]
                fused[j, class_idx] += val

    return np.argmax(fused, axis=1)


# =============================================================================
# Phase 2.12b: Oracle / Hard Role Ablation Policies
# =============================================================================

def hard_top1_reliability_consensus(
    logits_list: List[np.ndarray],
    weights: List[float],
    num_classes: int
) -> np.ndarray:
    """Use only the most reliable node's logits.

    DIAGNOSTIC ONLY — not deployable. Requires validation F1 to rank nodes.

    Args:
        logits_list: List of (N, num_classes) logits arrays from each node.
        weights: Per-node reliability scores (higher = more reliable).
        num_classes: Number of classes.

    Returns:
        (N, num_classes) logits from the single most reliable node.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")
    if len(logits_list) != len(weights):
        raise ValueError("logits_list and weights must have same length")

    # Select the node with highest weight (most reliable)
    best_idx = int(np.argmax(weights))
    return logits_list[best_idx]


def hard_top2_reliability_consensus(
    logits_list: List[np.ndarray],
    weights: List[float],
    num_classes: int
) -> np.ndarray:
    """Use only the top-2 most reliable nodes' logits (averaged).

    Deployable hard ablation: equivalent to top_m=1 in speaker_top_m
    but explicitly named for ablation study clarity.

    Args:
        logits_list: List of (N, num_classes) logits arrays from each node.
        weights: Per-node reliability scores (higher = more reliable).
        num_classes: Number of classes.

    Returns:
        (N, num_classes) averaged logits from top-2 most reliable nodes.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")
    if len(logits_list) != len(weights):
        raise ValueError("logits_list and weights must have same length")

    # Get indices of top-2 by weight
    indices = np.argsort(weights)[-2:]  # two highest
    top2_logits = [logits_list[i] for i in indices]

    # Simple average of top-2
    stacked = np.stack(top2_logits, axis=0)  # (2, N, num_classes)
    return np.mean(stacked, axis=0)  # (N, num_classes)


# =============================================================================
# Phase 2.13: Logit-Preserving Consensus Policies
# =============================================================================

def logit_average_consensus(
    logits_list: List[np.ndarray]
) -> np.ndarray:
    """Simple average of accumulated logits from all nodes.

    Uses ALL accumulated logits (not just latest), where each node's
    accumulated list grows with each round. Each node's logits appear
    in the list once per round they were received.

    Args:
        logits_list: List of (N, num_classes) logits arrays from all
                     accumulated entries (self + neighbors across all rounds).

    Returns:
        (N, num_classes) averaged logits.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")

    stacked = np.stack(logits_list, axis=0)  # (num_entries, N, num_classes)
    avg = np.mean(stacked, axis=0)           # (N, num_classes)
    return avg


def confidence_weighted_logits_consensus(
    logits_list: List[np.ndarray],
    confidences: List[np.ndarray]
) -> np.ndarray:
    """Per-sample confidence-weighted average of logits.

    Weight formula: softmax(confidence) across nodes for each sample.
    Uses numerical stability technique (subtract max before exp).

    Args:
        logits_list: List of (N, num_classes) logits arrays from each node.
        confidences: List of (N,) confidence scores (e.g., max softmax probs).

    Returns:
        (N, num_classes) confidence-weighted averaged logits.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")
    if len(logits_list) != len(confidences):
        raise ValueError("logits_list and confidences must have same length")

    stacked_logits = np.stack(logits_list, axis=0)   # (num_nodes, N, num_classes)
    stacked_conf = np.stack(confidences, axis=0)      # (num_nodes, N)

    # Softmax over nodes for each sample: (num_nodes, N)
    # Subtract max for numerical stability
    exp_conf = np.exp(stacked_conf - np.max(stacked_conf, axis=0, keepdims=True))
    weights = exp_conf / np.sum(exp_conf, axis=0, keepdims=True)  # (num_nodes, N)

    # Broadcast: (num_nodes, N, 1) * (num_nodes, N, num_classes) -> (N, num_classes)
    weighted = weights[:, :, np.newaxis] * stacked_logits
    result = np.sum(weighted, axis=0)

    return result


def reliability_weighted_logits_consensus(
    logits_list: List[np.ndarray],
    weights: List[float]
) -> np.ndarray:
    """Node-level F1-weighted average of logits.

    Same as weighted_average_logits_consensus but accepts node-level
    weights (not per-sample). Weights are typically validation-set F1 scores.

    Args:
        logits_list: List of (N, num_classes) logits arrays from each node.
        weights: List of per-node weights (higher = more reliable).

    Returns:
        (N, num_classes) weighted averaged logits.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")
    if len(logits_list) != len(weights):
        raise ValueError("logits_list and weights must have same length")

    stacked = np.stack(logits_list, axis=0)  # (num_nodes, N, num_classes)
    weights_arr = np.array(weights, dtype=np.float32)[:, np.newaxis, np.newaxis]  # (num_nodes, 1, 1)

    # Normalize weights
    total_weight = np.sum(weights_arr, axis=0, keepdims=True)
    normalized_weights = weights_arr / total_weight  # (num_nodes, 1, 1)

    weighted = normalized_weights * stacked
    result = np.sum(weighted, axis=0)  # (N, num_classes)
    return result


def margin_weighted_logits_consensus(
    logits_list: List[np.ndarray],
    margins: List[np.ndarray],
    threshold: float = 0.1
) -> np.ndarray:
    """Prediction margin-gated weighting for logit consensus.

    For each sample:
    - If margin > threshold: use that node's logits directly (high confidence)
    - If margin <= threshold: blend across nodes weighted by margin

    Margin is defined as the difference between top-2 softmax probabilities.

    Args:
        logits_list: List of (N, num_classes) logits arrays from each node.
        margins: List of (N,) prediction margins (top1_prob - top2_prob).
        threshold: Margin threshold below which blending occurs.

    Returns:
        (N, num_classes) margin-gated blended logits.
    """
    if not logits_list:
        raise ValueError("logits_list cannot be empty")
    if len(logits_list) != len(margins):
        raise ValueError("logits_list and margins must have same length")

    num_nodes = len(logits_list)
    n_samples = logits_list[0].shape[0]
    num_classes = logits_list[0].shape[1]

    stacked_logits = np.stack(logits_list, axis=0)  # (num_nodes, N, num_classes)
    stacked_margins = np.stack(margins, axis=0)      # (num_nodes, N)

    # Softmax over nodes for each sample
    exp_margins = np.exp(stacked_margins - np.max(stacked_margins, axis=0, keepdims=True))
    margin_weights = exp_margins / np.sum(exp_margins, axis=0, keepdims=True)  # (num_nodes, N)

    # Identify high-margin nodes per sample: margin > threshold
    high_margin_mask = stacked_margins > threshold  # (num_nodes, N)

    # For each sample, if any node has margin > threshold, use that node directly
    # Otherwise, blend all nodes
    result = np.zeros((n_samples, num_classes), dtype=np.float32)

    for j in range(n_samples):
        high_margin_nodes = np.where(high_margin_mask[:, j])[0]
        if len(high_margin_nodes) > 0:
            # Use the node with highest margin directly
            best_node = high_margin_nodes[np.argmax(stacked_margins[high_margin_nodes, j])]
            result[j] = stacked_logits[best_node, j]
        else:
            # Blend: margin-weighted average
            w = margin_weights[:, j, np.newaxis]  # (num_nodes, 1)
            result[j] = np.sum(w * stacked_logits[:, j], axis=0)

    return result


def self_residual_average_consensus(
    self_logits: np.ndarray,
    neighbor_logits: List[np.ndarray],
    alpha: float
) -> np.ndarray:
    """Self-residual averaging: update = (1 - alpha) * self + alpha * neighbor_aggregate.

    Formula: update = (1 - alpha) * self_state + alpha * neighbor_aggregate

    - alpha=1.0: equivalent to naive averaging (neighbor aggregate only, no self weight)
    - alpha=0.0: no mixing (R=0 behavior, returns self unchanged)
    - alpha=0.25, 0.5, 0.75: intermediate mixing

    Args:
        self_logits: (N, num_classes) local model's logits.
        neighbor_logits: List of (N, num_classes) logits from neighbors.
        alpha: Mixing coefficient in {0.25, 0.5, 0.75, 1.0}.

    Returns:
        (N, num_classes) mixed logits.
    """
    if alpha < 0 or alpha > 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    if not neighbor_logits:
        # No neighbors: no mixing possible, return self
        return self_logits

    # Neighbor aggregate: simple average of all neighbor logits
    stacked = np.stack(neighbor_logits, axis=0)  # (num_neighbors, N, num_classes)
    neighbor_agg = np.mean(stacked, axis=0)      # (N, num_classes)

    # Mix: (1 - alpha) * self + alpha * neighbor
    return (1 - alpha) * self_logits + alpha * neighbor_agg
