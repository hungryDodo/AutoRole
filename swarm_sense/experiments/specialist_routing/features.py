"""Feature extraction for learned specialist routing — Phase 2.17.

For each sample and each node, extract a feature vector:
  [confidence, margin, entropy, per_class_reliability, global_reliability]

Output shapes:
  node_features: (num_samples, num_nodes, num_features)
  labels: (num_samples,) — ground truth
  node_preds: (num_samples, num_nodes) — predicted class per node
  node_true_correct: (num_samples, num_nodes) — bool: did this node predict correctly?
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Softmax and basic per-node helpers (mirrored from routers.py for self-containment)
# ---------------------------------------------------------------------------

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute softmax probabilities with optional temperature scaling.

    Args:
        logits     : (N, num_classes) raw logits
        temperature: T > 0. Divides logits before softmax (T=1 = no scaling)

    Returns:
        probs : (N, num_classes) probability distribution, sum=1
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def confidence_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Max softmax probability per sample.

    Args:
        logits      : (N, num_classes)
        temperature : scalar

    Returns:
        max_prob : (N,) max_i softmax(logits[i] / T)[i]
    """
    probs = softmax(logits, temperature)
    return probs.max(axis=1)


def margin_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Margin = top1_prob - top2_prob per sample.

    Args:
        logits      : (N, num_classes)
        temperature : scalar

    Returns:
        margin : (N,) top1 - top2
    """
    probs = softmax(logits, temperature)
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    return sorted_probs[:, 0] - sorted_probs[:, 1]


def entropy_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Entropy of softmax distribution per sample: -sum(p * log2(p)).

    Args:
        logits      : (N, num_classes)
        temperature : scalar

    Returns:
        entropy : (N,) entropy in bits
    """
    probs = softmax(logits, temperature)
    # Avoid log(0) by clamping
    probs_clamped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(probs * np.log2(probs_clamped), axis=1)


def predicted_class_from_logits(logits: np.ndarray) -> np.ndarray:
    """Predicted class index per sample."""
    return np.argmax(logits, axis=1)


# ---------------------------------------------------------------------------
# Reliability helpers
# ---------------------------------------------------------------------------

def per_class_reliability_feature(
    node_logits_list: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
) -> np.ndarray:
    """Per-node reliability for each node's predicted class.

    Args:
        node_logits_list   : List[(N, num_classes)]
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class

    Returns:
        per_class_rel : (N, num_nodes) reliability of node n for its predicted class
    """
    num_nodes = len(node_logits_list)
    n_samples = node_logits_list[0].shape[0]

    per_class_rel = np.zeros((n_samples, num_nodes))
    for n in range(num_nodes):
        preds = predicted_class_from_logits(node_logits_list[n])  # (N,)
        per_class_rel[:, n] = reliability_table[n][preds]
    return per_class_rel


def global_reliability_feature(reliability_table: Dict[int, np.ndarray]) -> np.ndarray:
    """Mean F1 per node across all classes.

    Args:
        reliability_table : Dict[node_id] -> (num_classes,) F1 per class

    Returns:
        global_rel : (num_nodes,) mean reliability per node
    """
    num_nodes = len(reliability_table)
    return np.array([reliability_table[n].mean() for n in range(num_nodes)])


# ---------------------------------------------------------------------------
# Main feature extraction
# ---------------------------------------------------------------------------

def extract_node_features(
    node_logits_list: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    val_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-node features for routing decisions.

    Feature vector per node per sample (8 dims):
        0. confidence: max softmax prob
        1. margin: top1_prob - top2_prob
        2. entropy: -sum(p * log2(p)) normalized
        3. per_class_reliability: from reliability_table[node_id][predicted_class]
        4. global_reliability: overall val F1 for this node
        5. node_id: index (0, 1, 2...)
        6-7. reserved (zeros placeholder)

    Args:
        node_logits_list   : list of (num_samples, num_classes) arrays, one per node
        reliability_table  : dict[node_id] -> np.ndarray (num_classes,) F1 per class
        val_labels         : optional (num_samples,) labels for validation

    Returns:
        node_features     : (num_samples, num_nodes, num_features=8)
        labels            : (num_samples,) — None if val_labels not provided
        node_preds        : (num_samples, num_nodes) — predicted class per node
        node_true_correct : (num_samples, num_nodes) — bool, was prediction correct
        global_reliability: (num_nodes,) — macro F1 per node
    """
    num_nodes = len(node_logits_list)
    n_samples = node_logits_list[0].shape[0]
    num_features = 8

    # Allocate output arrays
    node_features = np.zeros((n_samples, num_nodes, num_features))
    node_preds = np.zeros((n_samples, num_nodes), dtype=int)
    node_true_correct = np.zeros((n_samples, num_nodes), dtype=bool)

    # Global reliability per node (same for all samples)
    global_rel = global_reliability_feature(reliability_table)  # (num_nodes,)

    # Per-class reliability per node per sample
    per_class_rel = per_class_reliability_feature(node_logits_list, reliability_table)  # (N, num_nodes)

    for n in range(num_nodes):
        logits = node_logits_list[n]

        # Feature 0: confidence
        node_features[:, n, 0] = confidence_from_logits(logits)
        # Feature 1: margin
        node_features[:, n, 1] = margin_from_logits(logits)
        # Feature 2: entropy
        node_features[:, n, 2] = entropy_from_logits(logits)
        # Feature 3: per-class reliability (for this node's predicted class)
        node_features[:, n, 3] = per_class_rel[:, n]
        # Feature 4: global reliability (same for all samples, but tiled)
        node_features[:, n, 4] = global_rel[n]
        # Feature 5: node_id
        node_features[:, n, 5] = n
        # Features 6-7: reserved (zeros — already initialized to 0)

        # Predicted class
        node_preds[:, n] = predicted_class_from_logits(logits)

    # Ground truth correctness per node
    if val_labels is not None:
        for n in range(num_nodes):
            node_true_correct[:, n] = node_preds[:, n] == val_labels

    return (
        node_features,
        val_labels,
        node_preds,
        node_true_correct,
        global_rel,
    )
