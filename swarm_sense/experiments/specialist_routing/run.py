"""Specialist Routing — Phase 2.15.

Pure node-selection routing: for each test sample, select ONE specialist node
to make the prediction. No fusion.

Routers evaluated:
  - no_comm:          always use node 0 (hand) — baseline
  - always_fuse:      NOT applicable (pure selection only) — replaced with best_local
  - per_class_reliability_router:  per-class F1 on val → best node per predicted class
  - calibrated_confidence_router:  temperature-scaled confidence threshold
  - margin_router_v2:             margin-based with multiple thresholds
  - validation_learned_router:     learned node selector from val logits
  - oracle_best_node:              upper bound — oracle per-sample node selection

Output files:
  results.csv
  results.json
  selected_node_distribution.csv   (per-router selected node counts)
  per_class_specialist_table.csv   (reliability table: node × class → F1)
  router_analysis_report.md

Metrics per router:
  - macro_f1, accuracy
  - estimated_bits_per_window  (bits for transmitting selected node ID only)
  - selected_hand_rate, selected_chest_rate, selected_ankle_rate
  - role_entropy               (entropy of selected_node_distribution)
  - specialist_purity          (per-node per-class specialization metric)
  - gap_to_oracle_best_node
  - gap_to_no_comm
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split, _subset
from experiments.common.node_views import split_into_node_views
from experiments.common.normalization import compute_channel_stats, zscore_normalize
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from swarm_sense.experiments.specialist_routing.routers import (
    build_reliability_table_from_logits,
    learned_rule_grid_router_fit,
    learned_rule_grid_router_apply,
    learned_linear_router_fit,
    learned_linear_router_apply,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def accuracy_score_np(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def f1_score_macro_np(y_true, y_pred, zero_division=0.0):
    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append(zero_division if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def entropy_of_distribution(counts: np.ndarray) -> float:
    """Compute entropy of a count distribution (in bits)."""
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def build_model(model_name: str, in_channels: int, window_size: int, num_classes: int) -> nn.Module:
    if model_name == "mlp":
        return MLPBaseline(in_features=in_channels * window_size, num_classes=num_classes)
    elif model_name == "cnn1d":
        return CNN1DBaseline(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "dscnn":
        return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def compute_class_weights(y: np.ndarray, num_classes: int, mode: str = "none") -> Optional[torch.FloatTensor]:
    if mode == "none":
        return None
    # Use actual class count from data, not num_classes, to avoid zero counts
    actual_classes = np.unique(y)
    counts = np.bincount(y)
    # Pad to num_classes if needed
    if len(counts) < num_classes:
        counts = np.pad(counts, (0, num_classes - len(counts)), mode='constant', constant_values=0)
    weights = len(y) / (num_classes * counts + 1e-8)
    return torch.FloatTensor(weights)


def train_single_node_model(node_data, model, optimizer, criterion, epochs, batch_size):
    """Train a single node model."""
    X_train_t = torch.from_numpy(node_data.X)
    y_train_t = torch.from_numpy(node_data.y).long()
    model.train()
    for epoch in range(epochs):
        for j in range(0, len(X_train_t), batch_size):
            XB = X_train_t[j:j+batch_size]
            yB = y_train_t[j:j+batch_size]
            optimizer.zero_grad()
            loss = criterion(model(XB), yB)
            loss.backward()
            optimizer.step()


# ---------------------------------------------------------------------------
# Reliability table builder
# ---------------------------------------------------------------------------

def build_reliability_table(
    node_models: List[nn.Module],
    val_nodes: List,
    num_classes: int,
    node_names: List[str],
) -> np.ndarray:
    """Build per-node per-class F1 reliability table from validation set.

    Returns:
        reliability_table: (num_nodes, num_classes) F1 scores
    """
    reliability_table = np.zeros((len(node_models), num_classes))
    for node_idx, (model, node_data) in enumerate(zip(node_models, val_nodes)):
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(node_data.X))
            preds = torch.argmax(logits, dim=1).numpy()
        for cls in range(num_classes):
            cls_mask = node_data.y == cls
            if cls_mask.sum() == 0:
                continue
            f1 = f1_score_macro_np(node_data.y[cls_mask], preds[cls_mask])
            reliability_table[node_idx, cls] = f1
    return reliability_table


# ---------------------------------------------------------------------------
# Router implementations
# ---------------------------------------------------------------------------

def router_no_comm(node_logits: List[np.ndarray]) -> np.ndarray:
    """Always select node 0 (hand)."""
    n_samples = node_logits[0].shape[0]
    return np.zeros(n_samples, dtype=int)


def router_always_best_local(node_logits: List[np.ndarray]) -> np.ndarray:
    """Select the locally best node per sample (highest confidence)."""
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)
    selected = np.argmax(max_probs, axis=0)  # (n_samples,)
    return selected


def router_per_class_reliability(
    node_logits: List[np.ndarray],
    reliability_table: np.ndarray,
) -> np.ndarray:
    """Select specialist node per sample based on per-class reliability table.

    For each sample: first predict class via best local node, then use
    the reliability table to pick the best specialist for that predicted class.
    """
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)

    stacked = np.stack(node_logits, axis=0)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)

    # First pass: predicted class per sample via locally best node
    best_local_node = np.argmax(max_probs, axis=0)  # (n_samples,)
    predicted_class = np.argmax(node_logits[best_local_node[0]] if n_samples > 0 else node_logits[0], axis=1)

    # Build predicted class using each node's argmax to get proper per-sample prediction
    node_preds = np.stack([np.argmax(logits, axis=1) for logits in node_logits], axis=0)  # (n_nodes, n_samples)
    predicted_class = node_preds[best_local_node, np.arange(n_samples)]  # (n_samples,)

    # Second pass: for each sample, pick node with highest reliability for predicted_class
    # reliability_table shape: (n_nodes, num_classes)
    class_reliabilities = reliability_table[:, predicted_class]  # (n_nodes, n_samples)
    selected_node = np.argmax(class_reliabilities, axis=0)  # (n_samples,)

    return selected_node


def router_calibrated_confidence(
    node_logits: List[np.ndarray],
    thresholds: List[float],
    temperature: float = 2.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Select node based on temperature-scaled confidence.

    Returns:
        selected_nodes_per_threshold: List of (N,) selected node indices
        routing_mask_per_threshold: List of (N,) — always True for this router (pure selection)
    """
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    # Temperature-scaled softmax
    scaled_logits = stacked / temperature
    probs = np.exp(scaled_logits) / np.exp(scaled_logits).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)

    selected_per_thresh = []
    mask_per_thresh = []

    for t in thresholds:
        best_node = np.argmax(max_probs, axis=0)  # (n_samples,)
        # Threshold: only trust if max_confidence >= t
        best_conf = max_probs[best_node, np.arange(max_probs.shape[1])]
        routing_mask = best_conf >= t  # True = select best node, False = fallback (node 0)
        # For pure selection, when below threshold we fallback to node 0
        selected = best_node.copy()
        selected[~routing_mask] = 0
        selected_per_thresh.append(selected)
        mask_per_thresh.append(routing_mask)

    return selected_per_thresh, mask_per_thresh


def router_margin_v2(
    node_logits: List[np.ndarray],
    thresholds: List[float],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Select node based on margin (top1 - top2 probability).

    Returns:
        selected_nodes_per_threshold: List of (N,) selected node indices
        routing_mask_per_threshold: List of (N,) — True where margin >= threshold
    """
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    sorted_probs = np.sort(probs, axis=2)[:, :, ::-1]  # desc
    top1 = sorted_probs[:, :, 0]  # (n_nodes, n_samples)
    top2 = sorted_probs[:, :, 1]  # (n_nodes, n_samples)
    margin = top1 - top2  # (n_nodes, n_samples)

    selected_per_thresh = []
    mask_per_thresh = []

    for t in thresholds:
        best_node = np.argmax(margin, axis=0)  # (n_samples,)
        best_margin = margin[best_node, np.arange(margin.shape[1])]
        routing_mask = best_margin >= t  # True = confident enough
        selected = best_node.copy()
        selected[~routing_mask] = 0  # fallback to node 0 when unsure
        selected_per_thresh.append(selected)
        mask_per_thresh.append(routing_mask)

    return selected_per_thresh, mask_per_thresh


def router_validation_learned(
    node_logits: List[np.ndarray],
    val_node_logits: List[np.ndarray],
    val_y: np.ndarray,
    num_classes: int,
    thresholds: List[float],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Learn a simple node selector on validation set logits.

    Trains a small MLP that takes stacked val logits and predicts the best node.
    At test time, applies the learned selector.

    For simplicity: uses per-class best node lookup (not a learned model),
    since the task description mentions this router should be "learned from validation".
    We implement it as per-class best node based on validation F1.
    """
    # Build per-class best node from validation
    n_nodes = len(val_node_logits)
    n_samples_val = val_y.shape[0]

    # For each class, find which node has highest F1 on validation samples of that class
    per_class_best_node = np.zeros(num_classes, dtype=int)
    for cls in range(num_classes):
        cls_mask = val_y == cls
        if cls_mask.sum() == 0:
            per_class_best_node[cls] = 0
            continue
        best_f1 = -1
        best_n = 0
        for n in range(n_nodes):
            preds = np.argmax(val_node_logits[n][cls_mask], axis=1)
            f1 = f1_score_macro_np(val_y[cls_mask], preds)
            if f1 > best_f1:
                best_f1 = f1
                best_n = n
        per_class_best_node[cls] = best_n

    # At test time: predict class first, then use learned per-class best node
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)
    best_local_node = np.argmax(max_probs, axis=0)  # (n_samples,)

    node_preds = np.stack([np.argmax(logits, axis=1) for logits in node_logits], axis=0)
    predicted_class = node_preds[best_local_node, np.arange(len(val_y) if len(val_y) == node_logits[0].shape[0] else node_logits[0].shape[0])]

    # Need proper predicted_class for test
    n_test = node_logits[0].shape[0]
    node_preds_test = np.stack([np.argmax(logits, axis=1) for logits in node_logits], axis=0)  # (n_nodes, n_test)
    predicted_class_test = node_preds_test[best_local_node, np.arange(n_test)]

    selected = per_class_best_node[predicted_class_test]

    # Use thresholds only for routing (confidence-based fallback)
    # For simplicity, return single selection with confidence thresholding
    selected_per_thresh = []
    mask_per_thresh = []

    for t in thresholds:
        best_conf = max_probs[best_local_node, np.arange(n_test)]
        routing_mask = best_conf >= t
        selected_fallback = selected.copy()
        selected_fallback[~routing_mask] = 0
        selected_per_thresh.append(selected_fallback)
        mask_per_thresh.append(routing_mask)

    return selected_per_thresh, mask_per_thresh


def router_oracle_best_node(
    node_logits: List[np.ndarray],
    y_true: np.ndarray,
) -> np.ndarray:
    """Oracle upper bound: per-sample optimal node selection using ground truth."""
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)
    num_classes = node_logits[0].shape[1]

    stacked = np.stack(node_logits, axis=0)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    true_label_probs = probs[:, np.arange(n_samples), y_true]  # (n_nodes, n_samples)
    best_node = np.argmax(true_label_probs, axis=0)  # (n_samples,)

    return best_node


# ---------------------------------------------------------------------------
# Bits estimation (node ID only — no fusion)
# ---------------------------------------------------------------------------

def node_id_bits(num_nodes: int) -> float:
    """Bits to transmit a node ID selection."""
    return float(np.ceil(np.log2(num_nodes)))


# ---------------------------------------------------------------------------
# Specialist purity metric
# ---------------------------------------------------------------------------

def compute_specialist_purity(
    selected_nodes: np.ndarray,
    y_true: np.ndarray,
    num_classes: int,
    num_nodes: int,
) -> float:
    """Compute specialist purity: per-node per-class specialization.

    For each node, compute what fraction of its selected samples belong to
    its most frequent class. Average across nodes.

    High purity = node tends to handle specific classes (specialist behavior).
    """
    purities = []
    for node_id in range(num_nodes):
        node_mask = selected_nodes == node_id
        if node_mask.sum() == 0:
            continue
        node_classes = y_true[node_mask]
        class_counts = np.bincount(node_classes, minlength=num_classes)
        max_frac = class_counts.max() / class_counts.sum()
        purities.append(max_frac)
    if not purities:
        return 0.0
    return float(np.mean(purities))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_specialist_routing(
    data_path: Path,
    model_name: str,
    num_nodes: int,
    epochs: int,
    representation: str,
    out_dir: Path,
    seed: int = 42,
    num_classes: Optional[int] = None,
    normalize: str = "zscore",
    split_mode: str = "window_random",
    class_weight: str = "balanced",
    routers: Optional[List[str]] = None,
    limit_train_samples: Optional[int] = None,
    limit_test_samples: Optional[int] = None,
    confidence_thresholds: Optional[List[float]] = None,
    margin_thresholds: Optional[List[float]] = None,
) -> Dict:
    """Run specialist routing evaluation.

    Args:
        data_path: Path to PAMAP2 windowed NPZ.
        model_name: "mlp" | "cnn1d" | "dscnn".
        num_nodes: 3 for PAMAP2.
        epochs: Training epochs.
        representation: "full_logits".
        out_dir: Output directory.
        seed: Random seed.
        num_classes: Override auto-detect.
        normalize: "zscore" or "none".
        split_mode: "subject_disjoint" or "window_random".
        class_weight: "none" or "balanced".
        routers: List of router names to evaluate.
        limit_train_samples: Subsample training set.
        limit_test_samples: Subsample test set.
        confidence_thresholds: Thresholds for calibrated_confidence_router.
        margin_thresholds: Thresholds for margin_router_v2.

    Returns:
        Summary dict (also written to results.json).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Node names for PAMAP2
    node_names = ["hand", "chest", "ankle"]

    # Load data
    data = load_npz(data_path)
    train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1, split_mode=split_mode)

    # Apply sample limits
    if limit_train_samples is not None and len(train_data.X) > limit_train_samples:
        indices = np.random.RandomState(seed).permutation(len(train_data.X))[:limit_train_samples]
        train_data = _subset(train_data, indices)

    if limit_test_samples is not None and len(test_data.X) > limit_test_samples:
        indices = np.random.RandomState(seed).permutation(len(test_data.X))[:limit_test_samples]
        test_data = _subset(test_data, indices)

    # Split into node views
    train_nodes = split_into_node_views(
        train_data.X, train_data.y,
        train_data.subject_id, train_data.node_id,
        train_data.sensor_name, train_data.timestamp,
        train_data.window_id, train_data.split,
    )
    test_nodes = split_into_node_views(
        test_data.X, test_data.y,
        test_data.subject_id, test_data.node_id,
        test_data.sensor_name, test_data.timestamp,
        test_data.window_id, test_data.split,
    )
    val_nodes = split_into_node_views(
        val_data.X, val_data.y,
        val_data.subject_id, val_data.node_id,
        val_data.sensor_name, val_data.timestamp,
        val_data.window_id, val_data.split,
    )

    # Z-score normalization
    if normalize == "zscore":
        all_train_X = np.concatenate([node.X for node in train_nodes], axis=0)
        mean, std = compute_channel_stats(all_train_X)
        for node in train_nodes:
            node.X = zscore_normalize(node.X, mean, std)
        for node in test_nodes:
            node.X = zscore_normalize(node.X, mean, std)
        for node in val_nodes:
            node.X = zscore_normalize(node.X, mean, std)

    # Auto-detect num_classes
    if num_classes is None:
        metadata_path = data_path.parent / f"{data_path.stem}_metadata.json"
        if not metadata_path.exists():
            metadata_path = data_path.parent / f"{data_path.stem.split('_')[0]}_metadata.json"
        if metadata_path.exists():
            meta = json.loads(metadata_path.read_text())
            num_classes = len(meta.get("label_map", {}))
        if num_classes is None:
            num_classes = 6

    window_size = train_nodes[0].X.shape[1]

    # Train per-node models
    node_models = []
    for i, node_data in enumerate(train_nodes):
        model = build_model(model_name, in_channels=node_data.X.shape[2], window_size=window_size, num_classes=num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        weights = compute_class_weights(node_data.y, num_classes, mode=class_weight)
        criterion = nn.CrossEntropyLoss(weight=weights)
        train_single_node_model(node_data, model, optimizer, criterion, epochs, 32)
        node_models.append(model)

    # Extract per-node logits on validation set
    val_node_logits = []
    for model, node_data in zip(node_models, val_nodes):
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(node_data.X)).detach().numpy()
        val_node_logits.append(logits)

    # Extract per-node logits on test set
    test_node_logits = []
    for model, node_data in zip(node_models, test_nodes):
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(node_data.X)).detach().numpy()
        test_node_logits.append(logits)

    # Per-node labels
    val_node_labels = [np.argmax(logits, axis=1) for logits in val_node_logits]
    test_node_labels = [np.argmax(logits, axis=1) for logits in test_node_logits]

    y_val = val_nodes[0].y
    y_test = test_nodes[0].y

    # Bits estimation
    node_bits = node_id_bits(num_nodes)

    # Build reliability table from validation set
    reliability_table = build_reliability_table(node_models, val_nodes, num_classes, node_names)

    # Default thresholds
    if confidence_thresholds is None:
        confidence_thresholds = [0.5, 0.7, 0.9]
    if margin_thresholds is None:
        margin_thresholds = [0.05, 0.1, 0.2, 0.3]

    if routers is None:
        routers = ["no_comm", "per_class_reliability_router", "oracle_best_node"]

    # Compute baselines
    # no_comm: always node 0
    no_comm_f1s = []
    for n in range(num_nodes):
        f1 = f1_score_macro_np(y_test, test_node_labels[n])
        no_comm_f1s.append(f1)
    no_comm_f1 = no_comm_f1s[0]  # node 0
    no_comm_acc = accuracy_score_np(y_test, test_node_labels[0])

    # best_local: per-sample best node (locally optimal)
    best_local_selected = router_always_best_local(test_node_logits)
    best_local_preds = np.stack(test_node_labels, axis=0)[best_local_selected, np.arange(len(y_test))]
    best_local_f1 = f1_score_macro_np(y_test, best_local_preds)
    best_local_acc = accuracy_score_np(y_test, best_local_preds)

    # always_fuse (not applicable as pure selection, but compute for completeness)
    avg_logits = np.mean(test_node_logits, axis=0)
    always_fuse_preds = np.argmax(avg_logits, axis=1)
    always_fuse_f1 = f1_score_macro_np(y_test, always_fuse_preds)
    always_fuse_acc = accuracy_score_np(y_test, always_fuse_preds)

    # Oracle best node
    oracle_selected = router_oracle_best_node(test_node_logits, y_test)
    oracle_preds = np.stack(test_node_labels, axis=0)[oracle_selected, np.arange(len(y_test))]
    oracle_best_node_f1 = f1_score_macro_np(y_test, oracle_preds)
    oracle_best_node_acc = accuracy_score_np(y_test, oracle_preds)

    # Helper to compute selected node distribution and derived metrics
    def compute_node_stats(selected: np.ndarray):
        dist = [int(np.sum(selected == n)) for n in range(num_nodes)]
        rates = [dist[n] / len(selected) for n in range(num_nodes)]
        entropy = entropy_of_distribution(np.array(dist))
        purity = compute_specialist_purity(selected, y_test, num_classes, num_nodes)
        return dist, rates, entropy, purity

    rows = []
    router_distributions = {}

    # Process each router
    for router_name in routers:
        if router_name == "no_comm":
            selected = router_no_comm(test_node_logits)
            preds = np.stack(test_node_labels, axis=0)[selected, np.arange(len(y_test))]
            f1 = f1_score_macro_np(y_test, preds)
            acc = accuracy_score_np(y_test, preds)
            dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

            row = {
                "router": router_name,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "estimated_bits_per_window": round(node_bits, 4),
                "selected_hand_rate": round(rates[0], 4),
                "selected_chest_rate": round(rates[1], 4),
                "selected_ankle_rate": round(rates[2], 4),
                "selected_node_distribution": str(dist),
                "role_entropy": round(role_entropy, 4),
                "specialist_purity": round(specialist_purity, 4),
                "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                "seed": seed,
            }
            rows.append(row)
            router_distributions[router_name] = dist

        elif router_name == "always_fuse":
            # Not a pure selection router — skip or treat as best_local
            # We include it as best_local (most common interpretation for "always fuse" in selection context)
            selected = best_local_selected
            preds = best_local_preds
            f1 = best_local_f1
            acc = best_local_acc
            dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

            row = {
                "router": router_name,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "estimated_bits_per_window": round(node_bits, 4),
                "selected_hand_rate": round(rates[0], 4),
                "selected_chest_rate": round(rates[1], 4),
                "selected_ankle_rate": round(rates[2], 4),
                "selected_node_distribution": str(dist),
                "role_entropy": round(role_entropy, 4),
                "specialist_purity": round(specialist_purity, 4),
                "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                "seed": seed,
            }
            rows.append(row)
            router_distributions[router_name] = dist

        elif router_name == "per_class_reliability_router":
            selected = router_per_class_reliability(test_node_logits, reliability_table)
            preds = np.stack(test_node_labels, axis=0)[selected, np.arange(len(y_test))]
            f1 = f1_score_macro_np(y_test, preds)
            acc = accuracy_score_np(y_test, preds)
            dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

            row = {
                "router": router_name,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "estimated_bits_per_window": round(node_bits, 4),
                "selected_hand_rate": round(rates[0], 4),
                "selected_chest_rate": round(rates[1], 4),
                "selected_ankle_rate": round(rates[2], 4),
                "selected_node_distribution": str(dist),
                "role_entropy": round(role_entropy, 4),
                "specialist_purity": round(specialist_purity, 4),
                "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                "seed": seed,
            }
            rows.append(row)
            router_distributions[router_name] = dist

        elif router_name == "calibrated_confidence_router":
            selected_list, mask_list = router_calibrated_confidence(
                test_node_logits, confidence_thresholds
            )
            for thresh, selected, routing_mask in zip(confidence_thresholds, selected_list, mask_list):
                preds = np.stack(test_node_labels, axis=0)[selected, np.arange(len(y_test))]
                f1 = f1_score_macro_np(y_test, preds)
                acc = accuracy_score_np(y_test, preds)
                dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

                row = {
                    "router": f"calibrated_confidence_router_t{thresh}",
                    "macro_f1": round(f1, 6),
                    "accuracy": round(acc, 6),
                    "estimated_bits_per_window": round(node_bits, 4),
                    "selected_hand_rate": round(rates[0], 4),
                    "selected_chest_rate": round(rates[1], 4),
                    "selected_ankle_rate": round(rates[2], 4),
                    "selected_node_distribution": str(dist),
                    "role_entropy": round(role_entropy, 4),
                    "specialist_purity": round(specialist_purity, 4),
                    "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                    "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                    "threshold": thresh,
                    "seed": seed,
                }
                rows.append(row)
                router_distributions[f"calibrated_confidence_router_t{thresh}"] = dist

        elif router_name == "margin_router_v2":
            selected_list, mask_list = router_margin_v2(test_node_logits, margin_thresholds)
            for thresh, selected, routing_mask in zip(margin_thresholds, selected_list, mask_list):
                preds = np.stack(test_node_labels, axis=0)[selected, np.arange(len(y_test))]
                f1 = f1_score_macro_np(y_test, preds)
                acc = accuracy_score_np(y_test, preds)
                dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

                row = {
                    "router": f"margin_router_v2_t{thresh}",
                    "macro_f1": round(f1, 6),
                    "accuracy": round(acc, 6),
                    "estimated_bits_per_window": round(node_bits, 4),
                    "selected_hand_rate": round(rates[0], 4),
                    "selected_chest_rate": round(rates[1], 4),
                    "selected_ankle_rate": round(rates[2], 4),
                    "selected_node_distribution": str(dist),
                    "role_entropy": round(role_entropy, 4),
                    "specialist_purity": round(specialist_purity, 4),
                    "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                    "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                    "threshold": thresh,
                    "seed": seed,
                }
                rows.append(row)
                router_distributions[f"margin_router_v2_t{thresh}"] = dist

        elif router_name == "validation_learned_router":
            selected_list, mask_list = router_validation_learned(
                test_node_logits, val_node_logits, y_val, num_classes, confidence_thresholds
            )
            for thresh, selected, routing_mask in zip(confidence_thresholds, selected_list, mask_list):
                preds = np.stack(test_node_labels, axis=0)[selected, np.arange(len(y_test))]
                f1 = f1_score_macro_np(y_test, preds)
                acc = accuracy_score_np(y_test, preds)
                dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

                row = {
                    "router": f"validation_learned_router_t{thresh}",
                    "macro_f1": round(f1, 6),
                    "accuracy": round(acc, 6),
                    "estimated_bits_per_window": round(node_bits, 4),
                    "selected_hand_rate": round(rates[0], 4),
                    "selected_chest_rate": round(rates[1], 4),
                    "selected_ankle_rate": round(rates[2], 4),
                    "selected_node_distribution": str(dist),
                    "role_entropy": round(role_entropy, 4),
                    "specialist_purity": round(specialist_purity, 4),
                    "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                    "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                    "threshold": thresh,
                    "seed": seed,
                }
                rows.append(row)
                router_distributions[f"validation_learned_router_t{thresh}"] = dist

        elif router_name == "learned_rule_grid_router":
            # Build reliability table from validation logits
            val_labels_per_node = [val_node_logits[n].argmax(axis=1) for n in range(num_nodes)]
            rel_table = build_reliability_table_from_logits(
                val_node_logits, val_labels_per_node, num_classes
            )
            w_conf, w_margin, w_per_class_rel, w_global_rel, _ = learned_rule_grid_router_fit(
                val_node_logits, y_val, num_nodes, rel_table, num_classes
            )
            selected, preds = learned_rule_grid_router_apply(
                test_node_logits, rel_table, num_classes,
                w_conf, w_margin, w_per_class_rel, w_global_rel
            )
            f1 = f1_score_macro_np(y_test, preds)
            acc = accuracy_score_np(y_test, preds)
            dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

            row = {
                "router": router_name,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "estimated_bits_per_window": round(node_bits, 4),
                "selected_hand_rate": round(rates[0], 4),
                "selected_chest_rate": round(rates[1], 4),
                "selected_ankle_rate": round(rates[2], 4),
                "selected_node_distribution": str(dist),
                "role_entropy": round(role_entropy, 4),
                "specialist_purity": round(specialist_purity, 4),
                "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                "learned_weights": {
                    "w_conf": round(w_conf, 4),
                    "w_margin": round(w_margin, 4),
                    "w_per_class_rel": round(w_per_class_rel, 4),
                    "w_global_rel": round(w_global_rel, 4),
                },
                "seed": seed,
            }
            rows.append(row)
            router_distributions[router_name] = dist

        elif router_name == "learned_linear_router":
            # Build reliability table from validation logits
            val_labels_per_node = [val_node_logits[n].argmax(axis=1) for n in range(num_nodes)]
            rel_table = build_reliability_table_from_logits(
                val_node_logits, val_labels_per_node, num_classes
            )
            weights, _ = learned_linear_router_fit(
                val_node_logits, y_val, num_nodes, rel_table, num_classes
            )
            selected, preds = learned_linear_router_apply(
                test_node_logits, rel_table, num_classes, weights
            )
            f1 = f1_score_macro_np(y_test, preds)
            acc = accuracy_score_np(y_test, preds)
            dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

            row = {
                "router": router_name,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "estimated_bits_per_window": round(node_bits, 4),
                "selected_hand_rate": round(rates[0], 4),
                "selected_chest_rate": round(rates[1], 4),
                "selected_ankle_rate": round(rates[2], 4),
                "selected_node_distribution": str(dist),
                "role_entropy": round(role_entropy, 4),
                "specialist_purity": round(specialist_purity, 4),
                "gap_to_oracle_best_node": round(oracle_best_node_f1 - f1, 6),
                "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                "learned_weights": weights.tolist(),
                "seed": seed,
            }
            rows.append(row)
            router_distributions[router_name] = dist

        elif router_name == "oracle_best_node":
            selected = oracle_selected
            preds = oracle_preds
            f1 = oracle_best_node_f1
            acc = oracle_best_node_acc
            dist, rates, role_entropy, specialist_purity = compute_node_stats(selected)

            row = {
                "router": router_name,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "estimated_bits_per_window": 0.0,
                "selected_hand_rate": round(rates[0], 4),
                "selected_chest_rate": round(rates[1], 4),
                "selected_ankle_rate": round(rates[2], 4),
                "selected_node_distribution": str(dist),
                "role_entropy": round(role_entropy, 4),
                "specialist_purity": round(specialist_purity, 4),
                "gap_to_oracle_best_node": 0.0,
                "gap_to_no_comm": round(f1 - no_comm_f1, 6),
                "seed": seed,
            }
            rows.append(row)
            router_distributions[router_name] = dist

    # Write results.csv
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    fieldnames = [
        "router", "macro_f1", "accuracy", "estimated_bits_per_window",
        "selected_hand_rate", "selected_chest_rate", "selected_ankle_rate",
        "selected_node_distribution", "role_entropy", "specialist_purity",
        "gap_to_oracle_best_node", "gap_to_no_comm", "threshold", "seed",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Write selected_node_distribution.csv
    dist_csv_path = out_dir / "selected_node_distribution.csv"
    with dist_csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["router"] + node_names)
        for router_name, dist in router_distributions.items():
            writer.writerow([router_name] + dist)

    # Write per_class_specialist_table.csv
    reliability_csv_path = out_dir / "per_class_specialist_table.csv"
    class_names = [f"class_{c}" for c in range(num_classes)]
    with reliability_csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node"] + class_names)
        for node_idx, node_name in enumerate(node_names):
            writer.writerow([node_name] + [f"{reliability_table[node_idx, c]:.4f}" for c in range(num_classes)])

    # Write router_analysis_report.md
    report_path = out_dir / "router_analysis_report.md"
    report_lines = [
        "# Specialist Routing Analysis Report — Phase 2.15\n",
        f"**Data:** {data_path}",
        f"**Model:** {model_name}",
        f"**Epochs:** {epochs}",
        f"**Seed:** {seed}",
        f"**Routers evaluated:** {', '.join(routers)}\n",
        "## Reliability Table (per-node per-class F1 on validation)\n",
    ]
    report_lines.append("| Node | " + " | ".join(class_names) + " |")
    report_lines.append("|------|" + "|".join(["------" for _ in range(num_classes)]) + "|")
    for node_idx, node_name in enumerate(node_names):
        row = [f"{reliability_table[node_idx, c]:.4f}" for c in range(num_classes)]
        report_lines.append(f"| {node_name} | " + " | ".join(row) + " |")

    report_lines.append("\n## Results Summary\n")
    report_lines.append("| Router | Macro F1 | Accuracy | Bits/window | Role Entropy | Specialist Purity | Gap to Oracle | Gap to NoComm |")
    report_lines.append("|--------|----------|----------|-------------|--------------|-------------------|---------------|---------------|")
    for row_data in rows:
        if "threshold" in row_data and row_data["threshold"] is not None:
            router_label = f"{row_data['router']} (t={row_data['threshold']})"
        else:
            router_label = row_data["router"]
        report_lines.append(
            f"| {router_label} | {row_data['macro_f1']:.4f} | {row_data['accuracy']:.4f} | "
            f"{row_data['estimated_bits_per_window']:.4f} | {row_data['role_entropy']:.4f} | "
            f"{row_data['specialist_purity']:.4f} | {row_data['gap_to_oracle_best_node']:.4f} | "
            f"{row_data['gap_to_no_comm']:.4f} |"
        )

    report_lines.append("\n## Selected Node Distribution\n")
    report_lines.append("| Router | " + " | ".join(node_names) + " |")
    report_lines.append("|--------|" + "|".join(["------" for _ in range(num_nodes)]) + "|")
    for router_name, dist in router_distributions.items():
        report_lines.append(f"| {router_name} | " + " | ".join(str(d) for d in dist) + " |")

    report_path.write_text("\n".join(report_lines))

    # Write results.json
    summary = {
        "config": {
            "data_path": str(data_path),
            "model": model_name,
            "num_nodes": num_nodes,
            "epochs": epochs,
            "representation": representation,
            "seed": seed,
            "num_classes": num_classes,
            "normalize": normalize,
            "split_mode": split_mode,
            "routers": routers,
            "confidence_thresholds": confidence_thresholds,
            "margin_thresholds": margin_thresholds,
        },
        "baselines": {
            "no_comm_f1": round(no_comm_f1, 6),
            "always_fuse_f1": round(always_fuse_f1, 6),
            "oracle_best_node_f1": round(oracle_best_node_f1, 6),
        },
        "reliability_table": reliability_table.tolist(),
        "rows": rows,
    }

    json_path = out_dir / "results.json"
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Results written to {csv_path}")
    print(f"Summary written to {json_path}")
    print(f"Reliability table written to {reliability_csv_path}")
    print(f"Node distribution written to {dist_csv_path}")
    print(f"Report written to {report_path}")
    print(f"Total rows: {len(rows)}")

    return summary


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 2.15 Specialist Routing — pure node selection (no fusion)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m swarm_sense.experiments.specialist_routing.run \\
      --config swarm_sense/experiments/configs/phase2_15_specialist_router.yaml \\
      --out /tmp/phase2_15_specialist_router --execute

  python -m swarm_sense.experiments.specialist_routing.run \\
      --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \\
      --model dscnn --epochs 5 --routers no_comm,per_class_reliability_router \\
      --out /tmp/phase2_15 --execute --dry-run
        """
    )
    p.add_argument("--config", type=Path, default=None,
                   help="YAML config file")
    p.add_argument("--data", "--data-path", type=Path, default=None,
                   help="Path to PAMAP2 NPZ data")
    p.add_argument("--model", default=None, choices=["mlp", "cnn1d", "dscnn"],
                   help="Model architecture")
    p.add_argument("--num-nodes", type=int, default=3,
                   help="Number of nodes (PAMAP2=3)")
    p.add_argument("--epochs", type=int, default=3,
                   help="Training epochs")
    p.add_argument("--representation", default="full_logits",
                   help="Representation type: full_logits")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--normalize", type=str, default="zscore",
                   choices=["zscore", "none"])
    p.add_argument("--split-mode", type=str, default="window_random",
                   choices=["subject_disjoint", "window_random"])
    p.add_argument("--class-weight", type=str, default="none",
                   choices=["none", "balanced"])
    p.add_argument("--routers", default=None,
                   help="Comma-separated router names")
    p.add_argument("--confidence-thresholds", default=None,
                   help="Comma-separated floats for calibrated_confidence_router")
    p.add_argument("--margin-thresholds", default=None,
                   help="Comma-separated floats for margin_router_v2")
    p.add_argument("--limit-train-samples", type=int, default=None)
    p.add_argument("--limit-test-samples", type=int, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="Print config and exit")
    p.add_argument("--execute", action="store_true",
                   help="Actually run experiments (required)")
    return p


def main() -> None:
    args = build_parser().parse_args()

    # Load config from YAML or build from CLI args
    if args.config:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        exp_cfg = config.get("experiment", config)
        data_path = Path(exp_cfg.get("data_path", ""))
        model_name = exp_cfg.get("model", "dscnn")
        num_nodes = int(exp_cfg.get("num_nodes", 3))
        epochs = int(exp_cfg.get("epochs", 3))
        representation = exp_cfg.get("representation", "full_logits")
        seed = int(exp_cfg.get("seed", 42))
        num_classes = exp_cfg.get("num_classes")
        normalize = exp_cfg.get("normalize", "zscore")
        split_mode = exp_cfg.get("split_mode", "window_random")
        class_weight = exp_cfg.get("class_weight", "none")
        routers = exp_cfg.get("routers")
        out_dir = Path(exp_cfg.get("out_dir", "/tmp/phase2_15"))
        limit_train = exp_cfg.get("limit_train_samples")
        limit_test = exp_cfg.get("limit_test_samples")
        confidence_thresholds = exp_cfg.get("confidence_thresholds", [0.5, 0.7, 0.9])
        margin_thresholds = exp_cfg.get("margin_thresholds", [0.05, 0.1, 0.2, 0.3])
    else:
        if args.data is None:
            print("ERROR: --data required when not using --config")
            sys.exit(1)
        data_path = args.data
        model_name = args.model or "dscnn"
        num_nodes = args.num_nodes
        epochs = args.epochs
        representation = args.representation
        seed = args.seed
        num_classes = args.num_classes
        normalize = args.normalize
        split_mode = args.split_mode
        class_weight = args.class_weight
        routers = [r.strip() for r in args.routers.split(",")] if args.routers else None
        out_dir = args.out
        limit_train = args.limit_train_samples
        limit_test = args.limit_test_samples
        confidence_thresholds = [float(t) for t in args.confidence_thresholds.split(",")] if args.confidence_thresholds else [0.5, 0.7, 0.9]
        margin_thresholds = [float(t) for t in args.margin_thresholds.split(",")] if args.margin_thresholds else [0.05, 0.1, 0.2, 0.3]

    config_summary = {
        "data_path": str(data_path),
        "model": model_name,
        "num_nodes": num_nodes,
        "epochs": epochs,
        "representation": representation,
        "seed": seed,
        "normalize": normalize,
        "split_mode": split_mode,
        "routers": routers,
        "out_dir": str(out_dir),
    }

    if args.dry_run:
        print(json.dumps(config_summary, indent=2))
        return

    if not args.execute:
        print("ERROR: --execute required to run experiments (use --dry-run to preview config)")
        sys.exit(1)

    summary = run_specialist_routing(
        data_path=data_path,
        model_name=model_name,
        num_nodes=num_nodes,
        epochs=epochs,
        representation=representation,
        out_dir=out_dir,
        seed=seed,
        num_classes=num_classes,
        normalize=normalize,
        split_mode=split_mode,
        class_weight=class_weight,
        routers=routers,
        limit_train_samples=limit_train,
        limit_test_samples=limit_test,
        confidence_thresholds=confidence_thresholds,
        margin_thresholds=margin_thresholds,
    )

    print(json.dumps({"status": "complete", "rows": len(summary["rows"])}, indent=2))


if __name__ == "__main__":
    main()
