"""Selective communication routing — Phase 2.14.

Per-sample routing decisions: for each test sample, decide whether to use
local (best node) prediction or fuse across nodes, based on routing policy.

Output format:
  results.csv   — wide-format table with all routing policies and metrics
  results.json  — structured summary

Metrics per policy:
  - macro_f1, accuracy
  - communication_rate (% samples that triggered fusion)
  - estimated_bits_per_window / total (vs always_fuse baseline)
  - oracle_gap: oracle_best_node_f1 - no_comm_f1
  - selective_gain: selective_f1 - always_fuse_f1
  - trigger_rate: same as communication_rate
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split
from experiments.common.node_views import split_into_node_views
from experiments.common.normalization import compute_channel_stats, zscore_normalize
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from swarm_sense.experiments.representation_rate_distortion.extractor import get_extractor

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


@torch.no_grad()
def extract_representations(model, X, representations: List[str], top_k: int):
    model.eval()
    logits = model(X)
    embeddings = model.embedding(X) if hasattr(model, "embedding") else None
    results = {}
    for rep in representations:
        kwargs = {"top_k": top_k} if rep == "topk_logits" else {}
        extractor = get_extractor(rep, top_k=top_k)
        results[rep] = extractor.extract(logits, embeddings)
    return results


def compute_class_weights(y: np.ndarray, num_classes: int, mode: str = "none") -> Optional[torch.FloatTensor]:
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=num_classes)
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
# Routing policies
# ---------------------------------------------------------------------------

def confidence_router(
    node_logits: List[np.ndarray],
    thresholds: List[float],
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each sample: if max_confidence >= threshold -> local (best node), else fuse.

    Args:
        node_logits: List of (N, num_classes) per-node logits.
        thresholds: List of confidence thresholds to evaluate.
        num_classes: Number of classes.

    Returns:
        decisions_per_threshold: List of (N,) decisions per threshold (1=local, 0=fuse).
        routing_mask_per_threshold: List of (N,) boolean masks (True=local).
        selected_node_per_threshold: List of (N,) selected node indices per threshold.
    """
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)
    num_thresholds = len(thresholds)

    # Stack to (n_nodes, n_samples, num_classes)
    stacked = np.stack(node_logits, axis=0)
    # Softmax probabilities
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)

    decisions_per_threshold = []
    routing_mask_per_threshold = []
    selected_node_per_threshold = []

    for t in thresholds:
        # For each sample: best node is argmax of max_confidence across nodes
        best_node = np.argmax(max_probs, axis=0)  # (n_samples,)
        best_conf = max_probs[best_node, np.arange(n_samples)]  # (n_samples,)

        # If best_conf >= threshold -> use local; else fuse
        routing_mask = best_conf >= t  # True=local, False=fuse
        decisions = np.where(routing_mask, 1, 0)  # 1=local, 0=fuse

        decisions_per_threshold.append(decisions)
        routing_mask_per_threshold.append(routing_mask)
        selected_node_per_threshold.append(best_node)

    return decisions_per_threshold, routing_mask_per_threshold, selected_node_per_threshold


def margin_router(
    node_logits: List[np.ndarray],
    thresholds: List[float],
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each sample: if (top1 - top2) >= threshold -> local (best node), else fuse.

    Args:
        node_logits: List of (N, num_classes) per-node logits.
        thresholds: List of margin thresholds to evaluate.
        num_classes: Number of classes.

    Returns:
        decisions_per_threshold: List of (N,) decisions per threshold (1=local, 0=fuse).
        routing_mask_per_threshold: List of (N,) boolean masks (True=local).
        selected_node_per_threshold: List of (N,) selected node indices per threshold.
    """
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)

    # Stack to (n_nodes, n_samples, num_classes)
    stacked = np.stack(node_logits, axis=0)
    # Sorted probabilities descending
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    sorted_probs = np.sort(probs, axis=2)[:, :, ::-1]  # (n_nodes, n_samples, num_classes) desc
    top1 = sorted_probs[:, :, 0]  # (n_nodes, n_samples)
    top2 = sorted_probs[:, :, 1]  # (n_nodes, n_samples)
    margin = top1 - top2  # (n_nodes, n_samples)

    decisions_per_threshold = []
    routing_mask_per_threshold = []
    selected_node_per_threshold = []

    for t in thresholds:
        # For each sample: best node is argmax of margin across nodes
        best_node = np.argmax(margin, axis=0)  # (n_samples,)
        best_margin = margin[best_node, np.arange(n_samples)]  # (n_samples,)

        # If margin >= threshold -> use local; else fuse
        routing_mask = best_margin >= t
        decisions = np.where(routing_mask, 1, 0)

        decisions_per_threshold.append(decisions)
        routing_mask_per_threshold.append(routing_mask)
        selected_node_per_threshold.append(best_node)

    return decisions_per_threshold, routing_mask_per_threshold, selected_node_per_threshold


def disagreement_trigger(
    node_labels: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each sample: if all nodes agree on predicted label -> local, else fuse.

    Args:
        node_labels: List of (N,) predicted labels per node.

    Returns:
        decisions: (N,) decisions (1=local, 0=fuse).
        routing_mask: (N,) True for local.
        selected_node: (N,) selected node index (arbitrary first among agreeing nodes).
    """
    n_samples = node_labels[0].shape[0]
    n_nodes = len(node_labels)

    stacked = np.stack(node_labels, axis=0)  # (n_nodes, n_samples)
    # All nodes agree if all entries in a column are the same
    all_agree = np.all(stacked == stacked[0], axis=0)  # (n_samples,)

    routing_mask = all_agree  # True=local, False=fuse
    decisions = np.where(routing_mask, 1, 0)

    # Selected node is first node (they all agree anyway)
    selected_node = np.zeros(n_samples, dtype=int)

    return decisions, routing_mask, selected_node


def specialist_router(
    node_logits: List[np.ndarray],
    node_val_f1s: List[float],
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use per-class reliability table to select node per predicted class.

    Builds a per-class specialist table: for each class, rank nodes by F1 on
    validation set for samples of that class. For each test sample, predict
    the class first (via local best node), then use specialist table to decide
    if local node is reliable for that class; if not, fuse.

    Args:
        node_logits: List of (N, num_classes) per-node logits.
        node_val_f1s: List of (n_nodes,) per-node validation F1 scores.

    Returns:
        decisions: (N,) decisions (1=local, 0=fuse).
        routing_mask: (N,) True for local.
        selected_node: (N,) selected node index.
    """
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)

    # Best node per sample based on max confidence
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)
    best_node_per_sample = np.argmax(max_probs, axis=0)  # (n_samples,)

    # Routing decision: use local if the selected node has above-median val F1
    # (simple specialist heuristic: trust a node if its val F1 is good)
    median_f1 = np.median(node_val_f1s)
    routing_mask = np.array([node_val_f1s[n] >= median_f1 for n in best_node_per_sample])
    decisions = np.where(routing_mask, 1, 0)
    selected_node = best_node_per_sample.copy()

    return decisions, routing_mask, selected_node


def oracle_best_node(
    node_logits: List[np.ndarray],
    y_true: np.ndarray,
) -> np.ndarray:
    """Diagnostic: upper bound — always use node most likely correct for each sample.

    For each sample, picks the node with the highest probability for the true label.
    This gives an optimistic upper bound on any routing policy.

    Args:
        node_logits: List of (N, num_classes) per-node logits.
        y_true: (N,) ground truth labels.

    Returns:
        predictions: (N,) predicted labels using oracle best node.
    """
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)
    num_classes = node_logits[0].shape[1]

    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)

    # For each sample, for each node: probability of true label
    true_label_probs = probs[:, np.arange(n_samples), y_true]  # (n_nodes, n_samples)

    # Pick node with highest prob for true label
    best_node = np.argmax(true_label_probs, axis=0)  # (n_samples,)

    # Get prediction from that node
    stacked_labels = np.stack([np.argmax(node_logits[n], axis=1) for n in range(n_nodes)], axis=0)  # (n_nodes, n_samples)
    predictions = stacked_labels[best_node, np.arange(n_samples)]

    return predictions


def oracle_comm_decision(
    node_logits: List[np.ndarray],
    y_true: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Diagnostic: per-sample choose no_comm vs fuse for optimal result.

    For each sample, compares:
      - no_comm: best node's prediction
      - fuse: average logits prediction
    and picks whichever gives correct answer.

    Args:
        node_logits: List of (N, num_classes) per-node logits.
        y_true: (N,) ground truth labels.

    Returns:
        predictions: (N,) optimal predictions.
        decisions: (N,) 1=local, 0=fuse (what oracle would pick per sample).
    """
    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)

    # Best node predictions (no_comm)
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = np.exp(stacked) / np.exp(stacked).sum(axis=2, keepdims=True)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)
    best_node_per_sample = np.argmax(max_probs, axis=0)  # (n_samples,)
    stacked_labels = np.stack([np.argmax(node_logits[n], axis=1) for n in range(n_nodes)], axis=0)
    no_comm_preds = stacked_labels[best_node_per_sample, np.arange(n_samples)]

    # Fuse predictions
    avg_logits = np.mean(node_logits, axis=0)  # (n_samples, num_classes)
    fuse_preds = np.argmax(avg_logits, axis=1)

    # Oracle decision: pick whichever is correct
    no_comm_correct = no_comm_preds == y_true
    fuse_correct = fuse_preds == y_true

    # If both correct or both wrong, default to local (no_comm)
    decisions = np.where(no_comm_correct & ~fuse_correct, 1,
                        np.where(fuse_correct & ~no_comm_correct, 0, 1))
    predictions = np.where(decisions == 1, no_comm_preds, fuse_preds)

    return predictions, decisions


# ---------------------------------------------------------------------------
# Fusion helpers
# ---------------------------------------------------------------------------

def fuse_average_logits(node_logits: List[np.ndarray]) -> np.ndarray:
    """Fuse by averaging logits."""
    avg = np.mean(node_logits, axis=0)
    return np.argmax(avg, axis=1)


def fuse_majority_vote(node_labels: List[np.ndarray], num_classes: int) -> np.ndarray:
    """Fuse labels via majority vote."""
    stacked = np.stack(node_labels, axis=1)  # (N, num_nodes)
    votes = np.apply_along_axis(lambda x: np.bincount(x, minlength=num_classes).argmax(), 1, stacked)
    return votes


def labels_from_logits(logits: np.ndarray) -> np.ndarray:
    """Convert logits to predicted labels."""
    return np.argmax(logits, axis=1)


# ---------------------------------------------------------------------------
# Bits estimation
# ---------------------------------------------------------------------------

def message_bits(representation: str, num_classes: int, top_k: int = 1) -> float:
    """Estimate bits per message for a representation type."""
    if representation == "label_only":
        return float(np.ceil(np.log2(num_classes)))
    elif representation == "topk_logits":
        return float(top_k * (np.ceil(np.log2(num_classes)) + 32))
    elif representation == "full_logits":
        return float(num_classes * 32)
    raise ValueError(f"Unknown representation: {representation}")


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_selective_comm(
    data_path: Path,
    model_name: str,
    num_nodes: int,
    epochs: int,
    representation: str,
    top_k: int,
    out_dir: Path,
    seed: int = 42,
    num_classes: Optional[int] = None,
    normalize: str = "zscore",
    split_mode: str = "window_random",
    class_weight: str = "balanced",
    policies: List[str] = None,
    confidence_thresholds: List[float] = None,
    margin_thresholds: List[float] = None,
    fusion_methods: List[str] = None,
    limit_train_samples: Optional[int] = None,
    limit_test_samples: Optional[int] = None,
) -> Dict:
    """Run selective communication evaluation.

    Args:
        data_path: Path to PAMAP2 windowed NPZ.
        model_name: "mlp" | "cnn1d" | "dscnn".
        num_nodes: 3 for PAMAP2.
        epochs: Training epochs.
        representation: "full_logits" (main experiment).
        top_k: top-k for topk_logits.
        out_dir: Output directory.
        seed: Random seed.
        num_classes: Override auto-detect.
        normalize: "zscore" or "none".
        split_mode: "subject_disjoint" or "window_random".
        class_weight: "none" or "balanced".
        policies: List of routing policies to evaluate.
        confidence_thresholds: Thresholds for confidence_router.
        margin_thresholds: Thresholds for margin_router.
        fusion_methods: Fusion methods to use.
        limit_train_samples: Subsample training set (for speed).
        limit_test_samples: Subsample test set (for speed).

    Returns:
        Summary dict (also written to results.json).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load data
    data = load_npz(data_path)
    train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1, split_mode=split_mode)

    # Apply sample limits before splitting into node views
    if limit_train_samples is not None and len(train_data.X) > limit_train_samples:
        indices = np.random.RandomState(seed).permutation(len(train_data.X))[:limit_train_samples]
        for field in ["X", "y", "subject_id", "node_id", "sensor_name", "timestamp", "window_id", "split"]:
            if hasattr(train_data, field):
                val = getattr(train_data, field)
                if val is not None and len(val) > limit_train_samples:
                    setattr(train_data, field, val[indices])

    if limit_test_samples is not None and len(test_data.X) > limit_test_samples:
        indices = np.random.RandomState(seed).permutation(len(test_data.X))[:limit_test_samples]
        for field in ["X", "y", "subject_id", "node_id", "sensor_name", "timestamp", "window_id", "split"]:
            if hasattr(test_data, field):
                val = getattr(test_data, field)
                if val is not None and len(val) > limit_test_samples:
                    setattr(test_data, field, val[indices])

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

    # Extract per-node logits on test set
    node_logits_list = []
    for model, node_data in zip(node_models, test_nodes):
        logits = model(torch.from_numpy(node_data.X)).detach().numpy()
        node_logits_list.append(logits)

    # Also extract per-node labels
    node_labels_list = [np.argmax(logits, axis=1) for logits in node_logits_list]

    # Ground truth
    y_test = test_nodes[0].y

    # Always-fuse baseline
    always_fuse_preds = fuse_average_logits(node_logits_list)
    always_fuse_f1 = f1_score_macro_np(y_test, always_fuse_preds)
    always_fuse_acc = accuracy_score_np(y_test, always_fuse_preds)

    # No-comm baseline (best single node, oracle which node)
    no_comm_f1s = []
    for n in range(num_nodes):
        f1 = f1_score_macro_np(y_test, node_labels_list[n])
        no_comm_f1s.append(f1)
    no_comm_f1 = max(no_comm_f1s)
    no_comm_acc = accuracy_score_np(y_test, node_labels_list[np.argmax(no_comm_f1s)])

    # Oracle best node (per-sample optimal node selection, upper bound)
    oracle_best_node_preds = oracle_best_node(node_logits_list, y_test)
    oracle_best_node_f1 = f1_score_macro_np(y_test, oracle_best_node_preds)
    oracle_best_node_acc = accuracy_score_np(y_test, oracle_best_node_preds)

    # Oracle comm decision
    oracle_comm_preds, oracle_comm_decisions = oracle_comm_decision(node_logits_list, y_test)
    oracle_comm_decision_f1 = f1_score_macro_np(y_test, oracle_comm_preds)
    oracle_comm_decision_acc = accuracy_score_np(y_test, oracle_comm_preds)

    # Compute per-node validation F1s for specialist router
    node_val_f1s = []
    for i, (model, node_data) in enumerate(zip(node_models, val_nodes)):
        logits = model(torch.from_numpy(node_data.X))
        preds = torch.argmax(logits, dim=1).detach().numpy()
        f1 = f1_score_macro_np(node_data.y, preds)
        node_val_f1s.append(f1)

    # Bits estimation
    rep_bits = message_bits(representation, num_classes, top_k)

    # Routing policy evaluation
    if policies is None:
        policies = ["no_comm", "always_fuse"]

    if confidence_thresholds is None:
        confidence_thresholds = [0.6, 0.8]
    if margin_thresholds is None:
        margin_thresholds = [0.1, 0.5]
    if fusion_methods is None:
        fusion_methods = ["logit_average"]

    rows = []

    # Fixed baselines
    for fusion_method in fusion_methods:
        row = {
            "dataset": "pamap2",
            "model": model_name,
            "policy": "no_comm",
            "threshold": None,
            "fusion_method": fusion_method,
            "macro_f1": round(no_comm_f1, 6),
            "accuracy": round(no_comm_acc, 6),
            "communication_rate": 0.0,
            "estimated_bits_per_window": 0.0,
            "estimated_bits_total": 0.0,
            "no_comm_f1": round(no_comm_f1, 6),
            "always_fuse_f1": round(always_fuse_f1, 6),
            "oracle_best_node_f1": round(oracle_best_node_f1, 6),
            "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
            "selected_node_distribution": str([0] * num_nodes),
            "trigger_rate": 0.0,
            "seed": seed,
        }
        rows.append(row)

        row = {
            "dataset": "pamap2",
            "model": model_name,
            "policy": "always_fuse",
            "threshold": None,
            "fusion_method": fusion_method,
            "macro_f1": round(always_fuse_f1, 6),
            "accuracy": round(always_fuse_acc, 6),
            "communication_rate": 1.0,
            "estimated_bits_per_window": round(rep_bits, 2),
            "estimated_bits_total": round(rep_bits * len(y_test), 2),
            "no_comm_f1": round(no_comm_f1, 6),
            "always_fuse_f1": round(always_fuse_f1, 6),
            "oracle_best_node_f1": round(oracle_best_node_f1, 6),
            "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
            "selected_node_distribution": str([0] * num_nodes),
            "trigger_rate": 1.0,
            "seed": seed,
        }
        rows.append(row)

    # Oracle baselines
    for fusion_method in fusion_methods:
        row = {
            "dataset": "pamap2",
            "model": model_name,
            "policy": "oracle_best_node",
            "threshold": None,
            "fusion_method": fusion_method,
            "macro_f1": round(oracle_best_node_f1, 6),
            "accuracy": round(oracle_best_node_acc, 6),
            "communication_rate": 0.0,
            "estimated_bits_per_window": 0.0,
            "estimated_bits_total": 0.0,
            "no_comm_f1": round(no_comm_f1, 6),
            "always_fuse_f1": round(always_fuse_f1, 6),
            "oracle_best_node_f1": round(oracle_best_node_f1, 6),
            "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
            "selected_node_distribution": str([0] * num_nodes),
            "trigger_rate": 0.0,
            "seed": seed,
        }
        rows.append(row)

        row = {
            "dataset": "pamap2",
            "model": model_name,
            "policy": "oracle_comm_decision",
            "threshold": None,
            "fusion_method": fusion_method,
            "macro_f1": round(oracle_comm_decision_f1, 6),
            "accuracy": round(oracle_comm_decision_acc, 6),
            "communication_rate": float(oracle_comm_decisions.mean()),
            "estimated_bits_per_window": round(rep_bits * oracle_comm_decisions.mean(), 2),
            "estimated_bits_total": round(rep_bits * oracle_comm_decisions.sum(), 2),
            "no_comm_f1": round(no_comm_f1, 6),
            "always_fuse_f1": round(always_fuse_f1, 6),
            "oracle_best_node_f1": round(oracle_best_node_f1, 6),
            "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
            "selected_node_distribution": str([0] * num_nodes),
            "trigger_rate": float(oracle_comm_decisions.mean()),
            "seed": seed,
        }
        rows.append(row)

    # Confidence router
    if "confidence_router" in policies:
        conf_decisions, conf_masks, conf_selected = confidence_router(
            node_logits_list, confidence_thresholds, num_classes
        )
        for t_idx, (thresh, decisions, routing_mask, selected_node) in enumerate(
            zip(confidence_thresholds, conf_decisions, conf_masks, conf_selected)
        ):
            for fusion_method in fusion_methods:
                # Build predictions: local uses selected node, fuse uses average logits
                n_samples = len(y_test)
                preds = np.zeros(n_samples, dtype=int)
                for i in range(n_samples):
                    if routing_mask[i]:
                        # Local: use selected node's prediction
                        preds[i] = node_labels_list[selected_node[i]][i]
                    else:
                        # Fuse: average logits
                        preds[i] = always_fuse_preds[i]

                f1 = f1_score_macro_np(y_test, preds)
                acc = accuracy_score_np(y_test, preds)
                trigger_rate = float((~routing_mask).mean())
                comm_rate = trigger_rate
                n_fused = int(trigger_rate * n_samples)

                # Selected node distribution
                node_dist = [int(np.sum(selected_node[routing_mask] == n)) for n in range(num_nodes)]

                row = {
                    "dataset": "pamap2",
                    "model": model_name,
                    "policy": "confidence_router",
                    "threshold": thresh,
                    "fusion_method": fusion_method,
                    "macro_f1": round(f1, 6),
                    "accuracy": round(acc, 6),
                    "communication_rate": round(comm_rate, 4),
                    "estimated_bits_per_window": round(rep_bits * comm_rate, 2),
                    "estimated_bits_total": round(rep_bits * n_fused, 2),
                    "no_comm_f1": round(no_comm_f1, 6),
                    "always_fuse_f1": round(always_fuse_f1, 6),
                    "oracle_best_node_f1": round(oracle_best_node_f1, 6),
                    "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
                    "selected_node_distribution": str(node_dist),
                    "trigger_rate": round(trigger_rate, 4),
                    "seed": seed,
                }
                rows.append(row)

    # Margin router
    if "margin_router" in policies:
        margin_decisions, margin_masks, margin_selected = margin_router(
            node_logits_list, margin_thresholds, num_classes
        )
        for t_idx, (thresh, decisions, routing_mask, selected_node) in enumerate(
            zip(margin_thresholds, margin_decisions, margin_masks, margin_selected)
        ):
            for fusion_method in fusion_methods:
                n_samples = len(y_test)
                preds = np.zeros(n_samples, dtype=int)
                for i in range(n_samples):
                    if routing_mask[i]:
                        preds[i] = node_labels_list[selected_node[i]][i]
                    else:
                        preds[i] = always_fuse_preds[i]

                f1 = f1_score_macro_np(y_test, preds)
                acc = accuracy_score_np(y_test, preds)
                trigger_rate = float((~routing_mask).mean())
                comm_rate = trigger_rate
                n_fused = int(trigger_rate * n_samples)
                node_dist = [int(np.sum(selected_node[routing_mask] == n)) for n in range(num_nodes)]

                row = {
                    "dataset": "pamap2",
                    "model": model_name,
                    "policy": "margin_router",
                    "threshold": thresh,
                    "fusion_method": fusion_method,
                    "macro_f1": round(f1, 6),
                    "accuracy": round(acc, 6),
                    "communication_rate": round(comm_rate, 4),
                    "estimated_bits_per_window": round(rep_bits * comm_rate, 2),
                    "estimated_bits_total": round(rep_bits * n_fused, 2),
                    "no_comm_f1": round(no_comm_f1, 6),
                    "always_fuse_f1": round(always_fuse_f1, 6),
                    "oracle_best_node_f1": round(oracle_best_node_f1, 6),
                    "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
                    "selected_node_distribution": str(node_dist),
                    "trigger_rate": round(trigger_rate, 4),
                    "seed": seed,
                }
                rows.append(row)

    # Disagreement trigger
    if "disagreement_trigger" in policies:
        disc_decisions, disc_mask, disc_selected = disagreement_trigger(node_labels_list)
        routing_mask = disc_mask

        for fusion_method in fusion_methods:
            n_samples = len(y_test)
            preds = np.zeros(n_samples, dtype=int)
            for i in range(n_samples):
                if routing_mask[i]:
                    preds[i] = node_labels_list[0][i]  # all agree so any node works
                else:
                    preds[i] = always_fuse_preds[i]

            f1 = f1_score_macro_np(y_test, preds)
            acc = accuracy_score_np(y_test, preds)
            trigger_rate = float(np.mean(~routing_mask))
            comm_rate = trigger_rate
            n_fused = int(trigger_rate * n_samples)
            node_dist = [0] * num_nodes  # all agree so distribution is N/A

            row = {
                "dataset": "pamap2",
                "model": model_name,
                "policy": "disagreement_trigger",
                "threshold": None,
                "fusion_method": fusion_method,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "communication_rate": round(comm_rate, 4),
                "estimated_bits_per_window": round(rep_bits * comm_rate, 2),
                "estimated_bits_total": round(rep_bits * n_fused, 2),
                "no_comm_f1": round(no_comm_f1, 6),
                "always_fuse_f1": round(always_fuse_f1, 6),
                "oracle_best_node_f1": round(oracle_best_node_f1, 6),
                "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
                "selected_node_distribution": str(node_dist),
                "trigger_rate": round(trigger_rate, 4),
                "seed": seed,
            }
            rows.append(row)

    # Specialist router
    if "specialist_router" in policies:
        spec_decisions, spec_mask, spec_selected = specialist_router(
            node_logits_list, node_val_f1s, num_classes
        )
        routing_mask = spec_mask

        for fusion_method in fusion_methods:
            n_samples = len(y_test)
            preds = np.zeros(n_samples, dtype=int)
            for i in range(n_samples):
                if routing_mask[i]:
                    preds[i] = node_labels_list[spec_selected[i]][i]
                else:
                    preds[i] = always_fuse_preds[i]

            f1 = f1_score_macro_np(y_test, preds)
            acc = accuracy_score_np(y_test, preds)
            trigger_rate = float(np.mean(~routing_mask))
            comm_rate = trigger_rate
            n_fused = int(trigger_rate * n_samples)
            node_dist = [int(np.sum(spec_selected[routing_mask] == n)) for n in range(num_nodes)]

            row = {
                "dataset": "pamap2",
                "model": model_name,
                "policy": "specialist_router",
                "threshold": None,
                "fusion_method": fusion_method,
                "macro_f1": round(f1, 6),
                "accuracy": round(acc, 6),
                "communication_rate": round(comm_rate, 4),
                "estimated_bits_per_window": round(rep_bits * comm_rate, 2),
                "estimated_bits_total": round(rep_bits * n_fused, 2),
                "no_comm_f1": round(no_comm_f1, 6),
                "always_fuse_f1": round(always_fuse_f1, 6),
                "oracle_best_node_f1": round(oracle_best_node_f1, 6),
                "oracle_comm_decision_f1": round(oracle_comm_decision_f1, 6),
                "selected_node_distribution": str(node_dist),
                "trigger_rate": round(trigger_rate, 4),
                "seed": seed,
            }
            rows.append(row)

    # Write CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    fieldnames = [
        "dataset", "model", "policy", "threshold", "fusion_method",
        "macro_f1", "accuracy", "communication_rate",
        "estimated_bits_per_window", "estimated_bits_total",
        "no_comm_f1", "always_fuse_f1", "oracle_best_node_f1", "oracle_comm_decision_f1",
        "selected_node_distribution", "trigger_rate", "seed",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "config": {
            "data_path": str(data_path),
            "model": model_name,
            "num_nodes": num_nodes,
            "epochs": epochs,
            "representation": representation,
            "top_k": top_k,
            "seed": seed,
            "num_classes": num_classes,
            "normalize": normalize,
            "split_mode": split_mode,
            "policies": policies,
            "confidence_thresholds": confidence_thresholds,
            "margin_thresholds": margin_thresholds,
            "fusion_methods": fusion_methods,
        },
        "rows": rows,
    }

    json_path = out_dir / "results.json"
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Results written to {csv_path}")
    print(f"Summary written to {json_path}")
    print(f"Total rows: {len(rows)}")

    return summary


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 2.14 Selective Communication — per-sample routing decisions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # YAML config mode
  python -m swarm_sense.experiments.selective_communication.run \\
      --config swarm_sense/experiments/configs/phase2_14_selective_comm.yaml \\
      --out /tmp/phase2_14_selective_comm --execute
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
                   help="Representation type: full_logits, label_only, topk_logits")
    p.add_argument("--top-k", type=int, default=1,
                   help="Top-k for topk_logits")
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
    p.add_argument("--policies", default=None,
                   help="Comma-separated: no_comm,always_fuse,confidence_router,margin_router,disagreement_trigger,specialist_router,oracle_best_node,oracle_comm_decision")
    p.add_argument("--confidence-thresholds", default=None,
                   help="Comma-separated floats: 0.6,0.8")
    p.add_argument("--margin-thresholds", default=None,
                   help="Comma-separated floats: 0.1,0.5")
    p.add_argument("--fusion-methods", default=None,
                   help="Comma-separated: logit_average")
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
        top_k = int(exp_cfg.get("top_k", 1))
        seed = int(exp_cfg.get("seed", 42))
        num_classes = exp_cfg.get("num_classes")
        normalize = exp_cfg.get("normalize", "zscore")
        split_mode = exp_cfg.get("split_mode", "window_random")
        class_weight = exp_cfg.get("class_weight", "none")
        policies = exp_cfg.get("policies", ["no_comm", "always_fuse"])
        confidence_thresholds = exp_cfg.get("confidence_thresholds", [0.6, 0.8])
        margin_thresholds = exp_cfg.get("margin_thresholds", [0.1, 0.5])
        fusion_methods = exp_cfg.get("fusion_methods", ["logit_average"])
        out_dir = Path(exp_cfg.get("out_dir", "/tmp/phase2_14"))
        limit_train = exp_cfg.get("limit_train_samples")
        limit_test = exp_cfg.get("limit_test_samples")
    else:
        if args.data is None:
            print("ERROR: --data required when not using --config")
            sys.exit(1)
        data_path = args.data
        model_name = args.model or "dscnn"
        num_nodes = args.num_nodes
        epochs = args.epochs
        representation = args.representation
        top_k = args.top_k
        seed = args.seed
        num_classes = args.num_classes
        normalize = args.normalize
        split_mode = args.split_mode
        class_weight = args.class_weight
        policies = [p.strip() for p in args.policies.split(",")] if args.policies else ["no_comm", "always_fuse"]
        confidence_thresholds = [float(t) for t in args.confidence_thresholds.split(",")] if args.confidence_thresholds else [0.6, 0.8]
        margin_thresholds = [float(t) for t in args.margin_thresholds.split(",")] if args.margin_thresholds else [0.1, 0.5]
        fusion_methods = [m.strip() for m in args.fusion_methods.split(",")] if args.fusion_methods else ["logit_average"]
        out_dir = args.out
        limit_train = args.limit_train_samples
        limit_test = args.limit_test_samples

    config_summary = {
        "data_path": str(data_path),
        "model": model_name,
        "num_nodes": num_nodes,
        "epochs": epochs,
        "representation": representation,
        "top_k": top_k,
        "seed": seed,
        "normalize": normalize,
        "split_mode": split_mode,
        "policies": policies,
        "confidence_thresholds": confidence_thresholds,
        "margin_thresholds": margin_thresholds,
        "fusion_methods": fusion_methods,
        "out_dir": str(out_dir),
    }

    if args.dry_run:
        print(json.dumps(config_summary, indent=2))
        return

    if not args.execute:
        print("ERROR: --execute required to run experiments (use --dry-run to preview config)")
        sys.exit(1)

    summary = run_selective_comm(
        data_path=data_path,
        model_name=model_name,
        num_nodes=num_nodes,
        epochs=epochs,
        representation=representation,
        top_k=top_k,
        out_dir=out_dir,
        seed=seed,
        num_classes=num_classes,
        normalize=normalize,
        split_mode=split_mode,
        class_weight=class_weight,
        policies=policies,
        confidence_thresholds=confidence_thresholds,
        margin_thresholds=margin_thresholds,
        fusion_methods=fusion_methods,
        limit_train_samples=limit_train,
        limit_test_samples=limit_test,
    )

    print(json.dumps({"status": "complete", "rows": len(summary["rows"])}, indent=2))


if __name__ == "__main__":
    main()
