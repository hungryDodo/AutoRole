"""Specialist routing — Phase 2.15.

PURE specialist selection routers: each test sample is assigned to exactly
ONE specialist node. NO fusion. This is the selective communication complement
(whereas Phase 2.14 had fusion triggers, here we always select a single node).

Routers implemented:
  1. per_class_reliability_router    — pick node with highest val-F1 for predicted class
  2. calibrated_confidence_router    — temperature-scaled softmax, pick highest confidence
  3. margin_router_v2                — pick node with largest top1-top2 margin
  4. validation_learned_router      — grid-search on val set: score = a*conf + b*margin + c*reliability
  5. oracle_best_node                — diagnostic upper bound (NOT deployable)

Output format per router:
  selected_node_per_sample : np.ndarray (N,) — node index chosen for each sample
  predictions              : np.ndarray (N,) — predicted labels from selected node

Bits estimation:
  Label only          : log2(num_classes) bits
  With metadata (conf, margin, reliability) : log2(num_classes) + extra bits
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Metrics helpers (duplicated here so this module is self-contained)
# ---------------------------------------------------------------------------

def f1_score_per_class_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, zero_division: float = 0.0) -> np.ndarray:
    """Return per-class F1 as np.ndarray of shape (num_classes,)."""
    f1s = np.zeros(num_classes)
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s[c] = zero_division if denom == 0 else 2 * tp / denom
    return f1s


def f1_score_macro_np(y_true: np.ndarray, y_pred: np.ndarray, zero_division: float = 0.0) -> float:
    """Macro F1 (float)."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append(zero_division if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


# ---------------------------------------------------------------------------
# Helper: softmax + confidence / margin from logits
# ---------------------------------------------------------------------------

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute softmax probabilities with optional temperature scaling.

    Args:
        logits   : (N, num_classes) raw logits
        temperature : T > 0. Divides logits before softmax (T=1 = no scaling)

    Returns:
        probs : (N, num_classes) probability distribution, sum=1
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled = logits / temperature
    # Numerical stability: subtract max per row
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
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]   # descending
    top1 = sorted_probs[:, 0]
    top2 = sorted_probs[:, 1]
    return top1 - top2


def predicted_class_from_logits(logits: np.ndarray) -> np.ndarray:
    """Predicted class index per sample."""
    return np.argmax(logits, axis=1)


# ---------------------------------------------------------------------------
# Reliability table builder
# ---------------------------------------------------------------------------

def build_reliability_table(
    node_models: list,
    val_nodes: list,
    num_classes: int,
) -> Dict[int, np.ndarray]:
    """Build reliability_table[node_id][class_id] = F1 on validation set.

    Args:
        node_models : list of trained models (torch nn.Module), len = num_nodes
        val_nodes   : list of NodeView namedtuples for validation set
        num_classes : number of activity classes

    Returns:
        reliability_table : dict node_id -> np.ndarray (num_classes,)
                             reliability_table[n][c] = F1 of node n on class c
    """
    import torch

    reliability_table: Dict[int, np.ndarray] = {}

    for node_idx, (model, node_data) in enumerate(zip(node_models, val_nodes)):
        model.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(node_data.X)
            logits = model(X_t).detach().numpy()
        preds = np.argmax(logits, axis=1)
        per_class_f1 = f1_score_per_class_np(node_data.y, preds, num_classes)
        reliability_table[node_idx] = per_class_f1

    return reliability_table


def build_reliability_table_from_logits(
    node_logits_list: List[np.ndarray],
    val_labels: List[np.ndarray],
    num_classes: int,
) -> Dict[int, np.ndarray]:
    """Build reliability table from pre-computed logits and labels.

    This is a stateless version that does not require model objects.

    Args:
        node_logits_list : List[(N_val_n, num_classes)] logits per node
        val_labels       : List[(N_val_n,)] labels per node (must have same length order)
        num_classes      : number of classes

    Returns:
        reliability_table : dict node_id -> np.ndarray (num_classes,)
    """
    reliability_table: Dict[int, np.ndarray] = {}

    for node_idx, (logits, labels) in enumerate(zip(node_logits_list, val_labels)):
        preds = np.argmax(logits, axis=1)
        per_class_f1 = f1_score_per_class_np(labels, preds, num_classes)
        reliability_table[node_idx] = per_class_f1

    return reliability_table


# ---------------------------------------------------------------------------
# Router 1 : per-class reliability
# ---------------------------------------------------------------------------

def per_class_reliability_router(
    node_logits: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select node with highest validation F1 for the predicted class.

    For each sample:
      1. Get predicted class from each node (argmax of logits)
      2. For the predicted class, look up each node's val-F1
      3. Pick the node with the highest reliability for that class

    Args:
        node_logits        : List[(N, num_classes)] per-node logits
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes

    Returns:
        selected_node_per_sample : (N,) node index chosen per sample
        predictions              : (N,) predicted labels from selected node
    """
    if not node_logits:
        raise ValueError("node_logits cannot be empty")

    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)

    # (n_nodes, n_samples, num_classes)
    stacked = np.stack(node_logits, axis=0)

    # Predicted class per node per sample
    preds_per_node_per_sample = np.argmax(stacked, axis=2)  # (n_nodes, n_samples)

    # Reliability for each node's predicted class
    # reliability_table[n] has shape (num_classes,)
    rel_table_arr = np.stack([reliability_table[n] for n in range(n_nodes)], axis=0)  # (n_nodes, num_classes)

    # For each sample, find node with highest reliability for its predicted class
    best_node = np.zeros(n_samples, dtype=int)
    for s in range(n_samples):
        best_rel = -np.inf
        best_n = 0
        for n in range(n_nodes):
            pred_class = preds_per_node_per_sample[n, s]
            rel = reliability_table[n][pred_class]
            if rel > best_rel:
                best_rel = rel
                best_n = n
        best_node[s] = best_n

    # Predictions from selected nodes
    stacked_labels = np.stack([np.argmax(node_logits[n], axis=1) for n in range(n_nodes)], axis=0)
    predictions = stacked_labels[best_node, np.arange(n_samples)]

    return best_node, predictions


# ---------------------------------------------------------------------------
# Router 2 : calibrated confidence
# ---------------------------------------------------------------------------

def calibrated_confidence_router(
    node_logits: List[np.ndarray],
    temperature_per_node: Optional[List[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Temperature-scaled softmax: select node with highest calibrated confidence.

    Args:
        node_logits          : List[(N, num_classes)]
        temperature_per_node : Optional list of T per node (default T=1 for all)

    Returns:
        selected_node_per_sample : (N,) node index chosen per sample
        predictions              : (N,) predicted labels from selected node
    """
    if not node_logits:
        raise ValueError("node_logits cannot be empty")

    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)
    num_classes = node_logits[0].shape[1]

    if temperature_per_node is None:
        temperature_per_node = [1.0] * n_nodes
    if len(temperature_per_node) != n_nodes:
        raise ValueError(f"Length of temperature_per_node ({len(temperature_per_node)}) != num_nodes ({n_nodes})")

    # Compute calibrated max-prob per node per sample
    max_probs = np.zeros((n_nodes, n_samples))
    for n in range(n_nodes):
        max_probs[n] = confidence_from_logits(node_logits[n], temperature=temperature_per_node[n])

    # Select node with highest calibrated confidence per sample
    selected_node = np.argmax(max_probs, axis=0)  # (n_samples,)

    # Predictions from selected nodes
    stacked_labels = np.stack([np.argmax(node_logits[n], axis=1) for n in range(n_nodes)], axis=0)
    predictions = stacked_labels[selected_node, np.arange(n_samples)]

    return selected_node, predictions


# ---------------------------------------------------------------------------
# Router 3 : margin router v2
# ---------------------------------------------------------------------------

def margin_router_v2(
    node_logits: List[np.ndarray],
    threshold: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select node with largest margin (top1_prob - top2_prob).

    Args:
        node_logits : List[(N, num_classes)]
        threshold   : Optional. If all margins < threshold, fallback to
                      highest-confidence node instead.

    Returns:
        selected_node_per_sample : (N,) node index chosen per sample
        predictions               : (N,) predicted labels from selected node
    """
    if not node_logits:
        raise ValueError("node_logits cannot be empty")

    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)

    # Compute margin per node per sample
    margins = np.zeros((n_nodes, n_samples))
    for n in range(n_nodes):
        margins[n] = margin_from_logits(node_logits[n])

    # Best node by margin
    best_node_by_margin = np.argmax(margins, axis=0)  # (n_samples,)
    best_margin = margins[best_node_by_margin, np.arange(n_samples)]  # (n_samples,)

    if threshold is not None:
        # Fallback to highest-confidence node when all margins < threshold
        max_confs = np.zeros((n_nodes, n_samples))
        for n in range(n_nodes):
            max_confs[n] = confidence_from_logits(node_logits[n])
        fallback_node = np.argmax(max_confs, axis=0)

        selected_node = np.where(best_margin >= threshold, best_node_by_margin, fallback_node)
    else:
        selected_node = best_node_by_margin

    # Predictions from selected nodes
    stacked_labels = np.stack([np.argmax(node_logits[n], axis=1) for n in range(n_nodes)], axis=0)
    predictions = stacked_labels[selected_node, np.arange(n_samples)]

    return selected_node, predictions


# ---------------------------------------------------------------------------
# Router 4 : validation-learned (grid search over a, b, c)
# ---------------------------------------------------------------------------

def validation_learned_router(
    node_logits: List[np.ndarray],
    val_features: Optional[np.ndarray] = None,
    val_labels: Optional[np.ndarray] = None,
    num_nodes: int = 3,
    reliability_table: Optional[Dict[int, np.ndarray]] = None,
    num_classes: int = 6,
    resolution: int = 11,
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-search on validation set to find best (a, b, c) weights.

    Feature vector per sample per node:
      [conf_0, margin_0, reliability_0,
       conf_1, margin_1, reliability_1,
       ...]

    Score for node i on sample s:
      score_i = a * conf_i + b * margin_i + c * reliability_i

    Weights (a, b, c) are chosen to maximize macro-F1 on val set.
    Then applied to test set.

    Args:
        node_logits        : List[(N_test, num_classes)] — TEST logits (used at apply time)
        val_features       : Optional pre-computed (N_val, num_nodes * 3) feature matrix.
                             If None, will be computed from val_logits.
        val_labels         : (N_val,) validation labels (required if val_features is None)
        num_nodes          : number of nodes
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class.
                             If None, identity reliability is used.
        num_classes        : number of classes
        resolution         : grid points per dimension (default 11 -> 1331 combos)

    Returns:
        selected_node_per_sample : (N_test,) node index chosen per sample
        predictions               : (N_test,) predicted labels from selected node

    Note:
        val_logits must be set as a module-level or passed differently for fitting.
        This router computes features on the passed logits (test set) after fitting
        on val_features / val_labels internally.
    """
    if not node_logits:
        raise ValueError("node_logits cannot be empty")

    raise NotImplementedError(
        "validation_learned_router requires val_logits to be passed separately for fitting. "
        "Use validation_learned_router_fit() to find weights on validation data, then "
        "apply the fitted router to test logits."
    )


def validation_learned_router_fit(
    val_node_logits: List[np.ndarray],
    val_labels: np.ndarray,
    num_nodes: int,
    reliability_table: Optional[Dict[int, np.ndarray]],
    num_classes: int,
    resolution: int = 11,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit (a, b, c) weights on validation set.

    Args:
        val_node_logits    : List[(N_val, num_classes)]
        val_labels         : (N_val,)
        num_nodes          : number of nodes
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        resolution         : grid points per dimension

    Returns:
        best_a, best_b, best_c : float weights
        best_f1                : float macro-F1 on val set
        val_features          : (N_val, num_nodes * 3) feature matrix for val set
    """
    n_samples_val = val_node_logits[0].shape[0]

    # Build feature matrix for validation set
    val_features = build_feature_matrix(val_node_logits, reliability_table, num_classes)  # (N_val, num_nodes*3)

    # Grid search over a, b, c in [0, 1] with given resolution
    best_f1 = -1.0
    best_a = best_b = best_c = 0.0

    # Linear space for weights (including endpoints)
    weight_values = np.linspace(0.0, 1.0, resolution)

    for a in weight_values:
        for b in weight_values:
            for c in weight_values:
                # Compute score per sample per node
                # val_features[:, n*3:(n+1)*3] = [conf_n, margin_n, rel_n]
                scores = np.zeros((n_samples_val, num_nodes))
                for n in range(num_nodes):
                    offset = n * 3
                    conf = val_features[:, offset]
                    margin = val_features[:, offset + 1]
                    rel = val_features[:, offset + 2]
                    scores[:, n] = a * conf + b * margin + c * rel

                # Select node with highest score per sample
                selected = np.argmax(scores, axis=1)  # (N_val,)

                # Get predictions from selected nodes
                val_stacked_labels = np.stack(
                    [np.argmax(val_node_logits[n], axis=1) for n in range(num_nodes)], axis=0
                )
                preds = val_stacked_labels[selected, np.arange(n_samples_val)]

                f1 = f1_score_macro_np(val_labels, preds)
                if f1 > best_f1:
                    best_f1 = f1
                    best_a, best_b, best_c = a, b, c

    return best_a, best_b, best_c, best_f1, val_features


def validation_learned_router_apply(
    test_node_logits: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    a: float,
    b: float,
    c: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply fitted validation-learned router to test logits.

    Args:
        test_node_logits   : List[(N_test, num_classes)]
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        a, b, c            : fitted weights

    Returns:
        selected_node_per_sample : (N_test,) node index chosen per sample
        predictions               : (N_test,) predicted labels from selected node
    """
    if not test_node_logits:
        raise ValueError("test_node_logits cannot be empty")

    n_samples_test = test_node_logits[0].shape[0]
    num_nodes = len(test_node_logits)

    # Build feature matrix for test set
    test_features = build_feature_matrix(test_node_logits, reliability_table, num_classes)

    # Compute scores
    scores = np.zeros((n_samples_test, num_nodes))
    for n in range(num_nodes):
        offset = n * 3
        conf = test_features[:, offset]
        margin = test_features[:, offset + 1]
        rel = test_features[:, offset + 2]
        scores[:, n] = a * conf + b * margin + c * rel

    selected_node = np.argmax(scores, axis=1)

    # Predictions from selected nodes
    stacked_labels = np.stack(
        [np.argmax(test_node_logits[n], axis=1) for n in range(num_nodes)], axis=0
    )
    predictions = stacked_labels[selected_node, np.arange(n_samples_test)]

    return selected_node, predictions


def build_feature_matrix(
    node_logits: List[np.ndarray],
    reliability_table: Optional[Dict[int, np.ndarray]],
    num_classes: int,
) -> np.ndarray:
    """Build (N, num_nodes * 3) feature matrix: [conf, margin, reliability] per node.

    Args:
        node_logits        : List[(N, num_classes)]
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes

    Returns:
        features : (N, num_nodes * 3) np.ndarray
    """
    n_samples = node_logits[0].shape[0]
    num_nodes = len(node_logits)

    # For each node: predicted class is needed to look up reliability
    # Use the node with highest confidence to determine predicted class per sample
    # Actually: for reliability we use the node's own prediction
    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = softmax(stacked)  # (n_nodes, n_samples, num_classes)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)
    pred_classes_per_node = np.argmax(stacked, axis=2)  # (n_nodes, n_samples)

    features_list = []
    for n in range(num_nodes):
        conf = max_probs[n]  # (N,)
        margin = margin_from_logits(node_logits[n])  # (N,)
        # Reliability: average F1 across classes (or per-class if we had a predicted class)
        if reliability_table is not None:
            # Use mean reliability across all classes as a node-level score
            rel = np.full(n_samples, reliability_table[n].mean())
        else:
            rel = np.zeros(n_samples)
        features_list.extend([conf, margin, rel])

    features = np.stack(features_list, axis=1)  # (N, num_nodes * 3)
    return features


# ---------------------------------------------------------------------------
# Router 4b : learned_rule_grid_router — grid search over 4 features
# Features: conf, margin, per_class_rel, global_rel
# ---------------------------------------------------------------------------

def learned_rule_grid_router_fit(
    val_node_logits: List[np.ndarray],
    val_labels: np.ndarray,
    num_nodes: int,
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    resolution: int = 5,
) -> Tuple[float, float, float, float, np.ndarray]:
    """Fit (w_conf, w_margin, w_per_class_rel, w_global_rel) weights via grid search.

    Args:
        val_node_logits    : List[(N_val, num_classes)]
        val_labels         : (N_val,)
        num_nodes          : number of nodes
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        resolution         : grid points per dimension (default 5 -> 625 combos)

    Returns:
        best_w_conf, best_w_margin, best_w_per_class_rel, best_w_global_rel : float weights
        val_features       : (N_val, num_nodes * 4) feature matrix
    """
    n_samples_val = val_node_logits[0].shape[0]

    # Build 4-feature matrix: [conf, margin, per_class_rel, global_rel] per node
    val_features = build_learned_rule_grid_features(
        val_node_logits, reliability_table, num_classes
    )  # (N_val, num_nodes * 4)

    # Grid search
    best_f1 = -1.0
    best_w = (0.0, 0.0, 0.0, 0.0)

    # Weight values as specified: {0, 0.25, 0.5, 1.0, 2.0} for resolution=5
    weight_values = np.array([0.0, 0.25, 0.5, 1.0, 2.0])[:resolution]
    if resolution > 5:
        weight_values = np.linspace(0.0, 2.0, resolution)

    for w_conf in weight_values:
        for w_margin in weight_values:
            for w_per_class_rel in weight_values:
                for w_global_rel in weight_values:
                    # Compute score per sample per node
                    scores = np.zeros((n_samples_val, num_nodes))
                    for n in range(num_nodes):
                        offset = n * 4
                        conf = val_features[:, offset]
                        margin = val_features[:, offset + 1]
                        per_class_rel = val_features[:, offset + 2]
                        global_rel = val_features[:, offset + 3]
                        scores[:, n] = (
                            w_conf * conf
                            + w_margin * margin
                            + w_per_class_rel * per_class_rel
                            + w_global_rel * global_rel
                        )

                    # Select node with highest score per sample
                    selected = np.argmax(scores, axis=1)

                    # Get predictions from selected nodes
                    val_stacked_labels = np.stack(
                        [np.argmax(val_node_logits[n], axis=1) for n in range(num_nodes)], axis=0
                    )
                    preds = val_stacked_labels[selected, np.arange(n_samples_val)]

                    f1 = f1_score_macro_np(val_labels, preds)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_w = (w_conf, w_margin, w_per_class_rel, w_global_rel)

    return (*best_w, val_features)


def learned_rule_grid_router_apply(
    test_node_logits: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    w_conf: float,
    w_margin: float,
    w_per_class_rel: float,
    w_global_rel: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply fitted learned_rule_grid router to test logits.

    Args:
        test_node_logits    : List[(N_test, num_classes)]
        reliability_table   : Dict[node_id] -> (num_classes,) F1 per class
        num_classes         : number of classes
        w_conf, w_margin, w_per_class_rel, w_global_rel : fitted weights

    Returns:
        selected_node_per_sample : (N_test,) node index chosen per sample
        predictions               : (N_test,) predicted labels from selected node
    """
    n_samples_test = test_node_logits[0].shape[0]
    num_nodes = len(test_node_logits)

    test_features = build_learned_rule_grid_features(
        test_node_logits, reliability_table, num_classes
    )

    scores = np.zeros((n_samples_test, num_nodes))
    for n in range(num_nodes):
        offset = n * 4
        conf = test_features[:, offset]
        margin = test_features[:, offset + 1]
        per_class_rel = test_features[:, offset + 2]
        global_rel = test_features[:, offset + 3]
        scores[:, n] = (
            w_conf * conf
            + w_margin * margin
            + w_per_class_rel * per_class_rel
            + w_global_rel * global_rel
        )

    selected_node = np.argmax(scores, axis=1)

    stacked_labels = np.stack(
        [np.argmax(test_node_logits[n], axis=1) for n in range(num_nodes)], axis=0
    )
    predictions = stacked_labels[selected_node, np.arange(n_samples_test)]

    return selected_node, predictions


def build_learned_rule_grid_features(
    node_logits: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
) -> np.ndarray:
    """Build (N, num_nodes * 4) feature matrix: [conf, margin, per_class_rel, global_rel] per node.

    Args:
        node_logits        : List[(N, num_classes)]
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes

    Returns:
        features : (N, num_nodes * 4) np.ndarray
    """
    n_samples = node_logits[0].shape[0]
    num_nodes = len(node_logits)

    stacked = np.stack(node_logits, axis=0)  # (n_nodes, n_samples, num_classes)
    probs = softmax(stacked)  # (n_nodes, n_samples, num_classes)
    max_probs = probs.max(axis=2)  # (n_nodes, n_samples)
    pred_classes_per_node = np.argmax(stacked, axis=2)  # (n_nodes, n_samples)

    global_rel_per_node = np.array([reliability_table[n].mean() for n in range(num_nodes)])

    features_list = []
    for n in range(num_nodes):
        conf = max_probs[n]  # (N,)
        margin = margin_from_logits(node_logits[n])  # (N,)
        # per_class_rel: F1 for the predicted class of this node
        per_class_rel = np.array([reliability_table[n][pred_classes_per_node[n, s]] for s in range(n_samples)])
        # global_rel: mean F1 across all classes for this node
        global_rel = np.full(n_samples, global_rel_per_node[n])
        features_list.extend([conf, margin, per_class_rel, global_rel])

    features = np.stack(features_list, axis=1)  # (N, num_nodes * 4)
    return features


# ---------------------------------------------------------------------------
# Router 4c : learned_linear_router — linear learned weights via regression
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def learned_linear_router_fit(
    val_node_logits: List[np.ndarray],
    val_labels: np.ndarray,
    num_nodes: int,
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    lr: float = 0.1,
    epochs: int = 100,
    verbose: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit linear weights on validation features via gradient descent (pure numpy).

    Features per node: [conf, margin, entropy, per_class_rel, global_rel]
    Score for node i on sample s: w_i^T f_i

    For each validation sample, the target is the correct node with highest confidence.
    Uses logistic-regression-style gradient descent (no sklearn).

    Args:
        val_node_logits    : List[(N_val, num_classes)]
        val_labels         : (N_val,)
        num_nodes          : number of nodes
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        lr                 : learning rate
        epochs             : number of gradient descent iterations
        verbose            : print progress
        seed               : random seed for reproducibility

    Returns:
        weights : (num_nodes * num_features,) learned weight vector (flattened per-node weights)
        val_features : (N_val, num_nodes * num_features) feature matrix
    """
    rng = np.random.default_rng(seed)
    n_samples_val = val_node_logits[0].shape[0]

    val_features = build_learned_rule_grid_features(
        val_node_logits, reliability_table, num_classes
    )  # (N_val, num_nodes * 4)

    # Build targets: for each sample, which node is "best" (correct with highest conf)
    val_confs = np.stack([
        confidence_from_logits(val_node_logits[n]) for n in range(num_nodes)
    ], axis=0)  # (num_nodes, N_val)
    val_preds_per_node = np.stack([
        predicted_class_from_logits(val_node_logits[n]) for n in range(num_nodes)
    ], axis=0)  # (num_nodes, N_val)

    targets = np.full(n_samples_val, -1, dtype=int)
    for s in range(n_samples_val):
        correct_nodes = np.where(val_preds_per_node[:, s] == val_labels[s])[0]
        if len(correct_nodes) > 0:
            targets[s] = correct_nodes[np.argmax(val_confs[correct_nodes, s])]

    # For samples with no correct node, use the most confident node
    no_correct_mask = targets < 0
    if no_correct_mask.any():
        targets[no_correct_mask] = np.argmax(val_confs[:, no_correct_mask], axis=0)

    # --------------------------------------------------------------------------
    # Gradient descent: multi-class logistic regression (one-vs-rest style)
    # --------------------------------------------------------------------------
    num_features = 4  # [conf, margin, per_class_rel, global_rel]
    # weights shape: (num_nodes, num_features) — one weight vector per node
    # Initialize with small random values (not zeros, to enable gradient-based learning)
    weights = rng.normal(0, 0.1, size=(num_nodes, num_features))

    for epoch in range(epochs):
        # Reshape val_features to (num_nodes, N_val, num_features) for batched matmul
        vf = val_features.reshape(num_nodes, n_samples_val, num_features)  # (num_nodes, N_val, num_features)
        # Compute scores: (num_nodes, N_val) — each node's weight vector dot product with its features
        scores = np.zeros((num_nodes, n_samples_val))
        for n in range(num_nodes):
            scores[n] = vf[n] @ weights[n]  # (N_val,)

        # Softmax over nodes per sample: (num_nodes, N_val)
        scores_stable = scores - scores.max(axis=0, keepdims=True)
        exp_scores = np.exp(scores_stable)
        probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)

        # One-hot targets: (num_nodes, N_val)
        one_hot = np.zeros((num_nodes, n_samples_val))
        one_hot[targets, np.arange(n_samples_val)] = 1.0

        # Gradient: (num_nodes, num_features)
        # d/dW_i loss = sum_s (probs_i[s] - target_i[s]) * features_i[s]
        grad = ((probs - one_hot)[:, :, None] * vf).mean(axis=1)  # (num_nodes, num_features)

        weights -= lr * grad

        if verbose and epoch % 20 == 0:
            pred_nodes = np.argmax(scores, axis=0)
            acc = (pred_nodes == targets).mean()
            print(f"  [learned_linear] epoch {epoch}: target_acc={acc:.4f}")

    weights_flat = weights.flatten()  # (num_nodes * 4,)
    return weights_flat, val_features



def learned_linear_router_apply(
    test_node_logits: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply fitted learned_linear router to test logits.

    Args:
        test_node_logits   : List[(N_test, num_classes)]
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        weights            : (num_nodes * 4,) learned weight vector

    Returns:
        selected_node_per_sample : (N_test,) node index chosen per sample
        predictions               : (N_test,) predicted labels from selected node
    """
    n_samples_test = test_node_logits[0].shape[0]
    num_nodes = len(test_node_logits)

    test_features = build_learned_rule_grid_features(
        test_node_logits, reliability_table, num_classes
    )  # (N_test, num_nodes * 4)

    # Reshape weights to (num_nodes, 4)
    weights_reshaped = weights.reshape(num_nodes, 4)

    # Compute scores per node: (N_test, num_nodes)
    scores_per_node = np.zeros((n_samples_test, num_nodes))
    for n in range(num_nodes):
        offset = n * 4
        scores_per_node[:, n] = test_features[:, offset:offset+4] @ weights_reshaped[n]

    selected_node = np.argmax(scores_per_node, axis=1)

    stacked_labels = np.stack(
        [np.argmax(test_node_logits[n], axis=1) for n in range(num_nodes)], axis=0
    )
    predictions = stacked_labels[selected_node, np.arange(n_samples_test)]

    return selected_node, predictions


# ---------------------------------------------------------------------------
# Router 5 : oracle best node (diagnostic, NOT deployable)
# ---------------------------------------------------------------------------

def oracle_best_node(
    node_logits: List[np.ndarray],
    y_true: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagnostic upper bound: pick node that gives correct prediction.

    For each sample:
      - If at least one node predicts correctly, pick the node with highest
        confidence for the true label.
      - If all nodes are wrong, pick the highest-confidence node anyway.

    Args:
        node_logits : List[(N, num_classes)]
        y_true      : (N,) ground truth

    Returns:
        selected_node_per_sample : (N,) node index chosen per sample
        predictions              : (N,) predicted labels from selected node
        selection_reasons        : (N,) str description of why each node was chosen
    """
    if not node_logits:
        raise ValueError("node_logits cannot be empty")

    n_samples = node_logits[0].shape[0]
    n_nodes = len(node_logits)
    num_classes = node_logits[0].shape[1]

    # Stack to (n_nodes, n_samples, num_classes)
    stacked = np.stack(node_logits, axis=0)
    probs = softmax(stacked)  # (n_nodes, n_samples, num_classes)

    # For each sample, for each node: probability of true label
    true_label_probs = probs[:, np.arange(n_samples), y_true]  # (n_nodes, n_samples)

    # Predictions per node
    stacked_labels = np.stack([np.argmax(node_logits[n], axis=1) for n in range(n_nodes)], axis=0)

    # Selection: pick node with highest true-label probability
    selected_node = np.argmax(true_label_probs, axis=0)  # (n_samples,)
    predictions = stacked_labels[selected_node, np.arange(n_samples)]

    # Build reason strings for diagnostics
    selection_reasons = np.empty(n_samples, dtype=object)
    for s in range(n_samples):
        node_probs = true_label_probs[:, s]
        best_n = selected_node[s]
        best_prob = node_probs[best_n]
        pred = predictions[s]
        is_correct = int(pred == y_true[s])
        all_correct_mask = np.all(stacked_labels[:, s] == y_true[s])
        if all_correct_mask:
            selection_reasons[s] = f"all nodes correct (pick highest true-label prob={best_prob:.3f})"
        elif is_correct:
            selection_reasons[s] = f"node {best_n} correct (true_label_prob={best_prob:.3f}, pred={pred})"
        else:
            selection_reasons[s] = f"no node correct; fallback to node {best_n} (true_label_prob={best_prob:.3f}, pred={pred})"

    return selected_node, predictions, selection_reasons


# ---------------------------------------------------------------------------
# Router 6 : learned_linear_router — Phase 2.17
# Unified fit + apply using gradient descent (pure numpy, no sklearn)
# ---------------------------------------------------------------------------

def learned_linear_router(
    node_logits: List[np.ndarray],
    val_node_logits: List[np.ndarray],
    val_labels: np.ndarray,
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    num_nodes: int = 3,
    lr: float = 0.1,
    epochs: int = 100,
    verbose: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Learn linear weights on validation set and apply to test set.

    Features per node: [conf, margin, per_class_rel, global_rel]
    Score for node i on sample s: w_i^T f_i

    Training (on validation set):
      - For each val sample, identify the correct node with highest confidence as target
      - Fit multi-class logistic regression via gradient descent (pure numpy)

    Application (to test set):
      - Apply learned weights to compute per-node scores
      - Select node with highest score per sample

    Args:
        node_logits        : List[(N_test, num_classes)]
        val_node_logits    : List[(N_val, num_classes)]
        val_labels         : (N_val,)
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        num_nodes          : number of nodes
        lr                 : learning rate for gradient descent
        epochs             : number of training epochs
        verbose            : print training progress
        seed               : random seed for reproducibility

    Returns:
        selected_node_per_sample : (N_test,) node index chosen per sample
        predictions               : (N_test,) predicted labels from selected node
    """
    weights_flat, _ = learned_linear_router_fit(
        val_node_logits, val_labels, num_nodes, reliability_table, num_classes,
        lr=lr, epochs=epochs, verbose=verbose, seed=seed
    )
    return learned_linear_router_apply(node_logits, reliability_table, num_classes, weights_flat)


# ---------------------------------------------------------------------------
# TODO: tiny_mlp_router — Phase 2.18
# ---------------------------------------------------------------------------
# TODO: tiny_mlp_router — Phase 2.18
# - 1-hidden-layer MLP: input=node_features, hidden=8, output=num_nodes node scores
# - Train on validation set with cross-entropy loss
# - Pure torch, no sklearn
# - epochs=20, lr=1e-3
# - Feature vector per sample: flatten all node features
#   [conf_0, margin_0, entropy_0, per_class_rel_0, global_rel_0,
#    conf_1, margin_1, entropy_1, per_class_rel_1, global_rel_1, ...]
# - Hidden activation: ReLU, output: logits (no softmax — use CrossEntropyLoss)


# ---------------------------------------------------------------------------
# Bits estimation
# ---------------------------------------------------------------------------

def bits_per_sample_label_only(num_classes: int) -> float:
    """Label only: log2(num_classes) bits."""
    return float(np.ceil(np.log2(num_classes)))


def bits_per_sample_with_metadata(
    num_classes: int,
    confidence_bits: int = 8,
    margin_bits: int = 8,
    reliability_bits: int = 8,
    num_nodes: int = 3,
) -> float:
    """Bits for label + metadata (conf, margin, reliability per node).

    Args:
        num_classes       : number of classes
        confidence_bits   : bits for confidence field (default 8)
        margin_bits       : bits for margin field (default 8)
        reliability_bits  : bits for reliability field (default 8)
        num_nodes         : number of nodes (default 3)

    Returns:
        total bits per sample
    """
    label_bits = bits_per_sample_label_only(num_classes)
    metadata_bits = num_nodes * (confidence_bits + margin_bits + reliability_bits)
    return label_bits + metadata_bits


# ---------------------------------------------------------------------------
# Router 7 : learned_rule_grid_router — Phase 2.17
# Unified fit + apply (grid search over 4 feature weights)
# ---------------------------------------------------------------------------

def learned_rule_grid_router(
    node_logits: List[np.ndarray],
    reliability_table: Dict[int, np.ndarray],
    num_classes: int,
    val_node_logits: Optional[List[np.ndarray]] = None,
    val_labels: Optional[np.ndarray] = None,
    num_nodes: int = 3,
    resolution: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid search over rule combination and apply to test set.

    score_i = a*conf + b*margin + c*per_class_rel + d*global_rel

    Search space: a,b,c,d in {0.0, 0.25, 0.5, 1.0, 2.0} (resolution=5)

    On validation set:
      - For each (a,b,c,d) combo, compute score per node per sample
      - Select node with highest score per sample
      - Compute macro-F1 on validation set
      - Pick (a,b,c,d) with best val F1

    Then apply best weights to test logits.

    Args:
        node_logits        : List[(N_test, num_classes)]
        reliability_table  : Dict[node_id] -> (num_classes,) F1 per class
        num_classes        : number of classes
        val_node_logits    : List[(N_val, num_classes)] (required)
        val_labels         : (N_val,) (required)
        num_nodes          : number of nodes
        resolution         : grid points per dimension (default 5 -> 625 combos)

    Returns:
        selected_node_per_sample : (N_test,) node index chosen per sample
        predictions              : (N_test,) predicted labels from selected node
    """
    if val_node_logits is None or val_labels is None:
        raise ValueError("val_node_logits and val_labels are required for learned_rule_grid_router")
    w_conf, w_margin, w_per_class_rel, w_global_rel, _ = learned_rule_grid_router_fit(
        val_node_logits, val_labels, num_nodes, reliability_table, num_classes, resolution
    )
    return learned_rule_grid_router_apply(
        node_logits, reliability_table, num_classes,
        w_conf, w_margin, w_per_class_rel, w_global_rel
    )


# ---------------------------------------------------------------------------
# Convenience wrapper: route all samples with a named router
# ---------------------------------------------------------------------------

def route(
    node_logits: List[np.ndarray],
    router_name: str,
    reliability_table: Optional[Dict[int, np.ndarray]] = None,
    temperature_per_node: Optional[List[float]] = None,
    margin_threshold: Optional[float] = None,
    num_classes: int = 6,
    val_node_logits: Optional[List[np.ndarray]] = None,
    val_labels: Optional[np.ndarray] = None,
    num_nodes: Optional[int] = None,
    y_true: Optional[np.ndarray] = None,
    resolution: int = 11,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unified dispatch for all specialist routers.

    Args:
        node_logits          : List[(N, num_classes)]
        router_name          : "per_class_reliability" | "calibrated_confidence" |
                               "margin_v2" | "validation_learned" | "oracle_best_node"
        reliability_table    : for per_class_reliability and validation_learned
        temperature_per_node : for calibrated_confidence
        margin_threshold     : for margin_router_v2
        num_classes          : number of classes
        val_node_logits      : for validation_learned (training set logits)
        val_labels           : for validation_learned (training set labels)
        num_nodes            : number of nodes (inferred if not provided)
        y_true               : ground truth (required for oracle_best_node)
        resolution           : grid resolution for validation_learned

    Returns:
        selected_node_per_sample : (N,) node index chosen per sample
        predictions              : (N,) predicted labels from selected node
    """
    if not node_logits:
        raise ValueError("node_logits cannot be empty")

    if num_nodes is None:
        num_nodes = len(node_logits)

    if router_name == "per_class_reliability":
        if reliability_table is None:
            raise ValueError("reliability_table required for per_class_reliability router")
        return per_class_reliability_router(node_logits, reliability_table, num_classes)

    elif router_name == "calibrated_confidence":
        return calibrated_confidence_router(node_logits, temperature_per_node)

    elif router_name == "margin_v2":
        return margin_router_v2(node_logits, threshold=margin_threshold)

    elif router_name == "validation_learned":
        if val_node_logits is None or val_labels is None:
            raise ValueError("val_node_logits and val_labels required for validation_learned router")
        if reliability_table is None:
            # Build identity reliability table
            reliability_table = {
                n: np.ones(num_classes) for n in range(num_nodes)
            }
        a, b, c, _, _ = validation_learned_router_fit(
            val_node_logits, val_labels, num_nodes, reliability_table, num_classes, resolution
        )
        return validation_learned_router_apply(node_logits, reliability_table, num_classes, a, b, c)

    elif router_name == "oracle_best_node":
        if y_true is None:
            raise ValueError("y_true required for oracle_best_node router")
        selected_node, predictions, _ = oracle_best_node(node_logits, y_true)
        return selected_node, predictions

    elif router_name == "learned_rule_grid":
        if val_node_logits is None or val_labels is None:
            raise ValueError("val_node_logits and val_labels required for learned_rule_grid router")
        if reliability_table is None:
            reliability_table = {
                n: np.ones(num_classes) for n in range(num_nodes)
            }
        w_conf, w_margin, w_per_class_rel, w_global_rel, _ = learned_rule_grid_router_fit(
            val_node_logits, val_labels, num_nodes, reliability_table, num_classes
        )
        return learned_rule_grid_router_apply(
            node_logits, reliability_table, num_classes,
            w_conf, w_margin, w_per_class_rel, w_global_rel
        )

    elif router_name == "learned_linear":
        if val_node_logits is None or val_labels is None:
            raise ValueError("val_node_logits and val_labels required for learned_linear router")
        if reliability_table is None:
            reliability_table = {
                n: np.ones(num_classes) for n in range(num_nodes)
            }
        weights, _ = learned_linear_router_fit(
            val_node_logits, val_labels, num_nodes, reliability_table, num_classes
        )
        return learned_linear_router_apply(node_logits, reliability_table, num_classes, weights)

    else:
        raise ValueError(
            f"Unknown router_name: {router_name}. "
            f"Valid: per_class_reliability, calibrated_confidence, margin_v2, "
            f"validation_learned, oracle_best_node, learned_rule_grid, learned_linear"
        )
