"""Communication rounds simulation CLI — Phase 2.11.

Trains per-node models, extracts representations, runs R-round gossip
simulation, and evaluates B/R tradeoff on PAMAP2 3-node setup.

Output format:
  results.csv   — wide-format table with all metrics
  results.json  — structured summary with best-by-rounds, best-by-topology, pareto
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
# Local imports (same package structure as multinode.py)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split, WindowedData
from experiments.common.node_views import split_into_node_views, NodeViewData
from experiments.common.normalization import compute_channel_stats, zscore_normalize
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from swarm_sense.experiments.representation_rate_distortion.extractor import get_extractor

# ---------------------------------------------------------------------------
# Protocol design imports — stub if not ready yet
# ---------------------------------------------------------------------------
PROTOCOL_STUB = True
try:
    from swarm_sense.protocols.gossip.topology import get_topology
    from swarm_sense.protocols.gossip.message import message_bits
    from swarm_sense.protocols.gossip.consensus import (
        majority_label_consensus,
        average_logits_consensus,
        topk_fusion_consensus,
    )
    PROTOCOL_STUB = False
except ImportError:
    # TODO: Remove this stub once protocol-design-agent completes simulator.py
    # Inline minimal topology + consensus for the pilot
    pass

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


def torch_data(data):
    return {
        "X": torch.from_numpy(data.X),
        "y": torch.from_numpy(data.y).long(),
    }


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
# Gossip simulation (inline stub — to be replaced by simulator.py)
# ---------------------------------------------------------------------------

class InlineTopology:
    """Minimal inline topology when protocol-design-agent's simulator unavailable.

    Supports: full, ring, line topologies for N nodes.
    """

    def __init__(self, name: str, num_nodes: int):
        self._name = name
        self._num_nodes = num_nodes
        self._adj = self._build_adj(name, num_nodes)

    def _build_adj(self, name: str, n: int) -> np.ndarray:
        adj = np.zeros((n, n), dtype=np.uint8)
        if name == "full":
            adj[:] = 1
            np.fill_diagonal(adj, 0)
        elif name == "ring":
            for i in range(n):
                adj[i, (i - 1) % n] = 1
                adj[i, (i + 1) % n] = 1
        elif name == "line":
            for i in range(n):
                if i > 0:
                    adj[i, i - 1] = 1
                if i < n - 1:
                    adj[i, i + 1] = 1
        elif name == "star":
            for j in range(1, n):
                adj[0, j] = 1
                adj[j, 0] = 1
        else:
            raise ValueError(f"Unknown topology: {name}")
        return adj

    @property
    def name(self) -> str:
        return self._name

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def adjacency(self) -> np.ndarray:
        return self._adj

    @property
    def edges_per_round(self) -> int:
        if self._name == "full":
            return self._num_nodes * (self._num_nodes - 1) // 2
        elif self._name == "ring":
            return self._num_nodes  # each node sends to its right neighbor (N directed edges = N undirected)
        elif self._name == "line":
            return self._num_nodes - 1  # interior nodes have 2 neighbors, ends have 1; total undirected = N-1
        elif self._name == "star":
            return self._num_nodes - 1  # hub connected to N-1 outer nodes
        return self._num_nodes

    def neighbors(self, node_id: int) -> List[int]:
        return [j for j in range(self._num_nodes) if self._adj[node_id, j]]


def get_topology_stub(name: str, num_nodes: int):
    """Stub topology factory when simulator unavailable."""
    return InlineTopology(name, num_nodes)


def message_bits_stub(representation: str, num_classes: int, top_k: int = 1) -> float:
    if representation == "label_only":
        return float(np.ceil(np.log2(num_classes)))
    elif representation == "topk_logits":
        return float(top_k * (np.ceil(np.log2(num_classes)) + 32))
    elif representation == "full_logits":
        return float(num_classes * 32)
    raise ValueError(f"Unknown representation: {representation}")


def inline_gossip_round(
    node_logits: List[np.ndarray],
    representation: str,
    num_classes: int,
    top_k: int,
    topology: "InlineTopology",
) -> List[np.ndarray]:
    """Simulate one round of gossip: each node accumulates neighbors' original data.

    Each node receives neighbors' ORIGINAL representations (not fused predictions)
    and adds them to its accumulated state. The accumulated list grows each round.

    After R rounds, each node's accumulated list contains its own data plus
    data from all nodes reachable within R hops.

    Args:
        node_logits: List of (N, ...) per-node representations (original data).
                     For label_only: (N,) int labels
                     For topk_logits: (N, k, 2)
                     For full_logits: (N, num_classes) float logits
        representation: representation type string
        num_classes: number of classes
        top_k: top-k value for topk_logits
        topology: InlineTopology instance

    Returns:
        Updated list of per-node representations (accumulated lists grow each round).
    """
    n_nodes = len(node_logits)
    new_state = []

    for node_id in range(n_nodes):
        # Collect neighbors' original representations (not fused predictions)
        # to add to accumulated state
        for neighbor in topology.neighbors(node_id):
            # Append neighbor's original representation to our accumulated state
            # We store (sender_id, data) pairs; here we append the raw data
            # and track sender via the accumulated list length
            node_logits[neighbor]  # unchanged - we append to receiver's list

        # For this inline version, we use a shared accumulated state approach:
        # Each node accumulates neighbors' data into its list
        # The accumulated list for node i grows as: [own_data, neighbor0_data, neighbor1_data, ...]
        pass

    # Actually do the accumulation properly:
    # For each node, collect neighbors' original data and create new accumulated lists
    accumulated = []
    for node_id in range(n_nodes):
        # Start with own original data
        accum = [node_logits[node_id]]
        # Add neighbors' original data
        for neighbor in topology.neighbors(node_id):
            accum.append(node_logits[neighbor])
        accumulated.append(accum)

    # Return new state as list of accumulated lists
    # The caller will use this for the next round
    return accumulated


def _apply_gossip_step(
    accumulated_states: List[List[np.ndarray]],
    representation: str,
    num_classes: int,
    top_k: int,
    topology: "InlineTopology",
) -> List[List[np.ndarray]]:
    """One gossip exchange step: each node receives neighbors' data and appends to its accumulated list.

    accumulated_states[node_i] = [own_data, neighbor_j_data, neighbor_k_data, ...]
    After this step: accumulated_states[node_i] grows by len(neighbors) entries.
    """
    n_nodes = len(accumulated_states)
    new_accumulated = []

    for node_id in range(n_nodes):
        # Current accumulated list for this node
        accum = list(accumulated_states[node_id])  # shallow copy of list
        # Append each neighbor's original data
        for neighbor in topology.neighbors(node_id):
            # Neighbor's original data is its FIRST entry in accumulated_states
            neighbor_data = accumulated_states[neighbor][0]
            accum.append(neighbor_data)
        new_accumulated.append(accum)

    return new_accumulated


def run_gossip_simulation(
    node_logits: List[np.ndarray],
    representation: str,
    num_classes: int,
    top_k: int,
    topology_name: str,
    num_nodes: int,
    rounds: int,
    consensus_policy: str = "naive_average",
    top_m: int = None,
    node_reliabilities: List[float] = None,
    alpha: float = 0.5,
) -> Tuple[List[np.ndarray], int, int]:
    """Run R-round gossip simulation using protocol-design-agent's GossipSimulator.

    Args:
        node_logits: Initial per-node representations (from local model).
                     List of length num_nodes. Each entry is:
                       - label_only: (N,) int labels
                       - topk_logits: (N, k, 2) [class_idx, logit_value]
                       - full_logits: (N, num_classes) float logits
        representation: "label_only" | "topk_logits" | "full_logits"
        num_classes: number of classes
        top_k: top-k for topk_logits
        topology_name: topology name string
        num_nodes: number of nodes
        rounds: number of gossip rounds (0 = no gossip, just local)
        consensus_policy: "naive_average" | "confidence_weighted" | "entropy_inverse_weighted" | "reliability_weighted" | "speaker_top_m"
        top_m: Number of top speakers for speaker_top_m policy
        node_reliabilities: List of per-node reliability scores (for reliability_weighted policy)

    Returns:
        (final_predictions, messages_per_round, total_messages)
        final_predictions: (N,) final class predictions after R rounds
    """
    from swarm_sense.protocols.gossip.simulator import GossipSimulator

    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation=representation,
        topology=topology_name,
        rounds=rounds,
        top_k=top_k,
        seed=42,
        consensus_policy=consensus_policy,
        top_m=top_m,
        alpha=alpha,
    )

    # Set per-node data
    for i, rep_data in enumerate(node_logits):
        label = labels_from_rep(rep_data, representation, num_classes)
        logits = rep_data if representation == "full_logits" else None
        topk_data = rep_data if representation == "topk_logits" else None
        reliability = node_reliabilities[i] if node_reliabilities else None
        sim.set_node_data(i, label=label, logits=logits, topk_data=topk_data, reliability=reliability)

    result = sim.run()

    return result.final_predictions, result.messages_per_round, result.total_messages


# ---------------------------------------------------------------------------
# Node logits extraction (from trained models)
# ---------------------------------------------------------------------------

def extract_node_logits(
    node_models: List[nn.Module],
    test_nodes: List[NodeViewData],
    representations: List[str],
    top_k: int,
) -> Dict[str, List[np.ndarray]]:
    """Extract per-node representations from trained models on test set.

    Returns:
        Dict mapping representation name -> list of per-node np.ndarray.
        Each list has num_nodes entries.
    """
    results = {rep: [] for rep in representations}
    for rep in representations:
        for model, node_data in zip(node_models, test_nodes):
            reps = extract_representations(model, torch.from_numpy(node_data.X), [rep], top_k)
            results[rep].append(reps[rep])
    return results


def labels_from_rep(rep_data: np.ndarray, representation: str, num_classes: int) -> np.ndarray:
    """Convert representation data to label predictions (for local baseline)."""
    if representation == "label_only":
        return rep_data.astype(int)
    elif rep_data.ndim == 2:
        return np.argmax(rep_data, axis=1)
    elif rep_data.ndim == 3:
        # topk_logits: (N, k, 2) → [.,.,1]=logit_value → argmax over k → class_idx
        best_pos = np.argmax(rep_data[:, :, 1], axis=1)
        batch_idx = np.arange(len(best_pos))
        return rep_data[batch_idx, best_pos, 0].astype(int)
    return rep_data.astype(int)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_comm_rounds(
    data_path: Path,
    model_name: str,
    num_nodes: int,
    epochs: int,
    representations: List[str],
    bits_list: List[int],
    top_k: int,
    rounds_list: List[int],
    topologies: List[str],
    out_dir: Path,
    seed: int = 42,
    num_classes: Optional[int] = None,
    normalize: str = "none",
    split_mode: str = "subject_disjoint",
    class_weight: str = "none",
    consensus_policies: List[str] = None,
    top_m: int = None,
    alpha: float = 0.5,
) -> Dict:
    """Run the full comm rounds evaluation pipeline.

    Args:
        data_path: Path to PAMAP2 windowed NPZ
        model_name: "mlp" | "cnn1d" | "dscnn"
        num_nodes: 3 for PAMAP2
        epochs: training epochs
        representations: list of rep types
        bits_list: informational only
        top_k: top-k for topk_logits
        rounds_list: R values to sweep
        topologies: topology names
        out_dir: output directory
        seed: random seed
        num_classes: override auto-detect
        normalize: "zscore" or "none"
        split_mode: "subject_disjoint" or "window_random"
        class_weight: "none" or "balanced"

    Returns:
        Summary dict (also written to results.json)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load data
    data = load_npz(data_path)
    train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1, split_mode=split_mode)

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

    # Extract per-node logits on test set for each representation
    node_rep_logits = extract_node_logits(node_models, test_nodes, representations, top_k)

    # Ground truth
    y_test = test_nodes[0].y

    # --- R=0 baseline metrics (oracle / local) ---
    # single_best_node_f1: best single-node at R=0
    # local_mean_f1: mean F1 across all nodes at R=0
    # centralized_full_fusion_f1: upper bound (same as Phase 2.10 one-shot)
    single_best_node_f1 = {}
    local_mean_f1 = {}
    centralized_full_fusion_f1 = {}

    for rep in representations:
        node_labels = [labels_from_rep(node_rep_logits[rep][n], rep, num_classes) for n in range(num_nodes)]
        f1s = [f1_score_macro_np(y_test, lbl) for lbl in node_labels]
        single_best_node_f1[rep] = max(f1s)
        local_mean_f1[rep] = float(np.mean(f1s))

        # Centralized full fusion: all nodes → global late fusion (R=0 oracle upper bound)
        if rep == "label_only":
            stacked = np.stack(node_labels, axis=1)
            fused = np.apply_along_axis(lambda x: np.bincount(x.astype(int), minlength=num_classes).argmax(), 1, stacked)
        elif rep == "full_logits":
            stacked_logits = np.stack([node_rep_logits[rep][n] for n in range(num_nodes)], axis=0)
            avg = np.mean(stacked_logits, axis=0)
            fused = np.argmax(avg, axis=1)
        elif rep == "topk_logits":
            fused = topk_fusion_consensus([node_rep_logits[rep][n] for n in range(num_nodes)], num_classes, top_k)
        else:
            fused = node_labels[0]  # fallback

        centralized_full_fusion_f1[rep] = f1_score_macro_np(y_test, fused)

    # --- Sweep R x topology x representation ---
    from swarm_sense.protocols.gossip.topology import get_topology as get_topo_fn

    if consensus_policies is None:
        consensus_policies = ["naive_average"]

    # Compute node reliabilities from validation set (for reliability_weighted policy)
    node_val_f1s = []
    reliability_needed = {"reliability_weighted", "speaker_top_m", "hard_top1_reliability", "hard_top2_reliability"}
    if any(p in consensus_policies for p in reliability_needed):
        # Evaluate already-trained models on validation nodes
        for i, (model, node_data) in enumerate(zip(node_models, val_nodes)):
            logits = model(torch.from_numpy(node_data.X))
            preds = torch.argmax(logits, dim=1).numpy()
            f1 = f1_score_macro_np(node_data.y, preds)
            node_val_f1s.append(f1)
        print(f"Node validation F1s (for reliability weighting): {node_val_f1s}")

    rows = []
    for rep in representations:
        rep_bits = bits_list[0] if bits_list else message_bits_stub(rep, num_classes, top_k)

        for topo_name in topologies:
            topo = get_topo_fn(topo_name, num_nodes)
            edges_per_round = topo.edges_per_round

            for R in rounds_list:
                for policy in consensus_policies:
                    # Determine effective top_m for speaker policy
                    eff_top_m = top_m if policy == "speaker_top_m" else None

                    # Determine alpha values to sweep
                    if policy == "self_residual_average":
                        alpha_values = [0.1, 0.25, 0.5, 0.75, 1.0]
                    else:
                        alpha_values = [alpha]

                    for alpha_val in alpha_values:
                        # Run R-round gossip simulation via GossipSimulator
                        fused_labels, mpr, total_msg = run_gossip_simulation(
                            node_logits=node_rep_logits[rep],
                            representation=rep,
                            num_classes=num_classes,
                            top_k=top_k,
                            topology_name=topo_name,
                            num_nodes=num_nodes,
                            rounds=R,
                            consensus_policy=policy,
                            top_m=eff_top_m,
                            node_reliabilities=node_val_f1s if policy in reliability_needed else None,
                            alpha=alpha_val,
                        )

                        fusion_f1 = f1_score_macro_np(y_test, fused_labels)
                        fusion_acc = accuracy_score_np(y_test, fused_labels)
                        gap = centralized_full_fusion_f1[rep] - fusion_f1

                        row = {
                            "dataset": "pamap2",
                            "model": model_name,
                            "representation": rep,
                            "bits": int(rep_bits),
                            "top_k": top_k,
                            "topology": topo_name,
                            "rounds": R,
                            "consensus_policy": policy,
                            "num_nodes": num_nodes,
                            "fusion_f1": round(fusion_f1, 6),
                            "fusion_accuracy": round(fusion_acc, 6),
                            "single_best_node_f1": round(single_best_node_f1[rep], 6),
                            "local_mean_f1": round(local_mean_f1[rep], 6),
                            "centralized_full_fusion_f1": round(centralized_full_fusion_f1[rep], 6),
                            "gap_to_global_fusion": round(gap, 6),
                            "estimated_bits_per_message": round(rep_bits, 2),
                            "estimated_bits_total": round(rep_bits * total_msg, 2) if total_msg > 0 else 0.0,
                            "messages_per_round": edges_per_round,
                            "total_messages": total_msg,
                            "seed": seed,
                            "alpha": alpha_val,
                        }
                        rows.append(row)

    # Write CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    fieldnames = [
        "dataset", "model", "representation", "bits", "top_k",
        "topology", "rounds", "consensus_policy", "num_nodes",
        "fusion_f1", "fusion_accuracy",
        "single_best_node_f1", "local_mean_f1", "centralized_full_fusion_f1",
        "gap_to_global_fusion",
        "estimated_bits_per_message", "estimated_bits_total",
        "messages_per_round", "total_messages",
        "seed", "alpha",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Build summary
    best_by_rounds = {}
    for R in rounds_list:
        r_rows = [r for r in rows if r["rounds"] == R]
        if r_rows:
            best = max(r_rows, key=lambda x: x["fusion_f1"])
            best_by_rounds[str(R)] = {
                "representation": best["representation"],
                "topology": best["topology"],
                "fusion_f1": best["fusion_f1"],
                "gap": best["gap_to_global_fusion"],
            }

    best_by_topology = {}
    for topo in topologies:
        t_rows = [r for r in rows if r["topology"] == topo]
        if t_rows:
            best = max(t_rows, key=lambda x: x["fusion_f1"])
            best_by_topology[topo] = {
                "representation": best["representation"],
                "rounds": best["rounds"],
                "fusion_f1": best["fusion_f1"],
                "gap": best["gap_to_global_fusion"],
            }

    # Pareto candidates: non-dominated points in (bits_total, gap) space
    pareto = []
    for row in rows:
        dominated = False
        for other in rows:
            if (other["estimated_bits_total"] <= row["estimated_bits_total"] and
                    other["gap_to_global_fusion"] <= row["gap_to_global_fusion"] and
                    (other["estimated_bits_total"] < row["estimated_bits_total"] or
                     other["gap_to_global_fusion"] < row["gap_to_global_fusion"])):
                dominated = True
                break
        if not dominated:
            pareto.append({
                "representation": row["representation"],
                "topology": row["topology"],
                "rounds": row["rounds"],
                "bits_total": row["estimated_bits_total"],
                "gap": row["gap_to_global_fusion"],
                "fusion_f1": row["fusion_f1"],
            })

    summary = {
        "config": {
            "data_path": str(data_path),
            "model": model_name,
            "num_nodes": num_nodes,
            "epochs": epochs,
            "representations": representations,
            "bits_list": bits_list,
            "top_k": top_k,
            "rounds_list": rounds_list,
            "topologies": topologies,
            "seed": seed,
            "num_classes": num_classes,
            "normalize": normalize,
            "split_mode": split_mode,
        },
        "rows": rows,
        "summary": {
            "best_by_rounds": best_by_rounds,
            "best_by_topology": best_by_topology,
            "pareto_candidates": pareto,
        },
    }

    json_path = out_dir / "results.json"
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Results written to {csv_path}")
    print(f"Summary written to {json_path}")
    print(f"Total rows: {len(rows)}")
    print(f"Pareto candidates: {len(pareto)}")

    return summary


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 2.11 Communication Rounds Simulation — B/R tradeoff on PAMAP2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # YAML config mode
  python -m swarm_sense.experiments.communication_rounds.run \\
      --config swarm_sense/experiments/configs/phase2_11_comm_rounds.yaml \\
      --out /tmp/phase2_11_comm_rounds --execute

  # Full CLI mode
  python -m swarm_sense.experiments.communication_rounds.run \\
      --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \\
      --model dscnn --num-nodes 3 --epochs 3 \\
      --representations label_only,topk_logits,full_logits \\
      --bits 8 --top-k 1 \\
      --rounds 0,1,2,4,8 \\
      --topologies line,ring,full \\
      --out /tmp/phase2_11_comm_rounds --execute
        """
    )
    p.add_argument("--config", type=Path, default=None,
                   help="YAML config file (all options can be set via config OR CLI)")
    p.add_argument("--data", "--data-path", type=Path, default=None,
                   help="Path to PAMAP2 NPZ data")
    p.add_argument("--input", type=Path, default=None,
                   help="Path to pre-computed node logits NPZ (skip training)")
    p.add_argument("--model", default=None, choices=["mlp", "cnn1d", "dscnn"],
                   help="Model architecture")
    p.add_argument("--num-nodes", type=int, default=3,
                   help="Number of nodes (PAMAP2=3)")
    p.add_argument("--epochs", type=int, default=3,
                   help="Training epochs")
    p.add_argument("--representations", default=None,
                   help="Comma-separated: label_only,topk_logits,full_logits")
    p.add_argument("--bits", default="",
                   help="Comma-separated bit budgets (informational, comma-separated)")
    p.add_argument("--top-k", type=int, default=1,
                   help="Top-k for topk_logits")
    p.add_argument("--rounds", default=None,
                   help="Comma-separated R values (e.g., 0,1,2,4,8)")
    p.add_argument("--topologies", default=None,
                   help="Comma-separated topologies (e.g., line,ring,full)")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--normalize", type=str, default="zscore",
                   choices=["zscore", "none"])
    p.add_argument("--split-mode", type=str, default="subject_disjoint",
                   choices=["subject_disjoint", "window_random"])
    p.add_argument("--class-weight", type=str, default="none",
                   choices=["none", "balanced"])
    p.add_argument("--consensus-policies", default=None,
                   help="Comma-separated: naive_average,confidence_weighted,entropy_inverse_weighted,reliability_weighted,speaker_top_m,self_residual_average")
    p.add_argument("--top-m", type=int, default=None,
                   help="Number of top speakers for speaker_top_m policy")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Alpha value for self_residual_average consensus policy (default: 0.5)")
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
        # Flatten nested config
        exp_cfg = config.get("experiment", config)
        data_path = Path(exp_cfg.get("data_path", exp_cfg.get("npz_path", "")))
        model_name = exp_cfg.get("model", exp_cfg.get("model_name", "mlp"))
        num_nodes = int(exp_cfg.get("num_nodes", 3))
        epochs = int(exp_cfg.get("epochs", 3))
        representations = exp_cfg.get("representations", ["label_only", "topk_logits", "full_logits"])
        bits_list = [int(b) for b in exp_cfg.get("bits", [])]
        top_k = int(exp_cfg.get("top_k", 1))
        rounds_list = [int(r) for r in exp_cfg.get("rounds", [0, 1, 2, 4, 8])]
        topologies = exp_cfg.get("topologies", ["line", "ring", "full"])
        seed = int(exp_cfg.get("seed", 42))
        num_classes = exp_cfg.get("num_classes")
        normalize = exp_cfg.get("normalize", "zscore")
        split_mode = exp_cfg.get("split_mode", "subject_disjoint")
        class_weight = exp_cfg.get("class_weight", "none")
        consensus_policies = exp_cfg.get("consensus_policies", ["naive_average"])
        top_m = exp_cfg.get("top_m")
        alpha = exp_cfg.get("alpha", 0.5)
        out_dir = Path(exp_cfg.get("out_dir", exp_cfg.get("output", {}).get("base_dir", "/tmp/phase2_11")))
    else:
        if args.data is None:
            print("ERROR: --data required when not using --config")
            sys.exit(1)
        if args.representations is None:
            print("ERROR: --representations required")
            sys.exit(1)
        if args.rounds is None:
            print("ERROR: --rounds required")
            sys.exit(1)
        if args.topologies is None:
            print("ERROR: --topologies required")
            sys.exit(1)

        data_path = args.data
        model_name = args.model or "mlp"
        num_nodes = args.num_nodes
        epochs = args.epochs
        representations = [r.strip() for r in args.representations.split(",")]
        bits_list = [int(b) for b in args.bits.split(",") if b.strip()] if args.bits else []
        top_k = args.top_k
        rounds_list = [int(r) for r in args.rounds.split(",")]
        topologies = [t.strip() for t in args.topologies.split(",")]
        seed = args.seed
        num_classes = args.num_classes
        normalize = args.normalize
        split_mode = args.split_mode
        class_weight = args.class_weight
        consensus_policies = [p.strip() for p in args.consensus_policies.split(",")] if args.consensus_policies else ["naive_average"]
        top_m = args.top_m
        alpha = args.alpha
        out_dir = args.out

    config_summary = {
        "data_path": str(data_path),
        "model": model_name,
        "num_nodes": num_nodes,
        "epochs": epochs,
        "representations": representations,
        "bits_list": bits_list,
        "top_k": top_k,
        "rounds_list": rounds_list,
        "topologies": topologies,
        "consensus_policies": consensus_policies,
        "top_m": top_m,
        "alpha": alpha,
        "seed": seed,
        "out_dir": str(out_dir),
    }

    if args.dry_run:
        print(json.dumps(config_summary, indent=2))
        return

    if not args.execute:
        print("ERROR: --execute required to run experiments (use --dry-run to preview config)")
        sys.exit(1)

    if not PROTOCOL_STUB:
        print("Using protocol-design-agent's gossip simulator")
    else:
        print("WARNING: Using inline stub gossip simulation (protocol-design-agent simulator.py not available yet)")

    summary = run_comm_rounds(
        data_path=data_path,
        model_name=model_name,
        num_nodes=num_nodes,
        epochs=epochs,
        representations=representations,
        bits_list=bits_list,
        top_k=top_k,
        rounds_list=rounds_list,
        topologies=topologies,
        out_dir=out_dir,
        seed=seed,
        num_classes=num_classes,
        normalize=normalize,
        split_mode=split_mode,
        class_weight=class_weight,
        consensus_policies=consensus_policies,
        top_m=top_m,
        alpha=alpha,
    )

    print(json.dumps({"status": "complete", "rows": len(summary["rows"]), "pareto": len(summary["summary"]["pareto_candidates"])}, indent=2))


if __name__ == "__main__":
    main()