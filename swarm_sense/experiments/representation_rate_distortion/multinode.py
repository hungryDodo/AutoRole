"""Multi-node rate-distortion evaluation.

Trains per-node models on partial channel views, extracts representations,
fuses them with various strategies, and evaluates fusion accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn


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


def fuse_majority_vote(node_labels: List[np.ndarray], y_true: np.ndarray, num_classes: int) -> np.ndarray:
    """Fuse labels via majority vote."""
    stacked = np.stack(node_labels, axis=1)  # (N, num_nodes)
    votes = np.apply_along_axis(lambda x: np.bincount(x, minlength=num_classes).argmax(), 1, stacked)
    return votes


def fuse_average_logits(node_logits: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    """Fuse by averaging logits."""
    avg = np.mean(node_logits, axis=0)
    return np.argmax(avg, axis=1)


def fuse_topk_logits(node_topk_data: List[np.ndarray], num_classes: int, y_true: np.ndarray, top_k: int) -> np.ndarray:
    """Fuse top-k sparse representations."""
    n = len(y_true)
    fused = np.zeros((n, num_classes), dtype=np.float32)
    for topk_data in node_topk_data:
        # topk_data shape: (N, k, 2) where [.,.,0]=class_idx, [.,.,1]=logit_value
        for j in range(n):
            for i in range(top_k):
                class_idx = int(topk_data[j, i, 0])
                val = topk_data[j, i, 1]
                fused[j, class_idx] += val
    return np.argmax(fused, axis=1)


def evaluate_fusion(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> dict:
    acc = accuracy_score_np(y_true, y_pred)
    f1 = f1_score_macro_np(y_true, y_pred)
    result = {"accuracy": float(acc), "macro_f1": float(f1)}
    if prefix:
        for k in list(result.keys()):
            result[f"{prefix}_{k}"] = result.pop(k)
    return result


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split
from experiments.common.node_views import split_into_node_views
from experiments.common.normalization import compute_channel_stats, zscore_normalize
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from swarm_sense.experiments.representation_rate_distortion.extractor import get_extractor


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


def compute_class_weights(y: np.ndarray, num_classes: int, mode: str = "none") -> np.ndarray | None:
    """Compute class weights for weighted CrossEntropyLoss.

    mode "balanced": weight_c = n_samples / (num_classes * count_c)
    Returns None if mode == "none"
    """
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=num_classes)
    weights = len(y) / (num_classes * counts + 1e-8)
    return torch.FloatTensor(weights)


def train_single_node_model(
    node_data,
    model,
    optimizer,
    criterion,
    epochs,
    batch_size,
):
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


def run_multinode_rd(
    data_path: Path,
    model_name: str,
    num_nodes: int,
    epochs: int,
    representations: List[str],
    bits: List[int],
    top_k: int,
    out_dir: Path,
    seed: int = 42,
    num_classes: int | None = None,
    normalize: str = "none",
    split_mode: str = "subject_disjoint",
    class_weight: str = "none",
):
    """Run multi-node RD evaluation."""
    torch.manual_seed(seed)
    np.random.seed(seed)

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

    # Apply z-score normalization using train-only statistics
    if normalize == "zscore":
        # Concatenate all train node data to compute global train stats
        all_train_X = np.concatenate([node.X for node in train_nodes], axis=0)  # (N_train_total, W, C)
        mean, std = compute_channel_stats(all_train_X)

        # Apply normalization to each node
        for node in train_nodes:
            node.X = zscore_normalize(node.X, mean, std)
        for node in test_nodes:
            node.X = zscore_normalize(node.X, mean, std)

    # Auto-detect num_classes from metadata JSON if not provided
    if num_classes is None:
        # Try full stem first (e.g., pamap2_windowed_metadata.json)
        metadata_path = data_path.parent / f"{data_path.stem}_metadata.json"
        if not metadata_path.exists():
            # Fall back to dataset name (first component of stem, e.g., pamap2_metadata.json)
            metadata_path = data_path.parent / f"{data_path.stem.split('_')[0]}_metadata.json"
        if metadata_path.exists():
            meta = json.loads(metadata_path.read_text())
            num_classes = len(meta.get("label_map", {}))
        if num_classes is None:
            num_classes = 6  # fallback for backward compatibility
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

    # Extract per-node representations on test set
    node_rep_results = []
    for model, node_data in zip(node_models, test_nodes):
        reps = extract_representations(model, torch.from_numpy(node_data.X), representations, top_k)
        node_rep_results.append(reps)

    # Evaluate fusion strategies
    rows = []
    for rep in representations:
        rep_row = {
            "representation": rep,
            "num_nodes": num_nodes,
            "top_k": top_k,
        }

        # Get per-node labels/logits
        node_labels = [node_rep_results[n][rep] for n in range(num_nodes)]

        # Single best node (oracle — for reference)
        node_f1s = []
        for n in range(num_nodes):
            rep_data = node_rep_results[n][rep]
            # full_logits: (N, num_classes) → argmax axis=1
            # topk_logits: (N, k, 2) → class_idx at dim 2 → argmax axis=2
            # label_only: (N,) → already 1D
            if rep_data.ndim == 2 and rep_data.shape[1] > 1:
                pred = np.argmax(rep_data, axis=1)
            elif rep_data.ndim == 3:
                # topk_logits: [.,.,0]=class_idx, [.,.,1]=logit_value
                # For single best: find which k-position has highest logit, then get class_idx
                # argmax(dim=1) → (N,) index of highest-logit position
                best_pos = np.argmax(rep_data[:, :, 1], axis=1)  # (N,)
                batch_idx = np.arange(len(best_pos))
                pred = rep_data[batch_idx, best_pos, 0].astype(int)
            else:
                pred = rep_data.astype(int)
            f1 = f1_score_macro_np(test_nodes[n].y, pred)
            node_f1s.append(f1)
        rep_row["single_best_node_f1"] = max(node_f1s)

        # Fusion methods
        if rep == "label_only":
            fused = fuse_majority_vote(node_labels, test_nodes[0].y, num_classes)
            fused_f1 = f1_score_macro_np(test_nodes[0].y, fused)
            rep_row["fusion_f1"] = fused_f1
            rep_row["fusion_method"] = "majority_vote"
            rep_row["estimated_bits_per_window"] = float(np.ceil(np.log2(num_classes)))  # log2(num_classes) bits
        elif rep == "full_logits":
            fused = fuse_average_logits(node_labels, test_nodes[0].y)
            fused_f1 = f1_score_macro_np(test_nodes[0].y, fused)
            rep_row["fusion_f1"] = fused_f1
            rep_row["fusion_method"] = "average_logits"
            rep_row["estimated_bits_per_window"] = float(num_classes * 32 * num_nodes)
        elif rep == "topk_logits":
            fused = fuse_topk_logits(node_labels, num_classes=num_classes, y_true=test_nodes[0].y, top_k=top_k)
            fused_f1 = f1_score_macro_np(test_nodes[0].y, fused)
            rep_row["fusion_f1"] = fused_f1
            rep_row["fusion_method"] = "topk_fusion"
            rep_row["estimated_bits_per_window"] = float(top_k * (np.ceil(np.log2(num_classes)) + 32) * num_nodes)

        rows.append(rep_row)

    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "multinode_results.csv"
    json_path = out_dir / "multinode_results.json"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": model_name,
        "data": str(data_path),
        "epochs": epochs,
        "num_nodes": num_nodes,
        "representations": representations,
        "bits_tested": bits,
        "top_k": top_k,
        "rows": rows,
    }
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({"model": model_name, "results": str(csv_path)}, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SwarmSense multi-node rate-distortion experiment runner.")
    p.add_argument("--config", type=Path, default=None, help="JSON config file")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", required=True, choices=["mlp", "cnn1d", "dscnn"])
    p.add_argument("--num-nodes", type=int, default=3)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--representations", required=True, help="Comma-separated: label_only,topk_logits,full_logits,...")
    p.add_argument("--bits", default="", help="Comma-separated bit budgets (informational)")
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-classes", type=int, default=None, help="Number of classes. Auto-detected from metadata if not provided.")
    p.add_argument("--normalize", type=str, default="none", choices=["zscore", "none"], help="Normalization method: 'zscore' for train-only z-score, 'none' for no normalization.")
    p.add_argument("--split-mode", type=str, default="subject_disjoint", choices=["subject_disjoint", "window_random"], help="Split mode for train/val/test.")
    p.add_argument("--class-weight", type=str, default="none", choices=["none", "balanced"], help="Class weighting mode for CrossEntropyLoss.")
    p.add_argument("--dry-run", action="store_true", help="Print config and exit")
    p.add_argument("--execute", action="store_true", help="Execute the experiment")
    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.config:
        config = json.loads(args.config.read_text())
    else:
        config = {
            "data_path": str(args.data),
            "model_name": args.model,
            "num_nodes": args.num_nodes,
            "epochs": args.epochs,
            "representations": [r.strip() for r in args.representations.split(",")],
            "bits": [int(b) for b in args.bits.split(",") if b.strip()] if args.bits else [],
            "top_k": args.top_k,
            "out_dir": str(args.out),
            "seed": args.seed,
            "num_classes": args.num_classes,
            "normalize": args.normalize,
            "split_mode": args.split_mode,
            "class_weight": args.class_weight,
        }

    if args.dry_run:
        print(json.dumps(config, indent=2))
        return

    run_multinode_rd(
        data_path=Path(config["data_path"]),
        model_name=config["model_name"],
        num_nodes=config["num_nodes"],
        epochs=config["epochs"],
        representations=config["representations"],
        bits=config["bits"],
        top_k=config["top_k"],
        out_dir=Path(config["out_dir"]),
        seed=config["seed"],
        num_classes=config.get("num_classes"),
        normalize=config.get("normalize", "none"),
        split_mode=config.get("split_mode", "subject_disjoint"),
        class_weight=config.get("class_weight", "none"),
    )


if __name__ == "__main__":
    main()
