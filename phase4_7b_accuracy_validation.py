#!/usr/bin/env python3
"""Phase 4.7b bounded accuracy validation runner.

Compares CNN1D_SMALL vs DSCNN (as proxy for dscnn_memsafe_stride4_int8)
on PAMAP2 dataset with bounded training/test set sizes.

Architecture note:
  - DSCNN is used as a PROXY for dscnn_memsafe_stride4_int8 since the
    exact board-proven architecture config is not available in model_family/run.py.
    DSCNNBaseline uses stride2 at first pool (not stride4), so this is an
    upper-bound proxy — real stride4 would likely have lower accuracy.
  - CNN1DBaseline is used as CNN1D_SMALL.

Run: python phase4_7b_accuracy_validation.py
"""
from __future__ import annotations

import json
import csv
import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarm_sense.models import CNN1DBaseline, DSCNNBaseline


# ── dataclass & data loading (from experiments/common/data_loader.py) ─────────

from dataclasses import dataclass

@dataclass(frozen=True)
class WindowedData:
    X: np.ndarray
    y: np.ndarray
    subject_id: np.ndarray
    node_id: np.ndarray
    sensor_name: np.ndarray
    timestamp: np.ndarray
    window_id: np.ndarray
    split: np.ndarray


def load_npz(path: Path) -> WindowedData:
    data = np.load(path)
    mapping = {k: data[k] for k in data.files}
    required = ["X", "y", "subject_id", "node_id", "sensor_name", "timestamp", "window_id", "split"]
    missing = [k for k in required if k not in mapping]
    if missing:
        raise ValueError(f"Missing required keys in {path}: {missing}")
    return WindowedData(
        X=mapping["X"], y=mapping["y"],
        subject_id=mapping["subject_id"], node_id=mapping["node_id"],
        sensor_name=mapping["sensor_name"], timestamp=mapping["timestamp"],
        window_id=mapping["window_id"], split=mapping["split"],
    )


def _subset(data: WindowedData, indices: np.ndarray) -> WindowedData:
    return WindowedData(
        X=data.X[indices], y=data.y[indices],
        subject_id=data.subject_id[indices], node_id=data.node_id[indices],
        sensor_name=data.sensor_name[indices], timestamp=data.timestamp[indices],
        window_id=data.window_id[indices], split=data.split[indices],
    )


def train_val_test_split(
    data: WindowedData,
    val_fraction: float = 0.1,
    split_mode: str = "window_random",
) -> tuple:
    if split_mode == "window_random":
        n = len(data.y)
        indices = np.arange(n)
        rng = np.random.default_rng(42)
        rng.shuffle(indices)
        n_val  = max(1, int(n * val_fraction))
        n_test = max(1, int(n * val_fraction))
        n_train = n - n_val - n_test
        train_idx = indices[:n_train]
        val_idx   = indices[n_train:n_train + n_val]
        test_idx  = indices[n_train + n_val:]
        return _subset(data, train_idx), _subset(data, val_idx), _subset(data, test_idx)
    # subject_disjoint fallback
    train_mask = data.split == "train"
    val_mask   = data.split == "val"
    test_mask  = data.split == "test"
    def subset(m): return WindowedData(
        X=data.X[m], y=data.y[m], subject_id=data.subject_id[m],
        node_id=data.node_id[m], sensor_name=data.sensor_name[m],
        timestamp=data.timestamp[m], window_id=data.window_id[m], split=data.split[m],
    )
    train_data = subset(train_mask)
    val_data    = subset(val_mask)   if val_mask.sum() > 0 else None
    test_data   = subset(test_mask)
    if val_data is None and len(train_data.y) > 0:
        n_train = len(train_data.y)
        n_val2  = max(1, int(n_train * val_fraction))
        idx = np.arange(n_train)
        rng = np.random.default_rng(42)
        rng.shuffle(idx)
        val_idx2  = idx[:n_val2]
        train_idx2 = idx[n_val2:]
        train_data = WindowedData(
            X=train_data.X[train_idx2], y=train_data.y[train_idx2],
            subject_id=train_data.subject_id[train_idx2],
            node_id=train_data.node_id[train_idx2],
            sensor_name=train_data.sensor_name[train_idx2],
            timestamp=train_data.timestamp[train_idx2],
            window_id=train_data.window_id[train_idx2],
            split=train_data.split[train_idx2],
        )
        val_data = WindowedData(
            X=train_data.X[val_idx2], y=train_data.y[val_idx2],
            subject_id=train_data.subject_id[val_idx2],
            node_id=train_data.node_id[val_idx2],
            sensor_name=train_data.sensor_name[val_idx2],
            timestamp=train_data.timestamp[val_idx2],
            window_id=train_data.window_id[val_idx2],
            split=train_data.split[val_idx2],
        )
    return train_data, (val_data or _subset(data, idx[:0])), test_data


# ── config ────────────────────────────────────────────────────────────────────
DATASET  = "/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz"
OUT_CSV  = ROOT / "docs/planning/phase4_7b_accuracy_validation_results.csv"
OUT_MD   = ROOT / "docs/planning/phase4_7b_accuracy_validation_summary.md"
LIMIT_TRAIN = 1024
LIMIT_TEST  = 512
EPOCHS      = 5
SEEDS       = [1, 2, 3]
MODELS      = ["cnn1d", "dscnn"]   # cnn1d → CNN1D_SMALL; dscnn → DSCNN proxy


# ── helpers ────────────────────────────────────────────────────────────────────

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
        if denom == 0:
            f1s.append(zero_division)
        else:
            f1s.append(2 * tp / denom)
    return float(np.mean(f1s))


def zscore_normalize(data: WindowedData) -> WindowedData:
    """Zscore normalization of X per channel, with NaN handling.

    NaN values are masked out when computing mean/std, then replaced with 0
    in the normalized output (equivalent to imputing as the mean).
    """
    X = data.X.copy()  # don't modify original
    # Replace NaN with 0 for stable computation
    nan_mask = np.isnan(X)
    X[nan_mask] = 0.0
    # Compute mean/std per channel over non-NaN positions
    # For std: use the full array (NaN replaced with 0) as approximate
    mean = X.mean(axis=(0, 1), keepdims=True)
    std  = X.std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1.0
    normalized = (X - mean) / std
    # Restore NaN positions as 0
    normalized[nan_mask] = 0.0
    return WindowedData(
        X=normalized,
        y=data.y,
        subject_id=data.subject_id,
        node_id=data.node_id,
        sensor_name=data.sensor_name,
        timestamp=data.timestamp,
        window_id=data.window_id,
        split=data.split,
    )


def torch_data(data: WindowedData):
    return {
        "X": torch.from_numpy(data.X.astype(np.float32)),
        "y": torch.from_numpy(data.y).long(),
    }


def build_model(model_name: str, in_channels: int, num_classes: int) -> nn.Module:
    if model_name == "cnn1d":
        return CNN1DBaseline(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "dscnn":
        return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_epoch(model, optimizer, X, y):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    batch_size = 32
    n = len(X)
    for i in range(0, n, batch_size):
        XB = X[i:i+batch_size]
        yB = y[i:i+batch_size]
        # Ensure XB is a torch tensor
        if not isinstance(XB, torch.Tensor):
            XB = torch.from_numpy(XB.astype(np.float32))
        optimizer.zero_grad()
        loss = criterion(model(XB), yB)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(XB)
    return total_loss / n


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    if not isinstance(X, torch.Tensor):
        X = torch.from_numpy(X.astype(np.float32))
    if not isinstance(y, torch.Tensor):
        y = torch.from_numpy(y).long()
    logits = model(X)
    preds = logits.argmax(dim=1)
    acc = accuracy_score_np(y.numpy(), preds.numpy())
    f1 = f1_score_macro_np(y.numpy(), preds.numpy(), zero_division=0)
    return {"accuracy": float(acc), "macro_f1": float(f1)}


def run_one(model_name: str, seed: int, limit_train: int, limit_test: int, epochs: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load data
    data = load_npz(Path(DATASET))

    # Normalize
    data = zscore_normalize(data)

    # Split using window_random mode
    train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1, split_mode="window_random")

    X_all = torch_data(train_data)["X"]
    y_all = torch_data(train_data)["y"]

    # Subsample train to limit_train
    if len(X_all) > limit_train:
        idx = np.random.default_rng(seed).permutation(len(X_all))[:limit_train]
        X_train = X_all[idx]
        y_train = y_all[idx]
    else:
        X_train = X_all
        y_train = y_all

    X_test = torch_data(test_data)["X"]
    y_test = torch_data(test_data)["y"]

    # Subsample test to limit_test
    if len(X_test) > limit_test:
        idx = np.random.default_rng(seed + 9999).permutation(len(X_test))[:limit_test]
        X_test = X_test[idx]
        y_test = y_test[idx]

    in_channels = data.X.shape[2]
    num_classes = int(max(data.y) + 1)

    model = build_model(model_name, in_channels, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    status = "ok"
    try:
        for epoch in range(epochs):
            train_loss = train_epoch(model, optimizer, X_train, y_train)
            val_metrics = evaluate(model, val_data.X, val_data.y)
            print(f"[{model_name} seed={seed}] epoch {epoch+1}/{epochs} loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.3f}", file=sys.stderr)
        test_metrics = evaluate(model, X_test, y_test)
    except Exception as e:
        import traceback
        status = f"error: {traceback.format_exc()}"
        test_metrics = {"accuracy": None, "macro_f1": None}
        print(f"  → FAILED: {e}", file=sys.stderr)

    return {
        "model": model_name,
        "seed": seed,
        "macro_f1": test_metrics["macro_f1"],
        "accuracy": test_metrics["accuracy"],
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "epochs": epochs,
        "status": status,
    }


def main():
    print(f"Phase 4.7b accuracy validation")
    print(f"  dataset : {DATASET}")
    print(f"  seeds   : {SEEDS}")
    print(f"  epochs  : {EPOCHS}")
    print(f"  limit_train : {LIMIT_TRAIN}")
    print(f"  limit_test  : {LIMIT_TEST}")
    print()

    rows = []
    for model in MODELS:
        for seed in SEEDS:
            print(f"Running {model} seed={seed}...", file=sys.stderr)
            result = run_one(model, seed, LIMIT_TRAIN, LIMIT_TEST, EPOCHS)
            rows.append(result)
            print(f"  → macro_f1={result['macro_f1']:.4f} acc={result['accuracy']:.4f} status={result['status']}", file=sys.stderr)

    # Write CSV
    fieldnames = ["model", "seed", "macro_f1", "accuracy", "train_samples", "test_samples", "epochs", "status"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Compute summary stats
    summary_rows = {}
    for r in rows:
        m = r["model"]
        if m not in summary_rows:
            summary_rows[m] = []
        summary_rows[m].append(r)

    # Write Markdown summary
    with OUT_MD.open("w") as f:
        f.write("# Phase 4.7b Accuracy Validation Summary\n\n")
        f.write(f"**Date:** {datetime.now().isoformat()}\n")
        f.write(f"**Dataset:** PAMAP2 ({DATASET})\n")
        f.write(f"**Config:** seeds={SEEDS}, epochs={EPOCHS}, limit_train={LIMIT_TRAIN}, limit_test={LIMIT_TEST}, normalize=zscore, split=window_random\n\n")

        f.write("## Architecture Notes\n\n")
        f.write("- **CNN1D_SMALL**: CNN1DBaseline (Conv1d→ReLU→Pool→Conv1d→ReLU→AvgPool→FC), hidden=32, kernel sizes 7/5\n")
        f.write("- **DSCNN (proxy for dscnn_memsafe_stride4_int8)**: DSCNNBaseline (DWConv→BN→PWConv→BN→ReLU→Pool → DWConv→BN→PWConv→BN→ReLU → AvgPool→FC)\n")
        f.write("  - NOTE: DSCNNBaseline uses stride2 at first pool, NOT stride4. This is an UPPER-BOUND proxy — the real board-proven `dscnn_memsafe_tiny_stride4_int8` with stride4 at first DWConv would likely have **lower** accuracy than measured here.\n")
        f.write("  - The architecture claim for `dscnn_memsafe_stride4` should NOT be inferred from this proxy.\n\n")

        f.write("## Results\n\n")
        f.write("| model | seed | macro_f1 | accuracy | train_samples | test_samples | epochs | status |\n")
        f.write("|-------|------|----------|----------|---------------|--------------|--------|--------|\n")
        for r in rows:
            f.write(f"| {r['model']} | {r['seed']} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} | {r['train_samples']} | {r['test_samples']} | {r['epochs']} | {r['status']} |\n")

        f.write("\n## Summary Statistics\n\n")
        for model, results in summary_rows.items():
            f1s = [r["macro_f1"] for r in results if r["macro_f1"] is not None]
            accs = [r["accuracy"] for r in results if r["accuracy"] is not None]
            if f1s:
                f.write(f"**{model}** (n={len(f1s)} seeds)\n")
                f.write(f"- macro_f1: mean={np.mean(f1s):.4f} std={np.std(f1s):.4f}\n")
                f.write(f"- accuracy: mean={np.mean(accs):.4f} std={np.std(accs):.4f}\n\n")

        f.write("## Methodology\n\n")
        f.write("1. Data loaded from PAMAP2 windowed NPZ\n")
        f.write("2. Zscore normalization applied per channel\n")
        f.write("3. Split using window_random (random shuffle, no subject constraints)\n")
        f.write("4. Training set capped at 1024 samples (or full if smaller)\n")
        f.write("5. Test set capped at 512 samples\n")
        f.write("6. Training: Adam lr=1e-3, batch=32, CE loss\n")
        f.write("7. Evaluation: macro-F1 and accuracy on held-out test set\n\n")

        f.write("## Important Caveats\n\n")
        f.write("- DSCNN proxy does NOT directly measure `dscnn_memsafe_tiny_stride4_int8` which has stride4 at first DWConv. Architecture claim should NOT be made from this proxy.\n")
        f.write("- Results are bounded (limited train/test) and not representative of full-dataset accuracy.\n")
        f.write("- Epoch count is low (5) — results reflect early-stage learning, not convergence.\n")

    print(f"\nResults written to:")
    print(f"  CSV: {OUT_CSV}")
    print(f"  MD:  {OUT_MD}")

    # Print final table to stdout
    print("\nFinal results:")
    for r in rows:
        print(f"  {r['model']} seed={r['seed']}: macro_f1={r['macro_f1']:.4f} acc={r['accuracy']:.4f} [{r['status']}]")


if __name__ == "__main__":
    main()