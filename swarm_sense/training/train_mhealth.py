"""Train baseline HAR models on real MHEALTH data.

Usage:
    python -m swarm_sense.training.train_mhealth \
        --model CNN1D_SMALL \
        --epochs 3 \
        --seed 42 \
        --out docs/planning/phase4_13_workstreams/mhealth/mhealth_results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Model definitions (inline from train_pamap2.py)
# ---------------------------------------------------------------------------

def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "batchnorm":
        return nn.BatchNorm1d(num_channels)
    elif norm_type == "layernorm":
        return nn.GroupNorm(num_channels, num_channels, affine=False)
    return nn.BatchNorm1d(num_channels)


class CNN1DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, pool, norm_type="batchnorm", dropout=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding)
        self.norm = _make_norm(norm_type, out_ch)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class CNN1DModel(nn.Module):
    def __init__(self, in_channels, num_classes, channels=[16, 32], kernel_sizes=[7, 5],
                 stride0=1, pool0=True, dropout=0.0, norm="batchnorm"):
        super().__init__()
        ch0, ch1 = channels[0], channels[1]
        k0, k1 = kernel_sizes[0], kernel_sizes[1]
        self.blocks = nn.ModuleList([
            CNN1DBlock(in_channels, ch0, k0, stride0, pool0, norm, dropout),
            CNN1DBlock(ch0, ch1, k1, 1, False, norm, dropout),
        ])
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch1, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, pool, norm_type="batchnorm", dropout=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.dwconv = nn.Conv1d(in_ch, in_ch, kernel_size, stride=stride, padding=padding, groups=in_ch)
        self.bn1 = _make_norm(norm_type, in_ch)
        self.pwconv = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        self.bn2 = _make_norm(norm_type, out_ch)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.dwconv(x)
        x = self.bn1(x)
        x = self.pwconv(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class DSCNNModel(nn.Module):
    def __init__(self, in_channels, num_classes, hidden_channels=64,
                 kernel_size=7, stride0=2, pool0=True, dropout=0.0, norm="batchnorm",
                 use_block2=False):
        super().__init__()
        ch0 = hidden_channels
        ch1 = hidden_channels * 2
        self.blocks = nn.ModuleList([
            DepthwiseSeparableConv1D(in_channels, ch0, kernel_size, stride0, pool0, norm, dropout),
            DepthwiseSeparableConv1D(ch0, ch1, kernel_size, 1, False, norm, dropout),
        ])
        if use_block2:
            self.blocks.append(
                DepthwiseSeparableConv1D(ch1, ch1, kernel_size, 1, False, norm, dropout)
            )
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        final_ch = ch1 if not use_block2 else ch1
        self.fc = nn.Linear(final_ch, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def build_model(model_name: str, in_channels: int, num_classes: int) -> nn.Module:
    if model_name == "CNN1D_SMALL":
        return CNN1DModel(
            in_channels=in_channels,
            num_classes=num_classes,
            channels=[16, 32],
            kernel_sizes=[7, 5],
            stride0=1,
            pool0=True,
            dropout=0.1,
        )
    elif model_name == "CNN1D_TINY":
        return CNN1DModel(
            in_channels=in_channels,
            num_classes=num_classes,
            channels=[8, 16],
            kernel_sizes=[5, 3],
            stride0=1,
            pool0=True,
            dropout=0.1,
        )
    elif model_name == "dscnn_memsafe_tiny_stride4":
        return DSCNNModel(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_channels=64,
            kernel_size=7,
            stride0=4,
            pool0=True,
            dropout=0.1,
            use_block2=False,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# MHEALTH data loading
# ---------------------------------------------------------------------------

def load_mhealth_real(
    data_root: Path,
    window_size: int = 100,
    stride: int = 50,
    train_subjects: List[int] = None,
    test_subjects: List[int] = None,
    val_subjects: List[int] = None,
    filter_activities: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load real MHEALTH data with subject-disjoint splits."""
    from swarm_sense.datasets.parsers.mhealth import (
        parse_mhealth_raw, MHEALTH_ACTIVITY_NAMES, SAMPLE_RATE_HZ
    )

    raw = parse_mhealth_raw(data_root, filter_activities=filter_activities)

    X_raw = raw["raw_X"]
    y_raw = raw["y"]
    subject_ids = raw["subject_id"]

    # Apply windowing
    all_X, all_y, all_subj = [], [], []

    for subj in sorted(np.unique(subject_ids)):
        mask = subject_ids == subj
        X_subj = X_raw[mask]
        y_subj = y_raw[mask]
        n = len(X_subj)

        if n < window_size:
            print(f"[WARN] Subject {subj} has only {n} samples, skipping", file=sys.stderr)
            continue

        starts = list(range(0, n - window_size + 1, stride))
        for start in starts:
            all_X.append(X_subj[start:start + window_size])
            all_y.append(y_subj[start])
            all_subj.append(subj)

    X_windows = np.stack(all_X, axis=0).astype(np.float32)
    y_windows = np.array(all_y, dtype=np.int64)
    split_subjects = np.array(all_subj, dtype=np.int64)

    # Default splits
    if train_subjects is None:
        train_subjects = [1, 2, 3, 4, 5, 6, 7]
    if test_subjects is None:
        test_subjects = [9]
    if val_subjects is None:
        val_subjects = [8]

    train_mask = np.isin(split_subjects, train_subjects)
    val_mask = np.isin(split_subjects, val_subjects)
    test_mask = np.isin(split_subjects, test_subjects)

    X_train_raw = X_windows[train_mask]
    y_train_raw = y_windows[train_mask]
    X_val_raw = X_windows[val_mask]
    y_val_raw = y_windows[val_mask]
    X_test_raw = X_windows[test_mask]
    y_test_raw = y_windows[test_mask]

    # Z-score normalization fitted on training data only
    mean = X_train_raw.mean(axis=(0, 1), keepdims=True)
    std = X_train_raw.std(axis=(0, 1), keepdims=True)
    std = np.maximum(std, 1e-6)

    def normalize(X):
        return ((X - mean) / std).astype(np.float32)

    X_train = torch.from_numpy(normalize(X_train_raw))
    y_train = torch.from_numpy(y_train_raw).long()
    X_val = torch.from_numpy(normalize(X_val_raw))
    y_val = torch.from_numpy(y_val_raw).long()
    X_test = torch.from_numpy(normalize(X_test_raw))
    y_test = torch.from_numpy(y_test_raw).long()

    return X_train, y_train, X_val, y_val, X_test, y_test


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
        if denom == 0:
            f1s.append(zero_division)
        else:
            f1s.append(2 * tp / denom)
    return float(np.mean(f1s))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, optimizer, X, y, batch_size=32):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    n = len(X)
    idx = torch.randperm(n)
    for i in range(0, n, batch_size):
        batch_idx = idx[i:i+batch_size]
        XB = X[batch_idx]
        yB = y[batch_idx]
        optimizer.zero_grad()
        loss = criterion(model(XB), yB)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(XB)
    return total_loss / n


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = model(X)
    preds = logits.argmax(dim=1)
    acc = accuracy_score_np(y.numpy(), preds.numpy())
    f1 = f1_score_macro_np(y.numpy(), preds.numpy(), zero_division=0)
    return {"accuracy": float(acc), "macro_f1": float(f1)}


def train_model(
    model_name: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int,
    device: str,
    seed: int,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_channels = X_train.shape[2]
    num_classes = int(max(y_test.max(), y_train.max()).item()) + 1

    model = build_model(model_name, in_channels, num_classes)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    best_test_f1 = 0.0
    best_test_acc = 0.0
    best_epoch = 0
    final_test_f1 = 0.0
    final_test_acc = 0.0

    for epoch in range(epochs):
        train_loss = train_epoch(model, optimizer, X_train, y_train, batch_size=32)
        val_metrics = evaluate(model, X_val, y_val)
        test_metrics = evaluate(model, X_test, y_test)

        if val_metrics["macro_f1"] >= best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_test_f1 = test_metrics["macro_f1"]
            best_test_acc = test_metrics["accuracy"]
            best_epoch = epoch

        if epoch == epochs - 1:
            final_test_f1 = test_metrics["macro_f1"]
            final_test_acc = test_metrics["accuracy"]

        print(f"  epoch {epoch:3d}: loss={train_loss:.4f} val_f1={val_metrics['macro_f1']:.4f} test_f1={test_metrics['macro_f1']:.4f}",
              file=sys.stderr)

    num_params = sum(p.numel() for p in model.parameters())

    return {
        "model": model_name,
        "num_params": num_params,
        "epochs_trained": epochs,
        "seed": seed,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "best_val_macro_f1": round(best_val_f1, 4),
        "best_test_macro_f1": round(best_test_f1, 4),
        "best_test_accuracy": round(best_test_acc, 4),
        "best_epoch": best_epoch,
        "final_test_macro_f1": round(final_test_f1, 4),
        "final_test_accuracy": round(final_test_acc, 4),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train baseline HAR models on MHEALTH.")
    p.add_argument("--model", type=str, required=True, choices=["CNN1D_SMALL", "CNN1D_TINY", "dscnn_memsafe_tiny_stride4"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-config", type=Path, default=None, help="YAML config for data paths")
    p.add_argument("--out", type=Path, required=True, help="Output CSV path")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--window-size", type=int, default=100)
    p.add_argument("--stride", type=int, default=50)
    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.data_config is not None:
        import yaml
        with open(args.data_config) as f:
            config = yaml.safe_load(f)
        data_root = Path(config.get("data_dir", ""))
        window_size = config.get("window_size", args.window_size)
        stride = config.get("stride", args.stride)
        train_subjects = config.get("train_subjects", [1, 2, 3, 4, 5, 6, 7])
        test_subjects = config.get("test_subjects", [9])
        val_subjects = config.get("val_subjects", [8])
    else:
        data_root = Path("/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET")
        window_size = args.window_size
        stride = args.stride
        train_subjects = [1, 2, 3, 4, 5, 6, 7]
        test_subjects = [9]
        val_subjects = [8]

    print(f"[INFO] Loading MHEALTH from {data_root}", file=sys.stderr)
    print(f"[INFO] window_size={window_size}, stride={stride}", file=sys.stderr)
    print(f"[INFO] train_subjects={train_subjects}", file=sys.stderr)
    print(f"[INFO] test_subjects={test_subjects}", file=sys.stderr)
    print(f"[INFO] val_subjects={val_subjects}", file=sys.stderr)

    X_train, y_train, X_val, y_val, X_test, y_test = load_mhealth_real(
        data_root=data_root,
        window_size=window_size,
        stride=stride,
        train_subjects=train_subjects,
        test_subjects=test_subjects,
        val_subjects=val_subjects,
        filter_activities=True,
    )
    print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}", file=sys.stderr)
    print(f"[INFO] In channels: {X_train.shape[2]}, Window size: {X_train.shape[1]}, Classes: {int(max(y_test.max(), y_train.max()).item()) + 1}", file=sys.stderr)

    print(f"[INFO] Training {args.model} for {args.epochs} epochs (seed={args.seed})...", file=sys.stderr)
    t0 = time.time()
    result = train_model(
        model_name=args.model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
    )
    elapsed = time.time() - t0
    result["train_time_sec"] = round(elapsed, 1)
    print(f"[INFO] Training complete in {elapsed:.1f}s", file=sys.stderr)
    print(f"[INFO] best_val_f1={result['best_val_macro_f1']:.4f} best_test_f1={result['best_test_macro_f1']:.4f}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(result.keys())
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(result)
    print(f"[INFO] Results written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()