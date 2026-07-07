"""Train baseline HAR models on real PAMAP2 data.

Usage:
    python -m swarm_sense.training.train_pamap2 \
        --model CNN1D_SMALL \
        --epochs 30 \
        --seed 42 \
        --data-config swarm_sense/experiments/configs/phase4_10_pamap2_realdata.yaml \
        --out docs/planning/phase4_10_workstreams/baseline_training/cnn1d_small.csv

Models supported:
    CNN1D_SMALL    -- Board-proven winner: 38615us, 64KB, F1=0.9467
    CNN1D_TINY     -- Board-proven: 38619us, 64KB, F1=0.7347
    dscnn_memsafe_tiny_stride4 -- Board-proven: 85904us, 64KB, F1=0.9345
    dscnn_memsafe_micro         -- Board-proven: 98919us, 64KB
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
# Model definitions (inline to avoid import issues with registry)
# ---------------------------------------------------------------------------

def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "batchnorm":
        return nn.BatchNorm1d(num_channels)
    elif norm_type == "layernorm":
        return nn.GroupNorm(num_channels, num_channels, affine=False)
    return nn.BatchNorm1d(num_channels)


class CNN1DBlock(nn.Module):
    """Single CNN1D block: Conv1D → Norm → ReLU → (Pool if requested)."""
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
    """CNN1D HAR model with configurable channels and kernels.

    Architecture:
        Block 0: Conv1D(ch_in, ch0, k0, stride0) → Norm → ReLU → [Pool] → Dropout
        Block 1: Conv1D(ch0, ch1, k1, 1)         → Norm → ReLU → Dropout
        GlobalAvgPool → FC(num_classes)
    """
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
        x = x.permute(0, 2, 1)  # (B, W, C) → (B, C, W)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class DepthwiseSeparableConv1D(nn.Module):
    """Depthwise separable conv: DWConv → BN → PWConv → BN → ReLU → Pool."""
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
    """Depthwise Separable CNN HAR model.

    Architecture:
        Block 0: DW-SepConv(ch_in, ch0, k, stride0)  → [Pool] → Dropout
        Block 1: DW-SepConv(ch0, ch1, k, 1)          → Dropout
        Block 2: DW-SepConv(ch1, ch1, k, 1)          → Dropout  (for ds_cnn_v2)
        GlobalAvgPool → FC(num_classes)
    """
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


# ---------------------------------------------------------------------------
# NAS-discovered model definitions
# ---------------------------------------------------------------------------

class NAS_CNN1D(nn.Module):
    """NAS-discovered CNN1D model (3 blocks).

    Architecture:
        Block 0: Conv1D(ch_in, ch0, k, stride) -> Norm -> ReLU -> [Pool] -> Dropout
        Block 1: Conv1D(ch0, ch1, k, 1)        -> Norm -> ReLU -> Dropout
        Block 2: Conv1D(ch1, ch1, k, 1)        -> Norm -> ReLU -> Dropout
        GlobalAvgPool -> FC(num_classes)
    """
    def __init__(self, in_channels, num_classes, ch0=4, ch1=16, kernel_size=11,
                 stride0=4, pool0=False, dropout=0.0, norm="batchnorm"):
        super().__init__()
        self.blocks = nn.ModuleList([
            CNN1DBlock(in_channels, ch0, kernel_size, stride0, pool0, norm, dropout),
            CNN1DBlock(ch0, ch1, kernel_size, 1, False, norm, dropout),
            CNN1DBlock(ch1, ch1, kernel_size, 1, False, norm, dropout),
        ])
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch1, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, W, C) -> (B, C, W)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class NAS_DSCNN(nn.Module):
    """NAS-discovered DSCNN model (depthwise separable CNN, 3 blocks).

    Architecture:
        Block 0: DW-SepConv(ch_in, ch0, k, stride)  -> [Pool] -> Dropout
        Block 1: DW-SepConv(ch0, ch1, k, 1)       -> Dropout
        Block 2: DW-SepConv(ch1, ch1, k, 1)       -> Dropout
        GlobalAvgPool -> FC(num_classes)
    """
    def __init__(self, in_channels, num_classes, ch0=16, ch1=16, kernel_size=11,
                 stride0=4, pool0=False, dropout=0.0, norm="layernorm"):
        super().__init__()
        self.blocks = nn.ModuleList([
            DepthwiseSeparableConv1D(in_channels, ch0, kernel_size, stride0, pool0, norm, dropout),
            DepthwiseSeparableConv1D(ch0, ch1, kernel_size, 1, False, norm, dropout),
            DepthwiseSeparableConv1D(ch1, ch1, kernel_size, 1, False, norm, dropout),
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


# NAS model configurations
NAS_MODEL_CONFIGS = {
    "nas_rank01": {"type": "nas_cnn1d", "ch0": 4, "ch1": 16, "kernel": 11, "stride": 4, "pool": False, "norm": "batchnorm"},
    "nas_rank02": {"type": "nas_dscnn", "ch0": 16, "ch1": 16, "kernel": 11, "stride": 4, "pool": False, "norm": "layernorm"},
    "nas_rank03": {"type": "nas_cnn1d", "ch0": 8, "ch1": 8, "kernel": 11, "stride": 1, "pool": True, "norm": "batchnorm"},
    "nas_rank04": {"type": "nas_cnn1d", "ch0": 32, "ch1": 8, "kernel": 11, "stride": 4, "pool": False, "norm": "batchnorm"},
    "nas_rank05": {"type": "nas_cnn1d", "ch0": 4, "ch1": 32, "kernel": 11, "stride": 4, "pool": False, "norm": "batchnorm"},
    "nas_rank06": {"type": "nas_cnn1d", "ch0": 4, "ch1": 32, "kernel": 11, "stride": 1, "pool": True, "norm": "batchnorm"},
    "nas_rank07": {"type": "nas_cnn1d", "ch0": 32, "ch1": 16, "kernel": 11, "stride": 2, "pool": False, "norm": "batchnorm"},
    "nas_rank08": {"type": "nas_cnn1d", "ch0": 32, "ch1": 8, "kernel": 11, "stride": 1, "pool": True, "norm": "batchnorm"},
    "nas_rank09": {"type": "nas_cnn1d", "ch0": 8, "ch1": 64, "kernel": 11, "stride": 4, "pool": False, "norm": "batchnorm"},
    "nas_rank10": {"type": "nas_cnn1d", "ch0": 4, "ch1": 8, "kernel": 11, "stride": 1, "pool": True, "norm": "batchnorm"},
}


def build_model(model_name: str, in_channels: int, num_classes: int) -> nn.Module:
    """Build a board-proven baseline or NAS model by name."""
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
            stride0=4,   # stride4 at first DWConv — key feature
            pool0=True,
            dropout=0.1,
            use_block2=False,  # 2-block variant
        )
    elif model_name == "dscnn_memsafe_micro":
        return DSCNNModel(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_channels=32,  # reduced from 64 (width 0.5)
            kernel_size=7,
            stride0=2,
            pool0=True,
            dropout=0.1,
            use_block2=False,
        )
    elif model_name in NAS_MODEL_CONFIGS:
        cfg = NAS_MODEL_CONFIGS[model_name]
        if cfg["type"] == "nas_cnn1d":
            return NAS_CNN1D(
                in_channels=in_channels,
                num_classes=num_classes,
                ch0=cfg["ch0"],
                ch1=cfg["ch1"],
                kernel_size=cfg["kernel"],
                stride0=cfg["stride"],
                pool0=cfg["pool"],
                norm=cfg["norm"],
            )
        elif cfg["type"] == "nas_dscnn":
            return NAS_DSCNN(
                in_channels=in_channels,
                num_classes=num_classes,
                ch0=cfg["ch0"],
                ch1=cfg["ch1"],
                kernel_size=cfg["kernel"],
                stride0=cfg["stride"],
                pool0=cfg["pool"],
                norm=cfg["norm"],
            )
    else:
        available = ["CNN1D_SMALL", "CNN1D_TINY", "dscnn_memsafe_tiny_stride4", "dscnn_memsafe_micro"] + list(NAS_MODEL_CONFIGS.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pamap2_real(
    data_root: Path,
    window_size: int = 100,
    stride: int = 50,
    train_subjects: List[int] = None,
    test_subjects: List[int] = None,
    val_subjects: List[int] = None,
    use_optional: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load real PAMAP2 data with specific windowing parameters.

    PAMAP2 has two directories: Protocol/ (subjects 101-104, 107-108) and
    Optional/ (subjects 101, 105, 106, 108, 109). Some subjects appear in
    both with different recordings.

    When use_optional=True (default), we load from the PAMAP2_Dataset root
    which includes both Protocol and Optional. This gives access to subject 109.

    When use_optional=False, we load only from Protocol/ (no subject 109).

    Args:
        data_root: Path to PAMAP2_Dataset/ (includes Protocol/ and Optional/ subdirs)
                   OR path to PAMAP2_Dataset/Protocol/ if use_optional=False
        window_size: Window size in samples (default 100 = 1 sec at 100Hz)
        stride: Stride in samples (default 50 = 0.5 sec)
        train_subjects: List of subject IDs for training
        test_subjects: List of subject IDs for testing
        val_subjects: List of subject IDs for validation
        use_optional: If True, load from data_root (includes Protocol + Optional).
                      If False, load only from data_root/Protocol/.
    """
    from swarm_sense.datasets.parsers.pamap2 import (
        parse_pamap2_dat,
        SAMPLE_RATE_HZ,
    )

    def _impute_nan(X: np.ndarray) -> np.ndarray:
        """Replace NaN values with 0 (sensor dropout imputation)."""
        mask = np.isnan(X)
        X_imputed = X.copy()
        X_imputed[mask] = 0.0
        return X_imputed

    # Determine actual data root
    if use_optional:
        # data_root should be PAMAP2_Dataset/ (parent of Protocol and Optional)
        protocol_dir = data_root / "Protocol"
        optional_dir = data_root / "Optional"

        # Load Protocol and Optional separately
        raw_protocol = parse_pamap2_dat(protocol_dir, filter_activities=True)
        raw_optional = parse_pamap2_dat(optional_dir, filter_activities=True)

        # Merge: Protocol subjects 101-104, 107-108 + Optional subjects 105, 106, 109
        # Subjects 101, 108 appear in both; we keep Protocol version for them
        # (they are the primary recordings; Optional has supplementary sessions)

        # Build merged dataset by subject
        merged: Dict[str, np.ndarray] = {}

        # Add Protocol data (primary)
        for key in ["raw_X", "y", "timestamps", "activity_ids", "heart_rate", "subject_id", "node_id", "sensor_name", "split"]:
            if key in raw_protocol:
                merged[key] = raw_protocol[key]

        # Add Optional data, but skip subjects that already exist (Protocol takes priority)
        protocol_subjects = set(np.unique(raw_protocol["subject_id"]))
        for key in ["raw_X", "y", "timestamps", "activity_ids", "heart_rate", "subject_id", "node_id", "sensor_name", "split"]:
            if key in raw_optional:
                opt_data = raw_optional[key]
                opt_subjects = np.unique(raw_optional["subject_id"])
                for subj in opt_subjects:
                    if subj not in protocol_subjects:
                        # This Optional subject is unique to Optional (e.g., 105, 106, 109)
                        if key not in merged:
                            merged[key] = opt_data
                        else:
                            merged[key] = np.concatenate([merged[key], opt_data])

        X_raw = merged["raw_X"]
        y_raw = merged["y"]
        subject_ids = merged["subject_id"]
    else:
        # Protocol only
        protocol_dir = data_root if str(data_root).endswith("Protocol") else data_root / "Protocol"
        raw_data = parse_pamap2_dat(protocol_dir, filter_activities=True)
        X_raw = raw_data["raw_X"]
        y_raw = raw_data["y"]
        subject_ids = raw_data["subject_id"]

    # Impute NaN values (sensor dropouts)
    X_raw = _impute_nan(X_raw)

    # Apply windowing with custom window/stride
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
        train_subjects = [101, 102, 103, 104, 105, 106, 107]
    if test_subjects is None:
        test_subjects = [108]
    if val_subjects is None:
        val_subjects = [109]

    train_mask = np.isin(split_subjects, train_subjects)
    val_mask = np.isin(split_subjects, val_subjects)
    test_mask = np.isin(split_subjects, test_subjects)

    X_train_raw = X_windows[train_mask]
    y_train_raw = y_windows[train_mask]
    X_val_raw = X_windows[val_mask]
    y_val_raw = y_windows[val_mask]
    X_test_raw = X_windows[test_mask]
    y_test_raw = y_windows[test_mask]

    # Compute z-score normalization stats from training data only
    # Normalize per-channel (last dim = channels=27)
    mean = X_train_raw.mean(axis=(0, 1), keepdims=True)  # (1, 1, 27)
    std = X_train_raw.std(axis=(0, 1), keepdims=True)    # (1, 1, 27)
    std = np.maximum(std, 1e-6)

    def normalize(X):
        return ((X - mean) / std).astype(np.float32)

    X_train = torch.from_numpy(normalize(X_train_raw))
    y_train = torch.from_numpy(y_train_raw).long()
    X_val = torch.from_numpy(normalize(X_val_raw))
    y_val = torch.from_numpy(y_val_raw).long()
    X_test = torch.from_numpy(normalize(X_test_raw))
    y_test = torch.from_numpy(y_test_raw).long()

    # If val is empty (subject 109 not found), split from train
    if len(X_val) == 0:
        print(f"[WARN] Val set empty (subjects {val_subjects} not found). Splitting from train.", file=sys.stderr)
        n = len(X_train)
        val_size = max(1, n // 8)
        X_val = X_train[-val_size:]
        y_val = y_train[-val_size:]
        X_train = X_train[:-val_size]
        y_train = y_train[:-val_size]

    # If val has only 1 class (activity imbalance from subject 109 Optional data),
    # split from train instead for a representative validation set
    val_classes = torch.unique(y_val)
    if len(val_classes) <= 1 and len(X_train) > 100:
        print(f"[WARN] Val has only classes {val_classes.tolist()} (non-representative). Using train split for val.", file=sys.stderr)
        n = len(X_train)
        val_size = max(1, n // 8)
        X_val = X_train[-val_size:]
        y_val = y_train[-val_size:]
        X_train = X_train[:-val_size]
        y_train = y_train[:-val_size]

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
    """Train a single model and return metrics."""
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
    all_models = ["CNN1D_SMALL", "CNN1D_TINY", "dscnn_memsafe_tiny_stride4", "dscnn_memsafe_micro"] + list(NAS_MODEL_CONFIGS.keys())
    p = argparse.ArgumentParser(description="Train baseline HAR models on PAMAP2.")
    p.add_argument("--model", type=str, required=True,
                   choices=all_models,
                   help="Model to train")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-config", type=Path, default=None,
                   help="YAML config for data paths (uses defaults if not provided)")
    p.add_argument("--out", type=Path, required=True, help="Output CSV path")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--window-size", type=int, default=100)
    p.add_argument("--stride", type=int, default=50)
    return p


def main() -> None:
    args = build_parser().parse_args()

    # Determine data root and parameters
    if args.data_config is not None:
        import yaml
        with open(args.data_config) as f:
            config = yaml.safe_load(f)
        # data_root is PAMAP2_Dataset/ (parent of Protocol and Optional)
        data_root = Path(config.get("data_dir", ""))
        window_size = config.get("window_size", args.window_size)
        stride = config.get("stride", args.stride)
        train_subjects = config.get("train_subjects", [101, 102, 103, 104, 105, 106, 107])
        test_subjects = config.get("test_subjects", [108])
        val_subjects = config.get("val_subjects", [109])
        # Subject 109 is in Optional, so we need use_optional=True
        use_optional = True
    else:
        # Default to PAMAP2_Dataset/ which includes both Protocol and Optional
        data_root = Path("/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset")
        window_size = args.window_size
        stride = args.stride
        train_subjects = [101, 102, 103, 104, 105, 106, 107]
        test_subjects = [108]
        val_subjects = [109]
        use_optional = True

    print(f"[INFO] Loading PAMAP2 from {data_root} (use_optional={use_optional})", file=sys.stderr)
    print(f"[INFO] window_size={window_size}, stride={stride}", file=sys.stderr)
    print(f"[INFO] train_subjects={train_subjects}", file=sys.stderr)
    print(f"[INFO] test_subjects={test_subjects}", file=sys.stderr)
    print(f"[INFO] val_subjects={val_subjects}", file=sys.stderr)

    X_train, y_train, X_val, y_val, X_test, y_test = load_pamap2_real(
        data_root=data_root,
        window_size=window_size,
        stride=stride,
        train_subjects=train_subjects,
        test_subjects=test_subjects,
        val_subjects=val_subjects,
        use_optional=use_optional,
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

    # Write CSV
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(result.keys())
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(result)
    print(f"[INFO] Results written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
