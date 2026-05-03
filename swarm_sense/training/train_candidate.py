"""Train NAS candidates on PAMAP2 (or smoke if unavailable).

Usage:
    python -m swarm_sense.training.train_candidate \
        --candidates docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv \
        --top-k 10 \
        --dataset pamap2 \
        --epochs 20 \
        --out docs/planning/phase4_9_workstreams/nas_train/phase4_9_training_results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Candidate config structures
# ---------------------------------------------------------------------------

@dataclass
class CandidateConfig:
    rank: int
    score: float
    architecture_family: str
    num_blocks: int
    channels_block0: int
    channels_block1: int
    kernel_size: int
    stride_block0: int
    pool_after_block0: bool
    depthwise_separable: bool
    tcn_dilation_pattern: List[int]
    dropout_rate: float
    normalization: str
    peak_kb: float
    expressiveness: float
    latency_surrogate: float
    risk_level: str
    memory_blocked: bool


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

class CNN1DBlock(nn.Module):
    """Single CNN1D block: Conv1D → Norm → ReLU → (Pool if requested)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        pool: bool,
        norm_type: str,
        dropout: float,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.norm = _make_norm(norm_type, out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class NAS_CNN1D(nn.Module):
    """NAS-discovered CNN1D model.

    Architecture:
        Block 0: Conv1D(ch_in, ch0, k, stride) → Norm → ReLU → [Pool] → Dropout
        Block 1: Conv1D(ch0, ch1, k, 1)        → Norm → ReLU → Dropout
        Block 2: Conv1D(ch1, ch1, k, 1)        → Norm → ReLU → Dropout
        GlobalAvgPool → FC(num_classes)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_blocks: int,
        channels_block0: int,
        channels_block1: int,
        kernel_size: int,
        stride_block0: int,
        pool_after_block0: bool,
        dropout_rate: float,
        normalization: str,
    ):
        super().__init__()
        ch0 = channels_block0
        ch1 = channels_block1

        self.blocks = nn.ModuleList()

        # Block 0
        self.blocks.append(
            CNN1DBlock(in_channels, ch0, kernel_size, stride_block0, pool_after_block0, normalization, dropout_rate)
        )

        # Block 1
        self.blocks.append(
            CNN1DBlock(ch0, ch1, kernel_size, 1, False, normalization, dropout_rate)
        )

        # Block 2
        self.blocks.append(
            CNN1DBlock(ch1, ch1, kernel_size, 1, False, normalization, dropout_rate)
        )

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch1, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, W, C) → (B, C, W)
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class DepthwiseSeparableConv1D(nn.Module):
    """Depthwise separable conv: DWConv → BN → PWConv → BN → ReLU → Pool."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        pool: bool,
        norm_type: str,
        dropout: float,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.dwconv = nn.Conv1d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels)
        self.bn1 = _make_norm(norm_type, in_channels)
        self.pwconv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn2 = _make_norm(norm_type, out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dwconv(x)
        x = self.bn1(x)
        x = self.pwconv(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class NAS_DSCNN(nn.Module):
    """NAS-discovered DSCNN model (depthwise separable CNN).

    Architecture:
        Block 0: DW-SepConv(ch_in, ch0, k, stride)  → [Pool] → Dropout
        Block 1: DW-SepConv(ch0, ch1, k, 1)       → Dropout
        Block 2: DW-SepConv(ch1, ch1, k, 1)       → Dropout
        GlobalAvgPool → FC(num_classes)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_blocks: int,
        channels_block0: int,
        channels_block1: int,
        kernel_size: int,
        stride_block0: int,
        pool_after_block0: bool,
        dropout_rate: float,
        normalization: str,
    ):
        super().__init__()
        ch0 = channels_block0
        ch1 = channels_block1

        self.blocks = nn.ModuleList()

        # Block 0
        self.blocks.append(
            DepthwiseSeparableConv1D(in_channels, ch0, kernel_size, stride_block0, pool_after_block0, normalization, dropout_rate)
        )

        # Block 1
        self.blocks.append(
            DepthwiseSeparableConv1D(ch0, ch1, kernel_size, 1, False, normalization, dropout_rate)
        )

        # Block 2
        self.blocks.append(
            DepthwiseSeparableConv1D(ch1, ch1, kernel_size, 1, False, normalization, dropout_rate)
        )

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch1, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class NAS_MLP(nn.Module):
    """NAS-discovered MLP model (simple feedforward on flattened window)."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int,
        num_blocks: int,
        dropout_rate: float,
        normalization: str,
    ):
        super().__init__()
        self.flatten = nn.Flatten()

        layers = []
        prev_dim = in_features
        # Use hidden_dim for each block's hidden layer
        for _ in range(num_blocks):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(_make_activation(normalization))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(prev_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.body(x)
        return self.fc(x)


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    """Build normalization layer.

    For LayerNorm we use ChannelNorm (GroupNorm with G=num_channels) which
    normalizes across the channel dimension for 3D tensor (B, C, T).
    """
    if norm_type == "batchnorm":
        return nn.BatchNorm1d(num_channels)
    elif norm_type == "layernorm":
        # GroupNorm with G=num_channels → each channel is its own group
        # Input shape is (B, C, T); GroupNorm normalizes over T within each channel
        return nn.GroupNorm(num_channels, num_channels, affine=False)
    elif norm_type == "none" or norm_type == "none":
        return nn.Identity()
    else:
        return nn.BatchNorm1d(num_channels)


def _make_activation(norm_type: str) -> nn.Module:
    """Activation paired with normalization type convention."""
    return nn.ReLU()


def build_nas_model(
    cfg: CandidateConfig,
    in_channels: int,
    window_size: int,
    num_classes: int,
) -> nn.Module:
    """Build a NAS model from candidate config."""
    if cfg.architecture_family == "CNN1D":
        return NAS_CNN1D(
            in_channels=in_channels,
            num_classes=num_classes,
            num_blocks=cfg.num_blocks,
            channels_block0=cfg.channels_block0,
            channels_block1=cfg.channels_block1,
            kernel_size=cfg.kernel_size,
            stride_block0=cfg.stride_block0,
            pool_after_block0=cfg.pool_after_block0,
            dropout_rate=cfg.dropout_rate,
            normalization=cfg.normalization,
        )
    elif cfg.architecture_family == "DSCNN":
        return NAS_DSCNN(
            in_channels=in_channels,
            num_classes=num_classes,
            num_blocks=cfg.num_blocks,
            channels_block0=cfg.channels_block0,
            channels_block1=cfg.channels_block1,
            kernel_size=cfg.kernel_size,
            stride_block0=cfg.stride_block0,
            pool_after_block0=cfg.pool_after_block0,
            dropout_rate=cfg.dropout_rate,
            normalization=cfg.normalization,
        )
    elif cfg.architecture_family == "MLP":
        # MLP in_features = channels * window_size
        # hidden_dim: use channels_block0 as hidden dim
        in_features = in_channels * window_size
        return NAS_MLP(
            in_features=in_features,
            num_classes=num_classes,
            hidden_dim=cfg.channels_block0,
            num_blocks=cfg.num_blocks,
            dropout_rate=cfg.dropout_rate,
            normalization=cfg.normalization,
        )
    else:
        raise ValueError(f"Unknown architecture family: {cfg.architecture_family}")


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
# Data loading
# ---------------------------------------------------------------------------

def load_pamap2_smoke(
    in_channels: int = 27,
    window_size: int = 512,
    num_classes: int = 12,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic PAMAP2-like smoke data for quick validation."""
    rng = np.random.default_rng(seed)

    # Approximate PAMAP2 subject split: 4 subjects for train, 1 for test
    # Window count: ~150 windows per subject at 5.12s window / 2.56s stride
    windows_per_subject = 150
    n_subjects_train = 4
    n_subjects_test = 1

    n_train = windows_per_subject * n_subjects_train
    n_test = windows_per_subject * n_subjects_test

    X_train = rng.normal(0, 1, (n_train, window_size, in_channels)).astype(np.float32)
    y_train = rng.integers(0, num_classes, size=n_train, dtype=np.int64)

    X_test = rng.normal(0, 1, (n_test, window_size, in_channels)).astype(np.float32)
    y_test = rng.integers(0, num_classes, size=n_test, dtype=np.int64)

    # Val split from train
    val_size = n_train // 8
    X_val = X_train[:val_size]
    y_val = y_train[:val_size]
    X_train = X_train[val_size:]
    y_train = y_train[val_size:]

    return (
        torch.from_numpy(X_train),
        torch.from_numpy(y_train).long(),
        torch.from_numpy(X_val),
        torch.from_numpy(y_val).long(),
        torch.from_numpy(X_test),
        torch.from_numpy(y_test).long(),
    )


def load_pamap2_real(
    fixtures_path: Path,
    window_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load real PAMAP2 data from fixtures."""
    from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

    data = parse_pamap2(fixtures_path, window_sec=window_size / 100.0, stride_sec=window_size / 200.0)

    X = torch.from_numpy(data["X"])
    y = torch.from_numpy(data["y"]).long()
    split = data["split"]

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]

    # No val split in PAMAP2 fixture, split train
    if val_mask.sum() > 0:
        X_val = X[val_mask]
        y_val = y[val_mask]
    else:
        val_size = len(X_train) // 8
        X_val = X_train[:val_size]
        y_val = y_train[:val_size]
        X_train = X_train[val_size:]
        y_train = y_train[val_size:]

    return X_train, y_train, X_val, y_val, X_test, y_test


def load_data(
    dataset: str,
    fixtures_path: Optional[Path],
    smoke_mode: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load train/val/test splits."""
    if smoke_mode or dataset == "synthetic":
        return load_pamap2_smoke()

    if dataset == "pamap2":
        if fixtures_path is None:
            fixtures_path = Path("swarm_sense/datasets/fixtures/pamap2_tiny")
        if not fixtures_path.exists():
            print(f"[WARN] PAMAP2 fixtures not found at {fixtures_path}, falling back to smoke mode", file=sys.stderr)
            return load_pamap2_smoke()
        try:
            return load_pamap2_real(fixtures_path)
        except Exception as e:
            print(f"[WARN] Failed to load real PAMAP2: {e}, falling back to smoke mode", file=sys.stderr)
            return load_pamap2_smoke()

    raise ValueError(f"Unknown dataset: {dataset}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, optimizer, X, y, batch_size=32):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    n = len(X)
    for i in range(0, n, batch_size):
        XB = X[i:i+batch_size]
        yB = y[i:i+batch_size]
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


def train_candidate(
    cfg: CandidateConfig,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int,
    device: str,
    smoke_mode: bool,
) -> Dict:
    """Train a single candidate and return metrics."""
    in_channels = X_train.shape[2]
    window_size = X_train.shape[1]
    num_classes = int(max(y_test.max(), y_train.max()).item()) + 1

    model = build_nas_model(cfg, in_channels, window_size, num_classes)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_f1 = 0.0
    best_test_f1 = 0.0
    best_test_acc = 0.0
    final_test_f1 = 0.0
    final_test_acc = 0.0

    for epoch in range(epochs):
        train_loss = train_epoch(model, optimizer, X_train, y_train)
        val_metrics = evaluate(model, X_val, y_val)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            # Re-evaluate on test with best model
            best_metrics = evaluate(model, X_test, y_test)
            best_test_f1 = best_metrics["macro_f1"]
            best_test_acc = best_metrics["accuracy"]

        if epoch == epochs - 1:
            final_metrics = evaluate(model, X_test, y_test)
            final_test_f1 = final_metrics["macro_f1"]
            final_test_acc = final_metrics["accuracy"]

    num_params = sum(p.numel() for p in model.parameters())

    return {
        "rank": cfg.rank,
        "architecture_family": cfg.architecture_family,
        "num_blocks": cfg.num_blocks,
        "channels_block0": cfg.channels_block0,
        "channels_block1": cfg.channels_block1,
        "kernel_size": cfg.kernel_size,
        "stride_block0": cfg.stride_block0,
        "pool_after_block0": cfg.pool_after_block0,
        "depthwise_separable": cfg.depthwise_separable,
        "tcn_dilation_pattern": str(cfg.tcn_dilation_pattern),
        "dropout_rate": cfg.dropout_rate,
        "normalization": cfg.normalization,
        "score": cfg.score,
        "num_params": num_params,
        "epochs_trained": epochs,
        "smoke_mode": smoke_mode,
        "best_val_macro_f1": round(best_val_f1, 4),
        "best_test_macro_f1": round(best_test_f1, 4),
        "best_test_accuracy": round(best_test_acc, 4),
        "final_test_macro_f1": round(final_test_f1, 4),
        "final_test_accuracy": round(final_test_acc, 4),
        "invalid_for_accuracy": smoke_mode,
    }


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def load_candidates(csv_path: Path, top_k: int) -> List[CandidateConfig]:
    """Load top-k candidates from the NAS zero-shot CSV."""
    candidates = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cfg = CandidateConfig(
                rank=int(row["rank"]),
                score=float(row["score"]),
                architecture_family=row["architecture_family"],
                num_blocks=int(row["num_blocks"]),
                channels_block0=int(row["channels_block0"]),
                channels_block1=int(row["channels_block1"]),
                kernel_size=int(row["kernel_size"]),
                stride_block0=int(row["stride_block0"]),
                pool_after_block0=row["pool_after_block0"] == "True",
                depthwise_separable=row["depthwise_separable"] == "True",
                tcn_dilation_pattern=json.loads(row["tcn_dilation_pattern"]),
                dropout_rate=float(row["dropout_rate"]),
                normalization=row["normalization"],
                peak_kb=float(row["peak_kb"]),
                expressiveness=float(row["expressiveness"]),
                latency_surrogate=float(row["latency_surrogate"]),
                risk_level=row["risk_level"],
                memory_blocked=row["memory_blocked"] == "True",
            )
            candidates.append(cfg)
            if len(candidates) >= top_k:
                break
    return candidates


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    candidates_path: Path,
    top_k: int,
    dataset: str,
    epochs: int,
    out_path: Path,
    fixtures_path: Optional[Path] = None,
    device: str = "cpu",
    smoke_mode: Optional[bool] = None,
):
    candidates = load_candidates(candidates_path, top_k)
    print(f"[INFO] Loaded {len(candidates)} candidates from {candidates_path}")

    # Determine smoke mode
    if smoke_mode is None:
        if fixtures_path and fixtures_path.exists():
            smoke_mode = False
        elif dataset != "pamap2":
            smoke_mode = True
        else:
            default_fixtures = Path("swarm_sense/datasets/fixtures/pamap2_tiny")
            smoke_mode = not default_fixtures.exists()

    print(f"[INFO] Smoke mode: {smoke_mode}")
    print(f"[INFO] Dataset: {dataset}, Epochs: {epochs}")

    # Load data once
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(
        dataset, fixtures_path, smoke_mode
    )
    print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"[INFO] In channels: {X_train.shape[2]}, Window size: {X_train.shape[1]}, Classes: {int(max(y_test.max(), y_train.max()).item()) + 1}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for i, cfg in enumerate(candidates):
        print(f"[{i+1}/{len(candidates)}] Training rank={cfg.rank} {cfg.architecture_family}...", file=sys.stderr)
        t0 = time.time()
        result = train_candidate(
            cfg=cfg,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            epochs=epochs,
            device=device,
            smoke_mode=smoke_mode,
        )
        elapsed = time.time() - t0
        result["train_time_sec"] = round(elapsed, 1)
        results.append(result)
        print(f"[{i+1}/{len(candidates)}] rank={cfg.rank} val_f1={result['best_val_macro_f1']:.4f} test_f1={result['best_test_macro_f1']:.4f} ({elapsed:.1f}s)", file=sys.stderr)

    # Write CSV
    fieldnames = [
        "rank", "architecture_family", "num_blocks",
        "channels_block0", "channels_block1",
        "kernel_size", "stride_block0", "pool_after_block0",
        "depthwise_separable", "tcn_dilation_pattern",
        "dropout_rate", "normalization",
        "score", "num_params", "epochs_trained",
        "smoke_mode", "invalid_for_accuracy",
        "best_val_macro_f1", "best_test_macro_f1", "best_test_accuracy",
        "final_test_macro_f1", "final_test_accuracy",
        "train_time_sec",
    ]

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: r[k] for k in fieldnames}
            writer.writerow(row)

    print(f"[INFO] Results written to {out_path}")
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train NAS candidates on PAMAP2.")
    p.add_argument("--candidates", type=Path, required=True, help="Path to top50_candidates.csv")
    p.add_argument("--top-k", type=int, default=10, help="Number of top candidates to train")
    p.add_argument("--dataset", type=str, default="pamap2", choices=["pamap2", "synthetic"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", type=Path, required=True, help="Output CSV path")
    p.add_argument("--fixtures", type=Path, default=None, help="PAMAP2 fixtures path")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--smoke", dest="smoke", action="store_true", default=None,
                   help="Force smoke mode")
    p.add_argument("--no-smoke", dest="smoke", action="store_false", default=None,
                   help="Disable smoke mode")
    return p


def main() -> None:
    args = build_parser().parse_args()
    run(
        candidates_path=args.candidates,
        top_k=args.top_k,
        dataset=args.dataset,
        epochs=args.epochs,
        out_path=args.out,
        fixtures_path=args.fixtures,
        device=args.device,
        smoke_mode=args.smoke,
    )


if __name__ == "__main__":
    main()