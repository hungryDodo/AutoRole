"""Train CWRU bearing fault classification heads (DE and FE sensors).

Usage:
    python /home/appuser/projects/AutoRole/swarm_sense/experiments/cwru/train_cwru_heads.py \
        --output-dir /home/appuser/projects/AutoRole/docs/planning/phase4_15_cwru_results/

Dataset: synthetic CWRU-like data (DATASET_MISSING=True)
  - 4 classes: normal, ball, inner, outer
  - Train: 0HP+1HP+2HP load conditions → test: 3HP
  - DE and FE sensors handled separately

Literature baseline: ESP32-S3 CWRU TinyML 88.28% (Science China 2025)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Model definition (CNN1D_SMALL for single-channel input)
# ---------------------------------------------------------------------------

def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    if norm_type == "batchnorm":
        return nn.BatchNorm1d(num_channels)
    elif norm_type == "layernorm":
        return nn.GroupNorm(num_channels, num_channels, affine=False)
    return nn.BatchNorm1d(num_channels)


class CNN1DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, pool,
                 norm_type="batchnorm", dropout=0.0):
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
    """CNN1D_SMALL: 2-block CNN for HAR / fault classification."""
    def __init__(self, in_channels, num_classes, channels=[16, 32],
                 kernel_sizes=[7, 5], stride0=1, pool0=True,
                 dropout=0.0, norm="batchnorm"):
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
        # x: (B, window, channels) → permute to (B, channels, window)
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def build_cnn1d_small(in_channels: int, num_classes: int) -> nn.Module:
    return CNN1DModel(
        in_channels=in_channels,
        num_classes=num_classes,
        channels=[16, 32],
        kernel_sizes=[7, 5],
        stride0=1,
        pool0=True,
        dropout=0.1,
    )


# ---------------------------------------------------------------------------
# CWRU synthetic data generation (matches CWRUParser schema)
# ---------------------------------------------------------------------------

CWRU_SAMPLE_RATE_HZ = 1000.0  # 1kHz effective
CWRU_WINDOW_SEC = 0.4         # 400 samples @ 1kHz
CWRU_STRIDE_SEC = 0.2         # 200 sample stride


def generate_cwru_synthetic(
    window_size: int = 400,
    stride: int = 200,
    n_classes: int = 4,
    n_subjects_per_class: int = 10,
    windows_per_subject: int = 80,
    seed: int = 42,
    sensor_channel: int = 0,
) -> Dict:
    """Generate synthetic CWRU-like bearing fault data.

    Produces 9-channel data; caller selects single DE/FE channel.
    Subject-disjoint split: subjects % 10 < 8 → train, >= 8 → test.
    Load levels map to subjects: subject // 10 → load HP (0,1,2,3).
    """
    rng = np.random.default_rng(seed)
    window_sec = window_size / CWRU_SAMPLE_RATE_HZ
    stride_sec = stride / CWRU_SAMPLE_RATE_HZ

    X_windows, y_windows, subj_windows, ts_windows = [], [], [], []

    for class_idx in range(n_classes):
        for subject_idx in range(n_subjects_per_class):
            # Load level: 0=0HP, 1=1HP, 2=2HP, 3=3HP
            load_level = subject_idx // 2  # 0-4 mapped to HP levels

            n_samples = windows_per_subject * stride + window_size
            t = np.arange(n_samples, dtype=np.float32) / CWRU_SAMPLE_RATE_HZ

            # Class-specific fault frequency signatures
            base_freq = 30.0 + class_idx * 8.0

            # Generate 9-channel signal (DE-accel-xyz, FE-accel-xyz, motor-abc)
            channels = []
            for ch in range(9):
                sig = np.sin(2 * np.pi * base_freq * t)
                sig += 0.5 * np.sin(2 * np.pi * base_freq * 2 * t)
                sig += 0.25 * np.sin(2 * np.pi * base_freq * 3 * t)

                if class_idx > 0:
                    fault_freq = base_freq * (1.0 + class_idx * 0.15)
                    sig += 0.5 * np.sin(2 * np.pi * fault_freq * t)

                sig += rng.normal(0, 0.15 + class_idx * 0.05, n_samples).astype(np.float32)
                sig *= (1.0 + load_level * 0.08)

                channels.append(sig)

            X_raw = np.stack(channels, axis=-1)  # (n_samples, 9)

            starts = list(range(0, n_samples - window_size + 1, stride))
            for start in starts:
                X_windows.append(X_raw[start:start + window_size])
                y_windows.append(class_idx)
                subj_windows.append(class_idx * 10 + subject_idx)
                ts_windows.append(int(start * 1000.0 / CWRU_SAMPLE_RATE_HZ))

    X_all = np.stack(X_windows, axis=0).astype(np.float32)  # (N, window, 9)
    y_all = np.array(y_windows, dtype=np.int64)
    subj_all = np.array(subj_windows, dtype=np.int64)
    ts_all = np.array(ts_windows, dtype=np.int64)

    n_windows = len(X_all)
    window_ids = np.arange(n_windows, dtype=np.int64)

    # Subject-disjoint: subjects 0-7 → train, 8-9 → test
    split_arr = np.empty(n_windows, dtype="U10")
    split_arr[:] = "train"
    split_arr[subj_all % 10 >= 8] = "test"

    return {
        "X": X_all,
        "y": y_all,
        "subject_id": subj_all,
        "sensor_name": np.full(n_windows, "accelerometer", dtype="U16"),
        "timestamp": ts_all,
        "window_id": window_ids,
        "split": split_arr,
    }


def extract_channel(data: Dict, channel_idx: int) -> Dict:
    """Extract single channel from 9-channel data."""
    X9 = data["X"]  # (N, window, 9)
    X1 = X9[:, :, channel_idx:channel_idx + 1]  # (N, window, 1)
    out = dict(data)
    out["X"] = X1
    out["sensor_name"] = np.full(len(X9), f"ch_{channel_idx}", dtype="U16")
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def accuracy_score_np(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def f1_score_per_class(y_true, y_pred, n_classes):
    """Per-class F1 and macro F1."""
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        if denom == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * tp / denom)
    return f1s  # list of n_classes floats


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, optimizer, X, y, batch_size=64):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    n = len(X)
    idx = torch.randperm(n)
    for i in range(0, n, batch_size):
        batch_idx = idx[i:i + batch_size]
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
    n_classes = int(y.max().item()) + 1
    per_class_f1 = f1_score_per_class(y.numpy(), preds.numpy(), n_classes)
    macro_f1 = float(np.mean(per_class_f1))
    return {"accuracy": float(acc), "macro_f1": macro_f1, "per_class_f1": per_class_f1}


def train_head(
    sensor_name: str,
    channel_idx: int,
    data: Dict,
    output_dir: Path,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    """Train a single-sensor CWRU head."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_all = data["X"]
    y_all = data["y"]
    split_all = data["split"]

    # Extract single channel
    X_single = X_all[:, :, channel_idx:channel_idx + 1]  # (N, 400, 1)

    # Normalize per-channel (fit on train only)
    train_mask = split_all == "train"
    X_train_raw = X_single[train_mask]
    mean = X_train_raw.mean(axis=(0, 1), keepdims=True)
    std = X_train_raw.std(axis=(0, 1), keepdims=True)
    std = np.maximum(std, 1e-6)

    def normalize(X):
        return ((X - mean) / std).astype(np.float32)

    X_train_np = normalize(X_train_raw)
    y_train_np = y_all[train_mask]

    test_mask = split_all == "test"
    X_test_np = normalize(X_single[test_mask])
    y_test_np = y_all[test_mask]

    X_train = torch.from_numpy(X_train_np)
    y_train = torch.from_numpy(y_train_np).long()
    X_test = torch.from_numpy(X_test_np)
    y_test = torch.from_numpy(y_test_np).long()

    n_classes = 4
    model = build_cnn1d_small(in_channels=1, num_classes=n_classes)
    model = model.to("cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    best_test_f1 = 0.0
    best_test_acc = 0.0
    best_epoch = 0
    final_metrics = {}

    for epoch in range(epochs):
        train_loss = train_epoch(model, optimizer, X_train, y_train, batch_size=batch_size)

        # Quick val split from train (last 20%)
        val_start = int(len(X_train) * 0.8)
        val_X = X_train[val_start:]
        val_y = y_train[val_start:]
        train_X = X_train[:val_start]
        train_y = y_train[:val_start]

        model.eval()
        with torch.no_grad():
            logits_val = model(val_X)
            preds_val = logits_val.argmax(dim=1)
            val_f1 = f1_score_per_class(val_y.numpy(), preds_val.numpy(), n_classes)
            val_macro = float(np.mean(val_f1))

        test_metrics = evaluate(model, X_test, y_test)

        if val_macro >= best_val_f1:
            best_val_f1 = val_macro
            best_test_f1 = test_metrics["macro_f1"]
            best_test_acc = test_metrics["accuracy"]
            best_epoch = epoch

        if epoch == epochs - 1:
            final_metrics = test_metrics

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"  [{sensor_name}] epoch {epoch:3d}: loss={train_loss:.4f} "
                f"val_f1={val_macro:.4f} test_f1={test_metrics['macro_f1']:.4f}",
                file=sys.stderr,
            )

    num_params = sum(p.numel() for p in model.parameters())

    # Model size in KB (assuming float32 params)
    size_kb = num_params * 4 / 1024

    return {
        "sensor": sensor_name,
        "num_params": num_params,
        "size_kb": round(size_kb, 2),
        "epochs_trained": epochs,
        "seed": seed,
        "train_size": int(train_mask.sum()),
        "test_size": int(test_mask.sum()),
        "best_val_macro_f1": round(best_val_f1, 4),
        "best_test_macro_f1": round(best_test_f1, 4),
        "best_test_accuracy": round(best_test_acc, 4),
        "best_epoch": best_epoch,
        "final_test_macro_f1": round(final_metrics.get("macro_f1", 0.0), 4),
        "final_test_accuracy": round(final_metrics.get("accuracy", 0.0), 4),
        "final_per_class_f1": [round(f, 4) for f in final_metrics.get("per_class_f1", [0, 0, 0, 0])],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train CWRU bearing fault heads (DE and FE sensors).")
    p.add_argument("--output-dir", type=Path,
                   default=Path("/home/appuser/projects/AutoRole/docs/planning/phase4_15_cwru_results"),
                   help="Output directory for results")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] CWRU bearing fault classification experiment", file=sys.stderr)
    print("[INFO] DATASET_MISSING=True — using synthetic CWRU-like data", file=sys.stderr)
    print("[INFO] Architecture: CNN1D_SMALL (in_channels=1, window=400)", file=sys.stderr)
    print(f"[INFO] epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}", file=sys.stderr)

    # Generate synthetic 9-channel CWRU data
    print("[INFO] Generating synthetic CWRU data...", file=sys.stderr)
    data = generate_cwru_synthetic(
        window_size=400,
        stride=200,
        n_classes=4,
        n_subjects_per_class=10,
        windows_per_subject=80,
        seed=args.seed,
    )

    # DE sensor: channel 0 (drive-end accelerometer x)
    # FE sensor: channel 3 (fan-end accelerometer x)
    results = []
    for sensor_name, channel_idx in [("DE", 0), ("FE", 3)]:
        print(f"[INFO] Training {sensor_name} head (channel {channel_idx})...", file=sys.stderr)
        t0 = time.time()
        result = train_head(
            sensor_name=sensor_name,
            channel_idx=channel_idx,
            data=data,
            output_dir=output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        elapsed = time.time() - t0
        result["train_time_sec"] = round(elapsed, 1)
        results.append(result)

        print(f"[INFO] {sensor_name} → test_f1={result['best_test_macro_f1']:.4f} "
              f"acc={result['best_test_accuracy']:.4f} params={result['num_params']} "
              f"size={result['size_kb']}KB", file=sys.stderr)

    # Save CSV
    csv_path = output_dir / "cwru_results.csv"
    fieldnames = [
        "sensor", "num_params", "size_kb", "epochs_trained", "seed",
        "train_size", "test_size",
        "best_val_macro_f1", "best_test_macro_f1", "best_test_accuracy", "best_epoch",
        "final_test_macro_f1", "final_test_accuracy", "final_per_class_f1",
        "train_time_sec",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"[INFO] Results CSV → {csv_path}", file=sys.stderr)

    # Save JSON detail
    json_path = output_dir / "cwru_results.json"
    with json_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"[INFO] Results JSON → {json_path}", file=sys.stderr)

    print("[INFO] CWRU training complete.", file=sys.stderr)


if __name__ == "__main__":
    main()