"""Model family experiment runner CLI.

Smoke-test model training and evaluation on Phase 1 NPZ output.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
        if denom == 0:
            f1s.append(zero_division)
        else:
            f1s.append(2 * tp / denom)
    return float(np.mean(f1s))

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from swarm_sense.models.registry import list_models


def build_model(model_name: str, in_channels: int, window_size: int, num_classes: int) -> nn.Module:
    if model_name == "mlp":
        return MLPBaseline(in_features=in_channels * window_size, num_classes=num_classes)
    elif model_name == "cnn1d":
        return CNN1DBaseline(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "dscnn":
        return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}. Available: {list_models()}")


def torch_data(data):
    """Convert WindowedData to torch tensors."""
    return {
        "X": torch.from_numpy(data.X),
        "y": torch.from_numpy(data.y).long(),
    }


def train_epoch(model, optimizer, X, y):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    batch_size = 32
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


def run(
    data_path: Path,
    model_name: str,
    epochs: int,
    out_dir: Path,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load data
    data = load_npz(data_path)
    train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1)

    X_train = torch_data(train_data)["X"]
    y_train = torch_data(train_data)["y"]
    X_val = torch_data(val_data)["X"]
    y_val = torch_data(val_data)["y"]
    X_test = torch_data(test_data)["X"]
    y_test = torch_data(test_data)["y"]

    in_channels = data.X.shape[2]
    window_size = data.X.shape[1]
    num_classes = int(max(data.y) + 1)

    model = build_model(model_name, in_channels, window_size, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    results = {
        "model": model_name,
        "data": str(data_path),
        "epochs": epochs,
        "num_params": sum(p.numel() for p in model.parameters()),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "in_channels": in_channels,
        "window_size": window_size,
        "num_classes": num_classes,
        "seed": seed,
    }

    for epoch in range(epochs):
        train_loss = train_epoch(model, optimizer, X_train, y_train)
        val_metrics = evaluate(model, X_val, y_val)
        print(f"epoch {epoch+1}/{epochs} loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.3f} val_f1={val_metrics['macro_f1']:.3f}", file=sys.stderr)

    test_metrics = evaluate(model, X_test, y_test)
    results.update({"test_" + k: v for k, v in test_metrics.items()})

    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "metrics.json"
    with result_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"model": model_name, "metrics": str(result_path)}, indent=2))
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SwarmSense model family smoke runner.")
    p.add_argument("--data", type=Path, required=True, help="Path to NPZ from preprocess")
    p.add_argument("--model", required=True, choices=["mlp", "cnn1d", "dscnn"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    run(data_path=args.data, model_name=args.model, epochs=args.epochs, out_dir=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
