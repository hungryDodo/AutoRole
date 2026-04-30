"""Rate-distortion experiment runner.

Evaluates multiple representations under varying bit budgets.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from .extractor import get_extractor, list_representations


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


@torch.no_grad()
def evaluate_representation(rep_name: str, rep_data: np.ndarray, y_true: np.ndarray, num_classes: int, top_k: int = 1) -> dict:
    if rep_name == "label_only":
        y_pred = rep_data
    elif rep_name == "full_logits":
        y_pred = np.argmax(rep_data, axis=1)
    elif rep_name == "topk_logits":
        # rep_data is (N, k, 2): [class_idx, logit_value] per entry
        k = top_k
        n = len(y_true)
        logits_approx = np.zeros((n, num_classes), dtype=np.float32)
        for j in range(n):
            for i in range(k):
                class_idx = int(rep_data[j, i, 0])
                val = rep_data[j, i, 1]
                logits_approx[j, class_idx] = val
        y_pred = np.argmax(logits_approx, axis=1)
    elif rep_name in ("embedding", "prototype_id", "binary_code"):
        y_pred = np.argmax(rep_data, axis=1) if rep_data.ndim > 1 else rep_data
    else:
        y_pred = np.argmax(rep_data, axis=1) if rep_data.ndim > 1 else rep_data

    acc = accuracy_score_np(y_true, y_pred)
    f1 = f1_score_macro_np(y_true, y_pred, zero_division=0)
    return {"accuracy": float(acc), "macro_f1": float(f1)}


def run(
    data_path: Path,
    model_name: str,
    epochs: int,
    representations: List[str],
    bits: List[int],
    out_dir: Path,
    seed: int = 42,
    top_k: int = 1,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = load_npz(data_path)
    train_data, val_data, test_data = train_val_test_split(data, val_fraction=0.1)

    X_train = torch_data(train_data)["X"]
    y_train = torch_data(train_data)["y"]
    X_test = torch_data(test_data)["X"]
    y_test = torch_data(test_data)["y"]

    in_channels = data.X.shape[2]
    window_size = data.X.shape[1]
    num_classes = int(max(data.y) + 1)

    model = build_model(model_name, in_channels, window_size, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Training loop
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        batch_size = 32
        for i in range(0, len(X_train), batch_size):
            XB = X_train[i:i+batch_size]
            yB = y_train[i:i+batch_size]
            optimizer.zero_grad()
            loss = criterion(model(XB), yB)
            loss.backward()
            optimizer.step()

    # Extract representations on test set
    rep_results = extract_representations(model, X_test, representations, top_k)

    # Baseline: full logits accuracy
    full_logits_rep = rep_results.get("full_logits")
    if full_logits_rep is not None:
        full_metrics = evaluate_representation("full_logits", full_logits_rep, y_test.numpy(), num_classes, top_k)
        full_logits_f1 = full_metrics["macro_f1"]
    else:
        full_logits_f1 = None

    rows = []
    for rep in representations:
        rep_data = rep_results[rep]
        metrics = evaluate_representation(rep, rep_data, y_test.numpy(), num_classes, top_k)
        extractor = get_extractor(rep, top_k=top_k)
        est_bits = extractor.estimated_bits(num_classes=num_classes, top_k=top_k)

        # For bit-compressed representations (label_only): bits is the actual budget
        if rep == "label_only" and bits:
            est_bits = float(min(bits))
        elif rep == "topk_logits" and bits:
            est_bits = float(min(bits))

        row = {
            "representation": rep,
            "top_k": top_k,
            "estimated_bits_per_window": est_bits,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        if full_logits_f1 is not None:
            row["gap_to_full_logits_f1"] = full_logits_f1 - metrics["macro_f1"]
        rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "results.csv"
    json_path = out_dir / "results.json"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": model_name,
        "data": str(data_path),
        "epochs": epochs,
        "num_params": sum(p.numel() for p in model.parameters()),
        "test_samples": len(X_test),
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
    p = argparse.ArgumentParser(description="SwarmSense rate-distortion experiment runner.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", required=True, choices=["mlp", "cnn1d", "dscnn"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--representations", required=True, help="Comma-separated: label_only,topk_logits,full_logits,...")
    p.add_argument("--bits", default="", help="Comma-separated bit budgets (informational)")
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    representations = [r.strip() for r in args.representations.split(",")]
    bits = [int(b) for b in args.bits.split(",") if b.strip()] if args.bits else []
    run(
        data_path=args.data,
        model_name=args.model,
        epochs=args.epochs,
        representations=representations,
        bits=bits,
        out_dir=args.out,
        seed=args.seed,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
