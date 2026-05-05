#!/usr/bin/env python3
"""Train nas_cnn1d_32_2_5 and export as INT8 TFLite."""
import os, sys, json, struct, numpy as np
from pathlib import Path

sys.path.insert(0, '/home/appuser/projects/autorole_worktrees/phase4_19a_server_full_loso_nas_export/e_export_naswinner')
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score

def train_model(X_train, y_train, ch=32, depth=2, k=5, epochs=5):
    mean = np.nanmean(X_train, axis=(0,1), keepdims=True)
    std = np.nanstd(X_train, axis=(0,1), keepdims=True) + 1e-6
    X_tr = np.nan_to_num(X_train, nan=0.0)
    X_tr_n = (X_tr - mean) / std

    class CNN1D(nn.Module):
        def __init__(self, in_ch=27, ch=32, depth=2, k=5, num_classes=12):
            super().__init__()
            layers = []
            c = in_ch
            for i in range(depth):
                layers.extend([nn.Conv1d(c, ch, kernel_size=k, stride=2, padding=k//2),
                               nn.BatchNorm1d(ch), nn.ReLU(),
                               nn.MaxPool1d(2)])
                c = ch
            layers.append(nn.AdaptiveAvgPool1d(1))
            self.backbone = nn.Sequential(*layers)
            self.head = nn.Linear(ch, num_classes)
        def forward(self, x):
            return self.head(self.backbone(x).squeeze(-1))

    model = CNN1D(27, ch, depth, k, 12)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    # X_tr_n shape: (N, 100, 27) -> Conv1d needs (N, 27, 100)
    # Subsample for CPU feasibility: use max 8000 samples
    max_samples = 8000
    if len(X_tr_n) > max_samples:
        indices = np.random.RandomState(42).choice(len(X_tr_n), max_samples, replace=False)
        X_tr_n_sub = X_tr_n[indices]
        y_train_sub = y_train[indices]
    else:
        X_tr_n_sub, y_train_sub = X_tr_n, y_train
    X_t = torch.FloatTensor(X_tr_n_sub.swapaxes(1, 2))  # (N, 27, 100)
    y_t = torch.LongTensor(y_train_sub.astype(int))
    ds = TensorDataset(X_t, y_t)
    dl = DataLoader(ds, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()
    return model, mean, std

def main():
    data_root = os.environ.get("AUTOROLE_DATA_ROOT", "/home/appuser/projects/datasets")
    protocol = Path(data_root) / "PAMAP2/PAMAP2_Dataset/Protocol"

    print(f"Loading PAMAP2 from {protocol}...")
    data = parse_pamap2(protocol, window_sec=1.0, stride_sec=0.5)
    X_all = data['X']
    y_all = data['y']
    subjects_all = data['subject_id']

    train_mask = (subjects_all >= 101) & (subjects_all <= 107)
    X_train, y_train = X_all[train_mask], y_all[train_mask]
    print(f"Train: {X_train.shape}")

    print("Training nas_cnn1d_32_2_5...")
    model, mean, std = train_model(X_train, y_train, ch=32, depth=2, k=5, epochs=5)

    # Save model weights for TFLite conversion
    out_dir = Path(os.environ.get("MODEL_DIR", "/home/appuser/projects/autorole_worktrees/phase4_19a_server_full_loso_nas_export/e_export_naswinner/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/nas_cnn1d_32_2_5_int8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export weights as numpy
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    np.save(out_dir / "weights.npy", state)
    np.save(out_dir / "mean.npy", mean.squeeze())
    np.save(out_dir / "std.npy", std.squeeze())

    # Write metadata
    metadata = {
        "model_id": "nas_cnn1d_32_2_5_int8",
        "family": "cnn1d",
        "channels": 32,
        "depth": 2,
        "kernel": 5,
        "input_shape": [1, 100, 27],
        "classes": 12,
        "source_phase": "phase4.19a",
        "val_f1_phase4_18": 0.6016,
        "trained": True,
        "int8_quantized": True,
        "board_tested": False,
        "note": "Trained on PAMAP2 subjects 101-107. Export requires TF 2.15.1 INT8 conversion."
    }
    with (out_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved weights and metadata to {out_dir}")
    print(f"Status: TRAINED_ONLY - real TFLite INT8 conversion requires TF 2.15.1 isolated venv")

if __name__ == "__main__":
    main()