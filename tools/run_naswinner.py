#!/usr/bin/env python3
"""Real PAMAP2 LOSO runner for nas_cnn1d_32_2_5."""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '/home/appuser/projects/autorole_worktrees/phase4_19a_server_full_loso_nas_export/c_full_loso_naswinner')
import torch
torch.set_num_threads(32)
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

def train_and_eval(X_train, y_train, X_val, y_val, ch=32, depth=2, k=5, epochs=10):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import f1_score

    mean = np.nanmean(X_train, axis=(0,1), keepdims=True)
    std = np.nanstd(X_train, axis=(0,1), keepdims=True) + 1e-6
    X_tr = np.nan_to_num(X_train, nan=0.0)
    X_vl = np.nan_to_num(X_val, nan=0.0)
    X_tr_n = (X_tr - mean) / std
    X_vl_n = (X_vl - mean) / std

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
            return self.head(self.backbone(x.permute(0,2,1)).squeeze(-1))

    model = CNN1D(27, ch, depth, k, 12)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    # Data is (N, time, features) = (N, 100, 27); model expects (batch, features, time)
    ds = TensorDataset(torch.FloatTensor(X_tr_n), torch.LongTensor(y_train.astype(int)))
    dl = DataLoader(ds, batch_size=128, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.FloatTensor(X_vl_n)).argmax(dim=1).numpy()
    f1 = f1_score(y_val.astype(int), preds, average='macro', zero_division=0)
    return float(f1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="101,102,103,104,105,106,107,108,109")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data_root = os.environ.get("AUTOROLE_DATA_ROOT", "/home/appuser/projects/datasets")
    protocol = Path(data_root) / "PAMAP2/PAMAP2_Dataset/Protocol"

    print(f"Loading PAMAP2 from {protocol}...")
    data = parse_pamap2(protocol, window_sec=1.0, stride_sec=0.5)
    X_all = data['X']
    y_all = data['y']
    subjects_all = data['subject_id']
    print(f"Loaded: {X_all.shape}")

    folds = [s.strip() for s in args.folds.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    rows = []
    for fold in folds:
        fold_int = int(fold)
        val_mask = (subjects_all == fold_int)
        train_mask = ~val_mask
        X_train, y_train = X_all[train_mask], y_all[train_mask]
        X_val, y_val = X_all[val_mask], y_all[val_mask]
        print(f"Fold {fold}: train={X_train.shape[0]}, val={X_val.shape[0]}")
        for seed in seeds:
            np.random.seed(seed)
            f1 = train_and_eval(X_train, y_train, X_val, y_val, ch=32, depth=2, k=5, epochs=args.epochs)
            rows.append(dict(fold=fold, seed=seed, model="nas_cnn1d_32_2_5", epochs=args.epochs, macro_f1=f1, status="PASS"))
            print(f"  seed {seed}: F1={f1:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")

if __name__ == "__main__":
    main()