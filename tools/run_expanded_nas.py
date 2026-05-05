#!/usr/bin/env python3
"""Train 30 CNN1D NAS candidates on PAMAP2, eval on fold 108."""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '/home/appuser/projects/autorole_worktrees/phase4_19a_server_full_loso_nas_export/d_expanded_nas_train')
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

def train_and_eval(X_train, y_train, X_val, y_val, ch=16, depth=2, k=5, epochs=5):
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
        def __init__(self, in_ch=27, ch=16, depth=2, k=5, num_classes=12):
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
            # x is (batch, channels, seq) after DataLoader transpose
            return self.head(self.backbone(x).squeeze(-1))

    model = CNN1D(27, ch, depth, k, 12)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.from_numpy(X_tr_n.transpose(0,2,1).copy()), torch.LongTensor(y_train.astype(int)))
    dl = DataLoader(ds, batch_size=128, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_vl_n.transpose(0,2,1).copy())).argmax(dim=1).numpy()
    f1 = f1_score(y_val.astype(int), preds, average='macro', zero_division=0)
    return float(f1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data_root = os.environ.get("AUTOROLE_DATA_ROOT", "/home/appuser/projects/datasets")
    protocol = Path(data_root) / "PAMAP2/PAMAP2_Dataset/Protocol"

    print(f"Loading PAMAP2 from {protocol}...")
    data = parse_pamap2(protocol, window_sec=1.0, stride_sec=0.5)
    X_all = data['X']
    y_all = data['y']
    subjects_all = data['subject_id']

    # Split: train=101-107, val=108
    train_mask = (subjects_all >= 101) & (subjects_all <= 107)
    val_mask = (subjects_all == 108)
    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    print(f"Train: {X_train.shape}, Val: {X_val.shape}")

    # 30 candidates
    candidates = []
    idx = 0
    for ch in [8, 12, 16, 20, 24, 32]:
        for depth in [1, 2, 3]:
            for k in [3, 5, 7]:
                idx += 1
                candidates.append(dict(id=f"nas_{idx:02d}", ch=ch, depth=depth, k=k))

    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for c in candidates:
        print(f"Training {c['id']}: ch={c['ch']} depth={c['depth']} k={c['k']}")
        f1s = []
        for seed in seeds:
            np.random.seed(seed)
            f1 = train_and_eval(X_train, y_train, X_val, y_val, ch=c['ch'], depth=c['depth'], k=c['k'], epochs=args.epochs)
            f1s.append(f1)
        avg_f1 = sum(f1s) / len(f1s)
        rows.append(dict(candidate_id=c['id'], family="cnn1d", channels=c['ch'], depth=c['depth'], kernel=c['k'], seeds=args.seeds, epochs=args.epochs, val_macro_f1=round(avg_f1, 4), status="PASS" if avg_f1 > 0 else "FAIL"))
        print(f"  {c['id']}: F1={avg_f1:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    # Sort by F1 and write top 10
    rows_sorted = sorted(rows, key=lambda r: float(r.get('val_macro_f1', 0)), reverse=True)
    with (out.parent / "nas_top10.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows_sorted[0].keys())
        w.writeheader(); w.writerows(rows_sorted[:10])

    print(f"Wrote {len(rows)} rows to {out}")
    print(f"Top 10 written to {out.parent / 'nas_top10.csv'}")

if __name__ == "__main__":
    main()