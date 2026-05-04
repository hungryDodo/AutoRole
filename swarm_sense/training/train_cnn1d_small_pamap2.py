#!/usr/bin/env python3
"""Train CNN1D_SMALL on PAMAP2 subject-disjoint split."""
import os, sys, json, numpy as np, torch, torch.nn as nn
from pathlib import Path

sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

class CNN1DSmall(nn.Module):
    def __init__(self, in_channels=27, num_classes=12):
        super().__init__()
        self.block0 = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.block0(x)
        x = self.block1(x)
        x = self.gap(x).squeeze(-1)
        return self.fc(x)

def load_data():
    """Load PAMAP2 and split by subject-disjoint."""
    data = parse_pamap2(Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset'),
                        window_sec=1.0, stride_sec=0.5)
    X = data['X']      # (N, 100, 27)
    y = data['y']      # (N,)
    subjects = data['subject_id']  # (N,)

    train_mask = (subjects >= 101) & (subjects <= 107)
    val_mask = (subjects == 108)
    test_mask = (subjects == 109)

    X_train_raw, y_train = X[train_mask], y[train_mask]
    X_val_raw, y_val = X[val_mask], y[val_mask]
    X_test_raw, y_test = X[test_mask], y[test_mask]

    # Impute NaN values (sensor dropouts) - replace with 0
    X_train_raw = np.where(np.isnan(X_train_raw), 0.0, X_train_raw).astype(np.float32)
    X_val_raw = np.where(np.isnan(X_val_raw), 0.0, X_val_raw).astype(np.float32)
    X_test_raw = np.where(np.isnan(X_test_raw), 0.0, X_test_raw).astype(np.float32)

    # Z-score normalization - compute from training data only, apply to all
    mean = X_train_raw.mean(axis=(0, 1), keepdims=True)  # (1, 1, 27)
    std = X_train_raw.std(axis=(0, 1), keepdims=True)    # (1, 1, 27)
    std = np.maximum(std, 1e-6)

    def normalize(X):
        return ((X - mean) / std).astype(np.float32)

    X_train = normalize(X_train_raw)
    X_val = normalize(X_val_raw)
    X_test = normalize(X_test_raw)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"NaN check - Train: {np.isnan(X_train).sum()}, Val: {np.isnan(X_val).sum()}, Test: {np.isnan(X_test).sum()}")
    return X_train, y_train, X_val, y_val, X_test, y_test

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    model = CNN1DSmall(in_channels=27, num_classes=12).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6)
    criterion = nn.CrossEntropyLoss()

    # Prepare data
    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train).long()
    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val).long()

    best_val_f1 = 0.0
    best_state = None

    for epoch in range(30):
        model.train()
        # Mini-batch training
        indices = torch.randperm(len(X_train_t))
        total_loss = 0
        n_batches = 0

        for i in range(0, len(indices), 64):
            batch_idx = indices[i:i+64]
            xb = X_train_t[batch_idx].to(device)
            yb = y_train_t[batch_idx].to(device)

            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        # Evaluate
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t.to(device))
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
            val_f1 = (val_preds == y_val).sum() / len(y_val)

        avg_loss = total_loss / max(n_batches, 1)
        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/30 loss={avg_loss:.4f} val_acc={val_f1:.4f} lr={current_lr:.6f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  New best: {best_val_f1:.4f}")

    # Save checkpoint
    save_dir = Path('/home/appuser/projects/AutoRole/checkpoints')
    save_dir.mkdir(exist_ok=True)
    ckpt_path = save_dir / 'cnn1d_small_pamap2_subject_disjoint.pt'

    torch.save({
        'model_state_dict': best_state,
        'model_class': 'CNN1DSmall',
        'in_channels': 27,
        'num_classes': 12,
        'val_f1': best_val_f1,
        'epochs': 30,
        'split': 'subject_disjoint',
        'train_subjects': '101-107',
        'val_subject': 108,
        'test_subject': 109,
    }, ckpt_path)
    print(f"Checkpoint saved: {ckpt_path}")
    print(f"Best val accuracy: {best_val_f1:.4f}")

    # Also evaluate on test
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(X_test).float().to(device))
        test_preds = test_logits.argmax(dim=1).cpu().numpy()
        test_acc = (test_preds == y_test).sum() / len(y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    return ckpt_path, best_val_f1, test_acc

if __name__ == '__main__':
    train()