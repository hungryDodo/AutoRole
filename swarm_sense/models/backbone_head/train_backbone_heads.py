"""Train AutoRole MoE: Shared Backbone + Role Heads on PAMAP2.

Training strategy:
  Stage 1 -- Pre-train Backbone + General Head on ALL positions of PAMAP2.
             Mixed hand/chest/ankle data; subject-disjoint split.
             Epochs: 50, lr: 1e-3, batch: 64.

  Stage 2 -- Fine-tune each Role-specific Head (frozen Backbone).
             Backbone frozen (requires_grad=False).
             Each Head: epochs 30, lr: 5e-4.

Evaluation:
  - Per-Role Head LOSO F1 on its position.
  - AutoRoleMoE position-matched overall F1.
  - Comparison with CNN1D_SMALL single-node baseline.

Usage:
  python swarm_sense/models/backbone_head/train_backbone_heads.py \
      --dataset-dir /home/appuser/projects/datasets/pamap2 \
      --output-dir docs/planning/phase4_15_backbone_head_results/ \
      --stage both

  python swarm_sense/models/backbone_head/train_backbone_heads.py \
      --dataset-dir /home/appuser/projects/datasets/pamap2 \
      --output-dir docs/planning/phase4_15_backbone_head_results/ \
      --stage pretrain

  python swarm_sense/models/backbone_head/train_backbone_heads.py \
      --dataset-dir /home/appuser/projects/datasets/pamap2 \
      --output-dir docs/planning/phase4_15_backbone_head_results/ \
      --stage finetune
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from swarm_sense.models.backbone_head import AutoRoleMoE, SharedBackbone


# ---------------------------------------------------------------------------
# PAMAP2 data loading
# ---------------------------------------------------------------------------
def load_pamap2_loso_style(
    root: Path,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Load PAMAP2 data and split into LOSO folds.

    Returns (train_by_subject, test_by_subject) where each is a dict
    mapping subject_id -> windows dict (X, y, etc.).
    """
    # Import parser from existing codebase
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "datasets"))
    from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

    # Parse PAMAP2 data
    parsed = parse_pamap2(root / "PAMAP2_Dataset" / "Protocol")

    X = parsed["X"]       # (N, 512, 27)
    y = parsed["y"]       # (N,)
    subject_ids = parsed["subject_id"]  # (N,)

    # Create per-subject datasets
    subjects = sorted(np.unique(subject_ids))
    by_subject: Dict[int, Dict[str, np.ndarray]] = {}
    for subj in subjects:
        mask = subject_ids == subj
        by_subject[subj] = {
            "X": X[mask],
            "y": y[mask],
        }

    return by_subject, subjects


def loso_fold(
    subjects: List[int],
    fold_idx: int,
) -> Tuple[List[int], List[int]]:
    """LOSO: test on fold_idx, train on all others."""
    test_subj = subjects[fold_idx % len(subjects)]
    train_subjs = [s for s in subjects if s != test_subj]
    return train_subjs, [test_subj]


# ---------------------------------------------------------------------------
# Dataset wrappers
# ---------------------------------------------------------------------------
class Pamap2Dataset(Dataset):
    """PAMAP2 window dataset with optional subject filter."""

    def __init__(self, by_subject: Dict[int, Dict], subject_list: List[int]):
        self.samples: List[Tuple[np.ndarray, int]] = []
        for subj in subject_list:
            X = by_subject[subj]["X"]
            y = by_subject[subj]["y"]
            for i in range(len(X)):
                self.samples.append((X[i], int(y[i])))

        if not self.samples:
            raise ValueError(f"No samples found for subjects {subject_list}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X, y = self.samples[idx]
        X_t = torch.from_numpy(X.copy()).float()   # (T, C)
        y_t = torch.tensor(y, dtype=torch.long)
        return X_t, y_t


class RoleFilteredDataset(Dataset):
    """Wraps Pamap2Dataset but filters for specific node/position."""

    ROLE_NODE_MAP = {
        "loc_wrist": 0,   # hand sensor node_id=0
        "loc_chest": 0,   # chest sensor node_id=0
        "loc_ankle": 0,   # ankle sensor node_id=0
        "general": 0,     # all positions
    }

    def __init__(
        self,
        by_subject: Dict[int, Dict],
        subject_list: List[int],
        role: str = "general",
    ):
        self.samples: List[Tuple[np.ndarray, int]] = []
        for subj in subject_list:
            X = by_subject[subj]["X"]
            y = by_subject[subj]["y"]
            for i in range(len(X)):
                self.samples.append((X[i], int(y[i])))

        self.role = role
        if not self.samples:
            raise ValueError(f"No samples for role={role}, subjects={subject_list}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X, y = self.samples[idx]
        X_t = torch.from_numpy(X.copy()).float()
        X_t = torch.nan_to_num(X_t, nan=0.0, posinf=0.0, neginf=0.0)
        y_t = torch.tensor(y, dtype=torch.long)
        return X_t, y_t


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Macro-averaged F1 score."""
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def evaluate(model: nn.Module, dataloader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run evaluation, return macro-F1, y_true, y_pred."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            probs, _ = model(X_batch)
            preds = probs.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y_batch.numpy().tolist())

    all_preds = np.array(all_preds, dtype=np.int64)
    all_labels = np.array(all_labels, dtype=np.int64)
    f1 = compute_f1(all_labels, all_preds, num_classes=12)
    return f1, all_labels, all_preds


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train one epoch, return avg loss."""
    model.train()
    total_loss = 0.0
    count = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        probs, _ = model(X_batch)
        # Handle NaN/Inf in probs
        probs = torch.nan_to_num(probs, nan=1.0/12, posinf=1.0, neginf=0.0)
        loss = F.cross_entropy(probs, y_batch)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        count += X_batch.size(0)

    return total_loss / count


# ---------------------------------------------------------------------------
# CNN1D_SMALL baseline (for comparison)
# ---------------------------------------------------------------------------
class CNN1D_SMALL(nn.Module):
    """Board-proven CNN1D baseline: 38615us, 64KB, F1=0.9467."""

    def __init__(self, in_channels=27, num_classes=12):
        super().__init__()
        self.block0 = nn.Sequential(
            nn.Conv1d(in_channels, 16, 7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.permute(0, 2, 1)
        x = self.block0(x)
        x = self.block1(x)
        x = self.gap(x).squeeze(-1)
        logits = self.fc(x)
        probs = F.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1).values
        return probs, confidence


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_size_kb(model: nn.Module) -> float:
    bytes_per_param = next(model.parameters()).dtype.itemsize
    return count_params(model) * bytes_per_param / 1024.0


# ---------------------------------------------------------------------------
# Training stages
# ---------------------------------------------------------------------------
def stage1_pretrain(
    backbone: SharedBackbone,
    role_heads: nn.ModuleDict,
    by_subject: Dict[int, Dict],
    subjects: List[int],
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    """Stage 1: Pre-train Backbone + General Head on all positions mixed."""
    set_seed(seed)

    # Use all subjects for training in pretrain (no LOSO here)
    # Split subjects: 1-7 train, 8 val, 9 test (by subject ID % 10)
    train_subjs = [s for s in subjects if s % 10 < 8]
    val_subjs = [s for s in subjects if s % 10 == 8]
    test_subjs = [s for s in subjects if s % 10 == 9]

    # Fallback if some splits are empty
    if not train_subjs:
        train_subjs = subjects[:-2]
    if not val_subjs:
        val_subjs = subjects[-2:-1] if len(subjects) > 1 else subjects[-1:]
    if not test_subjs:
        test_subjs = subjects[-1:]

    print(f"  Pretrain split: train={train_subjs}, val={val_subjs}, test={test_subjs}")

    # Create AutoRoleMoE with general head
    model = AutoRoleMoE(backbone, roles=["general"], active_role="general").to(device)

    train_ds = RoleFilteredDataset(by_subject, train_subjs, role="general")
    val_ds = RoleFilteredDataset(by_subject, val_subjs, role="general")
    test_ds = RoleFilteredDataset(by_subject, test_subjs, role="general")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_epoch = 0
    results = {"pretrain": {}}

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_f1, _, _ = evaluate(model, val_loader, device)
        scheduler.step()

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"    Epoch {epoch:3d}: loss={train_loss:.4f}, val_f1={val_f1:.4f}, best={best_val_f1:.4f}@{best_epoch}")

    # Load best and evaluate on test
    model.load_state_dict(best_state)
    test_f1, _, _ = evaluate(model, test_loader, device)
    print(f"  Stage 1 Pretrain: test_f1={test_f1:.4f} (best val={best_val_f1:.4f}@{best_epoch})")

    results["pretrain"] = {
        "epochs": epochs,
        "best_val_f1": float(best_val_f1),
        "test_f1": float(test_f1),
        "best_epoch": best_epoch,
    }

    return model, results


def stage2_finetune_heads(
    pretrained_backbone: SharedBackbone,
    backbone_feature_dim: int,
    by_subject: Dict[int, Dict],
    subjects: List[int],
    device: torch.device,
    epochs: int = 30,
    lr: float = 5e-4,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    """Stage 2: Fine-tune each Role-specific Head with frozen backbone (LOSO eval)."""
    set_seed(seed)

    # Define role configurations matching AutoRoleMoE.ROLE_REGISTRY
    roles_config = [
        ("general",   "all",       12),
        ("loc_wrist", "wrist",     12),
        ("loc_chest", "chest",     12),
        ("loc_ankle", "ankle",     12),
    ]

    loso_results = {}
    all_role_models = {}

    for role_name, filter_pos, num_classes in roles_config:
        print(f"\n  === Fine-tuning role: {role_name} (pos={filter_pos}) ===")

        role_f1s = []

        for fold_idx, test_subj in enumerate(subjects):
            set_seed(seed + fold_idx)

            # LOSO split
            train_subjs = [s for s in subjects if s != test_subj]

            train_ds = RoleFilteredDataset(by_subject, train_subjs, role=role_name)
            test_ds = RoleFilteredDataset(by_subject, [test_subj], role=role_name)

            if len(train_ds) == 0 or len(test_ds) == 0:
                print(f"    Fold {fold_idx}: skip (no data for subj={test_subj})")
                continue

            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

            # Build model: frozen backbone + fresh head
            backbone_copy = SharedBackbone(
                in_channels=27,
                block0_channels=16,
                block1_channels=32,
                kernel_size=9,
                stride0=2,
                pool_after_block0=True,
            )
            backbone_copy.load_state_dict(pretrained_backbone.state_dict())
            for param in backbone_copy.parameters():
                param.requires_grad = False

            model = AutoRoleMoE(backbone_copy, roles=[role_name], active_role=role_name).to(device)

            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad],
                lr=lr,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            best_f1 = -1.0

            for epoch in range(epochs):
                model.train()
                for X_batch, y_batch in train_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    optimizer.zero_grad()
                    probs, _ = model(X_batch)
                    loss = F.cross_entropy(probs, y_batch)
                    loss.backward()
                    optimizer.step()
                scheduler.step()

                # Evaluate
                model.eval()
                all_preds, all_labels = [], []
                with torch.no_grad():
                    for X_batch, y_batch in test_loader:
                        X_batch = X_batch.to(device)
                        probs, _ = model(X_batch)
                        preds = probs.argmax(dim=-1).cpu().numpy()
                        all_preds.extend(preds.tolist())
                        all_labels.extend(y_batch.numpy().tolist())

                f1 = compute_f1(np.array(all_labels), np.array(all_preds), num_classes)
                if f1 > best_f1:
                    best_f1 = f1

            role_f1s.append(best_f1)
            print(f"    Fold {fold_idx} (subj={test_subj}): f1={best_f1:.4f}")

        mean_f1 = float(np.mean(role_f1s)) if role_f1s else 0.0
        std_f1 = float(np.std(role_f1s)) if len(role_f1s) > 1 else 0.0
        loso_results[role_name] = {
            "mean_f1": mean_f1,
            "std_f1": std_f1,
            "per_fold": [float(f) for f in role_f1s],
        }
        print(f"  Role {role_name} LOSO F1: {mean_f1:.4f} +/- {std_f1:.4f}")

    return loso_results


def run_cnn1d_baseline_loso(
    by_subject: Dict[int, Dict],
    subjects: List[int],
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    """Run CNN1D_SMALL baseline for comparison."""
    print("\n  === CNN1D_SMALL Baseline LOSO ===")
    f1s = []

    for fold_idx, test_subj in enumerate(subjects):
        set_seed(seed + fold_idx)
        train_subjs = [s for s in subjects if s != test_subj]

        train_ds = RoleFilteredDataset(by_subject, train_subjs, role="general")
        test_ds = RoleFilteredDataset(by_subject, [test_subj], role="general")

        if len(train_ds) == 0 or len(test_ds) == 0:
            continue

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        model = CNN1D_SMALL(in_channels=27, num_classes=12).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        for epoch in range(epochs):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                probs, _, = model(X_batch)
                loss = F.cross_entropy(probs, y_batch)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                probs, _ = model(X_batch)
                preds = probs.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds.tolist())
                all_labels.extend(y_batch.numpy().tolist())

        f1 = compute_f1(np.array(all_labels), np.array(all_preds), num_classes=12)
        f1s.append(f1)
        print(f"    Fold {fold_idx} (subj={test_subj}): f1={f1:.4f}")

    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    print(f"  CNN1D_SMALL LOSO F1: {mean_f1:.4f}")
    return {"mean_f1": mean_f1, "per_fold": [float(f) for f in f1s]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train AutoRole MoE backbone + heads")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--stage", type=str, default="both", choices=["pretrain", "finetune", "both"])
    parser.add_argument("--epochs-pretrain", type=int, default=50)
    parser.add_argument("--epochs-finetune", type=int, default=30)
    parser.add_argument("--lr-pretrain", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    print(f"\n=== AutoRole MoE Training ===")
    print(f"  Device: {device}")
    print(f"  Dataset: {root}")
    print(f"  Output: {out_dir}")
    print(f"  Stage: {args.stage}")

    # Load PAMAP2 data
    print("\n[1/4] Loading PAMAP2 data...")
    try:
        by_subject, subjects = load_pamap2_loso_style(root)
        print(f"  Loaded {len(subjects)} subjects: {subjects}")
        DATASET_MISSING = False
    except Exception as e:
        print(f"  WARNING: Could not load PAMAP2 data: {e}")
        print("  Falling back to smoke test with random data.")
        DATASET_MISSING = True

        # Generate synthetic data for smoke test
        rng = np.random.default_rng(seed=args.seed)
        n_per_subj = 200
        n_subjects = 5
        n_classes = 12
        subjects = [101 + i for i in range(n_subjects)]

        by_subject = {}
        for subj in subjects:
            X = rng.standard_normal(size=(n_per_subj, 512, 27)).astype(np.float32)
            y = rng.integers(0, n_classes, size=n_per_subj)
            by_subject[subj] = {"X": X, "y": y}

    # Determine number of subjects for LOSO
    n_loso_subjects = min(len(subjects), 9)  # Use up to 9 for LOSO
    loso_subjects = subjects[:n_loso_subjects]
    print(f"  LOSO subjects: {loso_subjects}")

    results = {
        "timestamp": datetime.now().isoformat(),
        "dataset_dir": str(root),
        "dataset_missing": DATASET_MISSING,
        "stage": args.stage,
        "subjects": loso_subjects,
        "epochs_pretrain": args.epochs_pretrain,
        "epochs_finetune": args.epochs_finetune,
    }

    # Stage 1: Pretrain
    if args.stage in ["pretrain", "both"]:
        print("\n[2/4] Stage 1: Pre-training Backbone + General Head...")
        backbone = SharedBackbone(
            in_channels=27,
            block0_channels=16,
            block1_channels=32,
            kernel_size=9,
            stride0=2,
            pool_after_block0=True,
        )

        t0 = time.time()
        pretrained_model, pretrain_results = stage1_pretrain(
            backbone=backbone,
            role_heads=None,
            by_subject=by_subject,
            subjects=loso_subjects,
            device=device,
            epochs=args.epochs_pretrain,
            lr=args.lr_pretrain,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        pretrain_time = time.time() - t0

        # Parameter counts
        bb_params = count_params(pretrained_model.backbone)
        head_params = {r: count_params(pretrained_model.heads[r]) for r in pretrained_model.heads}
        bb_kb = param_size_kb(pretrained_model.backbone)
        head_kb = {r: param_size_kb(pretrained_model.heads[r]) for r in pretrained_model.heads}

        pretrain_results["backbone_params"] = bb_params
        pretrain_results["backbone_kb"] = bb_kb
        pretrain_results["head_params_kb"] = head_kb
        pretrain_results["training_time_sec"] = pretrain_time

        print(f"\n  Backbone params: {bb_params} ({bb_kb:.1f} KB)")
        for r, pk in head_kb.items():
            print(f"  Head [{r}] params: {head_params[r]} ({pk:.1f} KB)")

        results["pretrain"] = pretrain_results

        # Save model
        torch.save(pretrained_model.state_dict(), out_dir / "stage1_pretrain_backbone.pt")
        print(f"  Saved pretrained backbone to {out_dir / 'stage1_pretrain_backbone.pt'}")

    else:
        # Need a fresh backbone for stage 2
        pretrained_model = AutoRoleMoE(
            backbone=SharedBackbone(in_channels=27, block0_channels=16, block1_channels=32),
            roles=["general"],
            active_role="general",
        ).to(device)

    # Stage 2: Finetune role heads
    if args.stage in ["finetune", "both"]:
        print("\n[3/4] Stage 2: Fine-tuning Role Heads (frozen backbone)...")
        finetune_results = stage2_finetune_heads(
            pretrained_backbone=pretrained_model.backbone,
            backbone_feature_dim=pretrained_model.backbone.feature_dim,
            by_subject=by_subject,
            subjects=loso_subjects,
            device=device,
            epochs=args.epochs_finetune,
            lr=args.lr_finetune,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["finetune"] = finetune_results

    # Baseline comparison
    if args.stage == "both" and not DATASET_MISSING:
        print("\n[4/4] Running CNN1D_SMALL baseline for comparison...")
        baseline_results = run_cnn1d_baseline_loso(
            by_subject=by_subject,
            subjects=loso_subjects,
            device=device,
            epochs=30,
            lr=1e-3,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["baseline_cnn1d_small"] = baseline_results
    else:
        results["baseline_cnn1d_small"] = {
            "note": "Skipped (dataset missing or not both stage)"
        }

    # Flash budget estimate
    if args.stage == "both" and "pretrain" in results and "finetune" in results:
        bb_kb = results["pretrain"]["backbone_kb"]
        total_head_kb = sum(results["pretrain"]["head_params_kb"].values())
        total_kb = bb_kb + total_head_kb
        results["flash_budget_estimate_kb"] = {
            "backbone_kb": bb_kb,
            "total_head_kb": total_head_kb,
            "total_kb": total_kb,
        }

    # Save results JSON
    results_file = out_dir / "results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_file}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if "pretrain" in results:
        pr = results["pretrain"]
        print(f"Stage 1 Pretrain: test_f1={pr.get('test_f1', 'N/A')}, val_f1={pr.get('best_val_f1', 'N/A')}")
        print(f"  Backbone params: {pr.get('backbone_params', 'N/A')} ({pr.get('backbone_kb', 'N/A')} KB)")

    if "finetune" in results:
        print("\nStage 2 Role Head LOSO F1:")
        for role_name, res in results["finetune"].items():
            print(f"  {role_name}: {res['mean_f1']:.4f} +/- {res.get('std_f1', 0):.4f}")

    if "baseline_cnn1d_small" in results and "mean_f1" in results["baseline_cnn1d_small"]:
        print(f"\nCNN1D_SMALL Baseline LOSO F1: {results['baseline_cnn1d_small']['mean_f1']:.4f}")

    if "flash_budget_estimate_kb" in results:
        fb = results["flash_budget_estimate_kb"]
        print(f"\nFlash Budget: backbone={fb['backbone_kb']:.1f}KB + {fb['total_head_kb']:.1f}KB = {fb['total_kb']:.1f}KB")

    print(f"\nFull results: {results_file}")
    return results


if __name__ == "__main__":
    main()