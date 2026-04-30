"""Smoke tests for model family experiments."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# experiments.common is under swarm_sense/, ensure that root is in path
SWARM_ROOT = ROOT / "swarm_sense"
if str(SWARM_ROOT) not in sys.path:
    sys.path.insert(0, str(SWARM_ROOT))

from experiments.common.data_loader import load_npz, train_val_test_split
from swarm_sense.models import MLPBaseline, CNN1DBaseline, DSCNNBaseline
from swarm_sense.models.registry import list_models, get_model_info


def test_model_registry_contains_phase2_models():
    models = list_models()
    assert "mlp" in models
    assert "cnn1d" in models
    assert "dscnn" in models


def test_mlp_forward_shape():
    B, W, C = 4, 128, 9
    num_classes = 6
    model = MLPBaseline(in_features=W * C, num_classes=num_classes)
    x = torch.randn(B, W, C)
    out = model(x)
    assert out.shape == (B, num_classes)


def test_cnn1d_forward_shape():
    B, W, C = 4, 128, 9
    num_classes = 6
    model = CNN1DBaseline(in_channels=C, num_classes=num_classes)
    x = torch.randn(B, W, C)
    out = model(x)
    assert out.shape == (B, num_classes)


def test_dscnn_forward_shape():
    B, W, C = 4, 128, 9
    num_classes = 6
    model = DSCNNBaseline(in_channels=C, num_classes=num_classes)
    x = torch.randn(B, W, C)
    out = model(x)
    assert out.shape == (B, num_classes)


def test_model_embedding():
    B, W, C = 4, 128, 9
    num_classes = 6
    model = MLPBaseline(in_features=W * C, num_classes=num_classes)
    x = torch.randn(B, W, C)
    emb = model.embedding(x)
    assert emb.shape[0] == B


def test_data_loader_synthetic_npz(tmp_path: Path):
    # Generate synthetic data via the CLI
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preprocess",
        "--dataset", "synthetic", "--out", str(tmp_path / "syn"),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    npz_path = tmp_path / "syn" / "synthetic_windowed.npz"
    data = load_npz(npz_path)
    assert data.X.ndim == 3
    assert data.y.ndim == 1
    assert len(data.X) == len(data.y)


def test_model_family_cli_smoke(tmp_path: Path):
    # Generate synthetic data
    syn_out = tmp_path / "syn"
    syn_out.mkdir()
    subprocess.run(
        [sys.executable, "-m", "swarm_sense.datasets.preprocess",
         "--dataset", "synthetic", "--out", str(syn_out)],
        check=True, capture_output=True,
    )
    npz = syn_out / "synthetic_windowed.npz"

    out_dir = tmp_path / "model_out"
    cmd = [
        sys.executable, "-m", "swarm_sense.experiments.model_family.run",
        "--data", str(npz),
        "--model", "mlp",
        "--epochs", "1",
        "--out", str(out_dir),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "metrics" in result.stdout or "model" in result.stdout


import torch
